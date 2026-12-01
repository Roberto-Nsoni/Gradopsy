"""The teacher: a GPT-2 style model in PyTorch on FineWeb-Edu, trained for a fixed number of hours.

python scripts/gpt/train_gpt.py [hours] [layers] [width] [resume]

It reads FineWeb-Edu in the page's alphabet and gradopsy's BPE of 2,048 tokens, the vocabulary its
students share.

The learning rate follows the clock, not the step: warm up, hold, then decay to zero over the
last fifth of the time, so the run ends finished whatever speed the card reaches."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]

T = 1024
MICRO = 16                 # sequences per forward: what fits the 16 GB card with 2,048 tokens
BATCH = 512                # sequences per step: 0.5M tokens
LR = 1.5e-3
WARMUP = 300
DECAY = 0.2
SEED = 0


class Block(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(c, bias=False)
        self.qkv = nn.Linear(c, 3 * c, bias=False)
        self.proj = nn.Linear(c, c, bias=False)
        self.ln2 = nn.LayerNorm(c, bias=False)
        self.fc1 = nn.Linear(c, 4 * c, bias=False)
        self.fc2 = nn.Linear(4 * c, c, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (z.view(B, T, self.heads, C // self.heads).transpose(1, 2) for z in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, V, t, c, layers):
        super().__init__()
        self.E = nn.Embedding(V, c)
        self.P = nn.Embedding(t, c)
        self.blocks = nn.ModuleList([Block(c, c // 64) for _ in range(layers)])
        self.ln = nn.LayerNorm(c, bias=False)
        self.head = nn.Linear(c, V, bias=False)
        self.head.weight = self.E.weight          # the same table reads tokens in and writes them out
        for name, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * layers) if name.endswith(("proj.weight", "fc2.weight")) else 0.02
                nn.init.normal_(p, 0, std)

    def forward(self, idx):
        h = self.E(idx) + self.P(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln(h))


def batches(path, micro, rng):
    data = np.memmap(path, dtype=np.uint16, mode="r")
    while True:
        i = rng.integers(0, len(data) - T - 1, size=micro)
        seq = torch.from_numpy(np.stack([data[j:j + T + 1] for j in i]).astype(np.int64))
        yield seq[:, :-1].cuda(non_blocking=True), seq[:, 1:].cuda(non_blocking=True)


def learning_rate(step, progress):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    return LR * min(1.0, (1 - progress) / DECAY)


@torch.no_grad()
def val_loss(net, xv, yv):
    net.eval()
    total = 0.0
    for i in range(0, len(xv), MICRO):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(xv[i:i + MICRO])
        total += F.cross_entropy(z.float().view(-1, z.shape[-1]), yv[i:i + MICRO].reshape(-1)).item()
    net.train()
    return total / (len(xv) // MICRO)


@torch.no_grad()
def sample(net, enc, prompt, n, rng):
    ids = torch.tensor([enc.encode(prompt)], device="cuda")
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = F.softmax(net(ids[:, -T:])[0, -1].float() / 0.8, dim=-1)
        ids = torch.cat([ids, torch.multinomial(p, 1, generator=rng)[None]], dim=1)
    return enc.decode(ids[0].tolist())


def main():
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 7.0
    layers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    width = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    run = "teacher"
    resume = "resume" in sys.argv
    DATA, CKPT = ROOT / "data" / "processed" / "fineweb-bpe", ROOT / "data" / f"{run}.pt"
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    sys.path.insert(0, str(ROOT / "src"))
    from gradopsy.data.bpe import BPE
    meta = json.loads((DATA / "meta.json").read_text())
    enc, V = BPE.load(ROOT / meta["bpe"]), meta["vocab"]

    # the same held-out sequences every time; characters per token turn the loss into bits per character
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    vseq = torch.from_numpy(val[:256 * (T + 1)].astype(np.int64)).view(256, T + 1).cuda()
    xv, yv = vseq[:, :-1], vseq[:, 1:]
    n = min(len(val), 2_000_000)
    per_token = len(enc.decode(val[:n].tolist())) / n

    net = GPT(V, T, width, layers).cuda()
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters", flush=True)
    decay = [p for p in net.parameters() if p.dim() == 2]
    other = [p for p in net.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95), fused=True)
    log, step, spent = [], 0, 0.0
    if resume:
        state = torch.load(CKPT)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        log, step, spent = state["log"], state["step"], state["spent"]
    model = torch.compile(net)

    rng = np.random.default_rng(SEED + step)
    train = batches(DATA / "train.bin", MICRO, rng)
    budget = hours * 3600
    start, saved = time.time() - spent, time.time()
    while True:
        progress = (time.time() - start) / budget
        if progress >= 1:
            break
        for g in opt.param_groups:
            g["lr"] = learning_rate(step, progress)

        for _ in range(BATCH // MICRO):
            x, y = next(train)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(x)
            loss = F.cross_entropy(z.float().view(-1, z.shape[-1]), y.view(-1)) / (BATCH // MICRO)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 250 == 0:
            v = val_loss(model, xv, yv)
            log.append({"step": step, "tokens": step * BATCH * T, "hours": round((time.time() - start) / 3600, 3),
                        "train": loss.item() * (BATCH // MICRO), "val": v, "bits_per_char": v / math.log(2) / per_token})
            (ROOT / "data" / f"{run}-log.json").write_text(json.dumps(log))
            print(f"step {step:6d}  {log[-1]['hours']:.2f} h  val {v:.4f}  {log[-1]['bits_per_char']:.3f} bits/char", flush=True)
        if time.time() - saved > 1800:
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "log": log, "step": step + 1,
                        "spent": time.time() - start}, CKPT)
            saved = time.time()
        step += 1

    v = val_loss(model, xv, yv)
    log.append({"step": step, "tokens": step * BATCH * T, "hours": round((time.time() - start) / 3600, 3),
                "val": v, "bits_per_char": v / math.log(2) / per_token})
    (ROOT / "data" / f"{run}-log.json").write_text(json.dumps(log))
    torch.save({"net": net.state_dict(), "log": log, "step": step, "layers": layers, "width": width, "vocab": V}, ROOT / "data" / f"{run}-final.pt")

    gen = torch.Generator(device="cuda").manual_seed(SEED)
    prompts = ["The president of the United", "Photosynthesis is the process", "In 1905, Albert Einstein",
               "The best way to learn a language is"]
    samples = [sample(net, enc, p.lower(), 200, gen) for p in prompts]
    (ROOT / "data" / f"{run}-samples.json").write_text(json.dumps(samples, indent=1))
    print("\n\n".join(samples))


if __name__ == "__main__":
    main()
