"""scripts/train_student.py in PyTorch: the same network, starting weights, batches, optimiser and schedule.

python scripts/gpt/replica.py text|distilled [steps] [cpu]
python scripts/gpt/replica.py grad

grad: one batch through both in float64, from the same weights, and the largest difference between
their gradients, for the text loss and for the teacher's; written to paper/results/gradcheck.json.

The starting weights are gradopsy's own (built with the same seed and copied over), the batches come
from the same generator, and the matmuls stay in true float32, so the two curves can differ only by
rounding."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from train_student import (BATCH, DATA, EVAL_EVERY, LR, OUT, SEED, SIZE, STEPS, STRETCH, BPE, Transformer,
                           teacher_targets, windows)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def layer_norm(x, w, name):
    return F.layer_norm(x, x.shape[-1:], w[f"{name}.gamma"], w[f"{name}.beta"], eps=1e-5)


def linear(x, w, name):
    return x @ w[f"{name}.W"] + w[f"{name}.b"]


def forward(w, x, heads, layers, mask):
    B, T = x.shape
    h = w["E"][x] + w["P"]
    for l in range(layers):
        b = f"blocks.{l}"
        a = layer_norm(h, w, f"{b}.ln1")
        q, k, v = (linear(a, w, f"{b}.attn.{n}").reshape(B, T, heads, -1).transpose(1, 2) for n in "qkv")
        att = torch.softmax(q @ k.transpose(-1, -2) / np.sqrt(q.shape[-1]) + mask, dim=-1)
        h = h + linear((att @ v).transpose(1, 2).reshape(B, T, -1), w, f"{b}.attn.proj")
        h = h + linear(torch.relu(linear(layer_norm(h, w, f"{b}.ln2"), w, f"{b}.fc1")), w, f"{b}.fc2")
    return linear(layer_norm(h, w, "ln"), w, "head").reshape(B * T, -1)


def gradcheck():
    import gc
    from train_student import SoftCrossEntropyFromLogits, CrossEntropyFromLogits, Tensor, as_input
    bpe = BPE.load(OUT / "bpe-fineweb.json")
    V, T = len(bpe), SIZE["t"]
    train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")[:STRETCH]
    top = np.load(DATA / "teacher-ids.npy", mmap_mode="r")
    probs = np.load(DATA / "teacher-p.npy", mmap_mode="r")
    x, y, i = windows(train, T, 8, np.random.default_rng(SEED))
    q = teacher_targets(top, probs, i, y, T, V).astype(np.float64)
    q = q / q.sum(axis=1, keepdims=True)        # each row summing to one in float64 too, as the loss assumes
    out = {}
    for label, loss, target in [("text", CrossEntropyFromLogits(), y), ("teacher", SoftCrossEntropyFromLogits(), q)]:
        np.random.seed(SEED)
        net = Transformer(V, T, SIZE["c"], SIZE["heads"], SIZE["layers"])
        w = {k: torch.tensor(p.data, dtype=torch.float64, requires_grad=True) for k, p in net.parameters()}
        mask = torch.triu(torch.full((T, T), -1e9, dtype=torch.float64), diagonal=1)
        z = forward(w, torch.from_numpy(x), SIZE["heads"], SIZE["layers"], mask)
        if label == "text":
            ref = F.cross_entropy(z, torch.from_numpy(y).reshape(-1))
        else:
            ref = -(torch.from_numpy(q) * torch.log_softmax(z, dim=-1)).sum(dim=1).mean()
        ref.backward()
        mine = loss(net(Tensor(as_input(x, V))), Tensor(target))
        mine.backward()
        diff = max(float(np.abs(p.grad - w[k].grad.numpy()).max()) for k, p in net.parameters())
        scale = max(float(np.abs(p.grad).max()) for _, p in net.parameters())
        out[label] = {"loss": float(mine.data.item()), "loss_difference": abs(float(mine.data.item()) - ref.item()),
                      "largest_gradient": scale, "largest_difference": diff}
        print(label, out[label], flush=True)
        gc.collect()
    (ROOT / "paper" / "results" / "gradcheck.json").write_text(json.dumps(out, indent=1))


def main():
    if sys.argv[1:2] == ["grad"]:
        return gradcheck()
    mode = sys.argv[1] if len(sys.argv) > 1 else "text"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else STEPS
    device = "cpu" if "cpu" in sys.argv else "cuda"

    bpe = BPE.load(OUT / "bpe-fineweb.json")
    V, T = len(bpe), SIZE["t"]
    train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")[:STRETCH]
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    per_unit = len(bpe.decode(val[:1_000_000].tolist())) / min(len(val), 1_000_000)
    xv, yv, _ = windows(val, T, 128, np.random.default_rng(1))
    xv, yv = torch.from_numpy(xv).to(device), torch.from_numpy(yv).to(device)

    np.random.seed(SEED)
    start = Transformer(V, T, SIZE["c"], SIZE["heads"], SIZE["layers"])
    w = {k: torch.tensor(p.data, dtype=torch.float32, device=device, requires_grad=True) for k, p in start.parameters()}
    names = list(w)
    assert names[0] == "E" and "head.W" in w, names[:3]
    mask = torch.triu(torch.full((T, T), -1e9, device=device), diagonal=1)
    heads, layers = SIZE["heads"], SIZE["layers"]

    opt = torch.optim.Adam(w.values(), lr=LR, betas=(0.9, 0.999), eps=1e-8)
    alpha = lambda k: 0.01 * LR if k > steps else (1 - k / steps) * LR + (k / steps) * 0.01 * LR
    if mode == "distilled":
        top = np.load(DATA / "teacher-ids.npy", mmap_mode="r")
        probs = np.load(DATA / "teacher-p.npy", mmap_mode="r")

    log, running, started = [], [], time.time()
    rng = np.random.default_rng(SEED)
    for step in range(steps + 1):
        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                val_loss = sum(F.cross_entropy(forward(w, xv[i:i + 32], heads, layers, mask), yv[i:i + 32].reshape(-1)).item()
                               for i in range(0, 128, 32)) / 4
            train_loss = float(np.mean(running)) if running else None
            log.append({"step": step, "tokens": step * BATCH * T, "train": train_loss, "val": val_loss,
                        "bits_per_char": val_loss / np.log(2) / per_unit, "seconds": time.time() - started})
            running = []
            print(f"step {step:6d}  train {train_loss or 0:.4f}  val {val_loss:.4f}  "
                  f"{log[-1]['bits_per_char']:.3f} bits/char  {time.time() - started:.0f} s", flush=True)
        if step == steps:
            break

        x, y, i = windows(train, T, BATCH, rng)
        z = forward(w, torch.from_numpy(x).to(device), heads, layers, mask)
        if mode == "distilled":
            q = torch.from_numpy(teacher_targets(top, probs, i, y, T, V)).to(device)
            loss = -(q * torch.log_softmax(z, dim=-1)).sum(dim=1).mean()
        else:
            loss = F.cross_entropy(z, torch.from_numpy(y).to(device).reshape(-1))
        for g in opt.param_groups:
            g["lr"] = alpha(step + 1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        running.append(loss.item())

    path = ROOT / "data" / "replica"
    path.mkdir(exist_ok=True)
    (path / f"{mode}-{device}-log.json").write_text(json.dumps(log))
    np.savez(path / f"transformer-{mode}-{device}.npz", **{k: v.detach().cpu().numpy() for k, v in w.items()})


if __name__ == "__main__":
    main()
