"""Settings for the page's student, tried in PyTorch on the GPU before gradopsy trains the winner.

python scripts/gpt/sweep.py stage.json

stage.json is a list of runs, each a dict of the settings below that differ from BASE ("save" also keeps
the final weights in data/sweep/<save>.pt). Every run starts
from gradopsy's own initial weights and reads the same stretch as scripts/train_student.py; the score
is bits per character on 1,024 held-out windows. Results go to data/sweep/<name>.json."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from train_student import DATA, OUT, SEED, STRETCH, BPE, Transformer, teacher_rows, windows

torch.backends.cuda.matmul.allow_tf32 = True

BASE = {"c": 256, "heads": 8, "layers": 6, "t": 64, "act": "relu",
        "batch": 32, "tokens": 81_920_000, "lr": 1e-3, "warmup": 0, "schedule": "linear",
        "clip": 0, "decay": 0, "soft": 1.0, "seed": SEED}       # soft: weight of the teacher's loss, the rest on the text


def layer_norm(x, w, name):
    return F.layer_norm(x, x.shape[-1:], w[f"{name}.gamma"], w[f"{name}.beta"], eps=1e-5)


def linear(x, w, name):
    return x @ w[f"{name}.W"] + w[f"{name}.b"]


def forward(w, x, cfg, mask):
    B, T = x.shape
    act = torch.relu if cfg["act"] == "relu" else F.gelu
    h = w["E"][x] + w["P"]
    for l in range(cfg["layers"]):
        b = f"blocks.{l}"
        a = layer_norm(h, w, f"{b}.ln1")
        q, k, v = (linear(a, w, f"{b}.attn.{n}").reshape(B, T, cfg["heads"], -1).transpose(1, 2) for n in "qkv")
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + mask, dim=-1)
        h = h + linear((att @ v).transpose(1, 2).reshape(B, T, -1), w, f"{b}.attn.proj")
        h = h + linear(act(linear(layer_norm(h, w, f"{b}.ln2"), w, f"{b}.fc1")), w, f"{b}.fc2")
    return linear(layer_norm(h, w, "ln"), w, "head").reshape(B * T, -1)


def rate(cfg, k, steps):
    """The learning rate at step k of steps: a warmup, then down to 1% of the peak."""
    if k < cfg["warmup"]:
        return cfg["lr"] * (k + 1) / cfg["warmup"]
    f = (k - cfg["warmup"]) / max(steps - cfg["warmup"], 1)
    if cfg["schedule"] == "cosine":
        return cfg["lr"] * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * f)))
    if cfg["schedule"] == "wsd":        # hold, then the last fifth straight down
        return cfg["lr"] * (1 if f < 0.8 else 1 - 0.99 * (f - 0.8) / 0.2)
    return cfg["lr"] * (1 - 0.99 * f)


def run(cfg, data):
    train, top, probs, xv, yv, per_unit, V = data
    T, dev = cfg["t"], "cuda"
    np.random.seed(cfg["seed"])
    start = Transformer(V, T, cfg["c"], cfg["heads"], cfg["layers"])
    w = {k: torch.tensor(p.data, dtype=torch.float32, device=dev, requires_grad=True) for k, p in start.parameters()}
    mask = torch.triu(torch.full((T, T), -1e9, device=dev), diagonal=1)

    flat = [p for k, p in w.items() if p.ndim == 2 and k not in ("E", "P")]
    rest = [p for k, p in w.items() if not (p.ndim == 2 and k not in ("E", "P"))]
    opt = torch.optim.AdamW([{"params": flat, "weight_decay": cfg["decay"]}, {"params": rest, "weight_decay": 0}],
                            lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-8)

    steps = cfg["tokens"] // (cfg["batch"] * T)
    rng, curve, started = np.random.default_rng(cfg["seed"]), [], time.time()

    def score():
        with torch.no_grad():
            nll = sum(F.cross_entropy(forward(w, xv[i:i + 256], cfg, mask), yv[i:i + 256].reshape(-1)).item()
                      for i in range(0, len(xv), 256)) / (len(xv) // 256)
        return nll / math.log(2) / per_unit

    for step in range(steps):
        x, y, i = windows(train, T, cfg["batch"], rng)
        z = forward(w, torch.from_numpy(x).to(dev), cfg, mask)
        loss = 0
        if cfg["soft"] > 0:
            ids, p = (torch.from_numpy(a).to(dev) for a in teacher_rows(top, probs, i, y, T, V))
            loss = loss - cfg["soft"] * (p * torch.log_softmax(z, dim=-1).gather(1, ids)).sum(dim=1).mean()
        if cfg["soft"] < 1:
            loss = loss + (1 - cfg["soft"]) * F.cross_entropy(z, torch.from_numpy(y).to(dev).reshape(-1))
        for g in opt.param_groups:
            g["lr"] = rate(cfg, step, steps)
        opt.zero_grad()
        loss.backward()
        if cfg["clip"]:
            torch.nn.utils.clip_grad_norm_(w.values(), cfg["clip"])
        opt.step()
        if not math.isfinite(loss.item() if step % 100 == 0 else 0.0):
            return {"bits_per_char": float("nan"), "curve": curve, "diverged": step}
        if (step + 1) % max(steps // 20, 1) == 0:
            curve.append([(step + 1) * cfg["batch"] * T, score()])
    if cfg.get("save"):
        torch.save({k: p.detach().cpu() for k, p in w.items()}, ROOT / "data" / "sweep" / f"{cfg['save']}.pt")
    return {"bits_per_char": curve[-1][1], "curve": curve, "seconds": time.time() - started,
            "parameters": sum(p.numel() for p in w.values())}


def main():
    stage = json.loads(Path(sys.argv[1]).read_text())
    bpe = BPE.load(OUT / "bpe-fineweb.json")
    V = len(bpe)
    train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")[:STRETCH]
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    per_unit = len(bpe.decode(val[:1_000_000].tolist())) / min(len(val), 1_000_000)
    top = np.load(DATA / "teacher-ids.npy", mmap_mode="r")
    probs = np.load(DATA / "teacher-p.npy", mmap_mode="r")
    out = ROOT / "data" / "sweep"
    out.mkdir(exist_ok=True)

    for spec in stage:
        cfg = {**BASE, **spec}
        name = spec.get("name") or "-".join(f"{k}={v}" for k, v in spec.items())
        if (out / f"{name}.json").exists():
            continue
        xv, yv, _ = windows(val, cfg["t"], 1024, np.random.default_rng(1))
        xv, yv = torch.from_numpy(xv).cuda(), torch.from_numpy(yv).cuda()
        result = run(cfg, (train, top, probs, xv, yv, per_unit, V))
        (out / f"{name}.json").write_text(json.dumps({"config": cfg, **result}))
        print(f"{name:40s} {result['bits_per_char']:.4f} bits/char  {result.get('seconds', 0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
