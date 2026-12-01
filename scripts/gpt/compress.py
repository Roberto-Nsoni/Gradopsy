"""Smaller copies of a trained transformer, scored the same way as scripts/gpt/sweep.py.

python scripts/gpt/compress.py quantize weights.npz
python scripts/gpt/compress.py svd data/sweep/<run>.pt tokens [tokens ...]

quantize: every matrix rounded to float16, to int8 with a scale per column, and to int4 with a scale per
32 rows of a column; the score and the size of each. svd: every matrix inside the blocks replaced by two
thin ones, at the one rank that brings the whole model down to the student's parameters, scored as it
is and again after training it on the given numbers of tokens. Results go to data/sweep/compress-*.json."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "gpt"))
from train_student import DATA, OUT, SEED, STRETCH, BPE, teacher_rows, windows
from sweep import BASE, forward

STUDENT = 5_806_080
MATRICES = ("attn.q.W", "attn.k.W", "attn.v.W", "attn.proj.W", "fc1.W", "fc2.W")


def load_data():
    bpe = BPE.load(OUT / "bpe-fineweb.json")
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    per_unit = len(bpe.decode(val[:1_000_000].tolist())) / min(len(val), 1_000_000)
    xv, yv, _ = windows(val, BASE["t"], 1024, np.random.default_rng(1))
    return len(bpe), per_unit, torch.from_numpy(xv).cuda(), torch.from_numpy(yv).cuda()


def shape_of(w):
    c = w["E"].shape[1]
    layers = sum(k.endswith("ln1.gamma") for k in w)
    return {**BASE, "c": c, "layers": layers, "heads": c // 32}


def score(w, cfg, data):
    V, per_unit, xv, yv = data
    mask = torch.triu(torch.full((cfg["t"], cfg["t"]), -1e9, device="cuda"), diagonal=1)
    with torch.no_grad():
        nll = sum(F.cross_entropy(forward(w, xv[i:i + 256], cfg, mask), yv[i:i + 256].reshape(-1)).item()
                  for i in range(0, len(xv), 256)) / (len(xv) // 256)
    return nll / math.log(2) / per_unit


def rounded(W, bits, group):
    """W with each column cut into groups of rows, each group on 2^(bits-1)-1 steps either side of zero."""
    rows, cols = W.shape
    g = W.reshape(rows // group, group, cols) if rows % group == 0 else W[None]
    top = 2 ** (bits - 1) - 1
    scale = g.abs().amax(dim=1, keepdim=True) / top
    return (torch.round(g / scale.clamp(min=1e-12)) * scale).reshape(rows, cols)


def quantize(path):
    data = load_data()
    w = {k: torch.tensor(v, dtype=torch.float32, device="cuda") for k, v in np.load(path).items()}
    cfg = shape_of(w)
    n = sum(p.numel() for p in w.values())
    matrices = [k for k, p in w.items() if p.ndim == 2]
    in_matrices = sum(w[k].numel() for k in matrices)
    out = {}
    for label, bits, change in [("float32", 32, lambda W: W), ("float16", 16, lambda W: W.half().float()),
                                ("int8", 8, lambda W: rounded(W, 8, W.shape[0])), ("int4", 4, lambda W: rounded(W, 4, 32))]:
        q = {k: change(p) if k in matrices else p for k, p in w.items()}
        mb = (in_matrices * bits + (n - in_matrices) * 32) / 8 / 2 ** 20
        out[label] = {"bits_per_char": score(q, cfg, data), "megabytes": mb}
        print(f"{label:8s} {out[label]['bits_per_char']:.4f} bits/char  {mb:5.1f} MB", flush=True)
    (ROOT / "data" / "sweep" / f"compress-quantize-{Path(path).stem}.json").write_text(json.dumps(out))


def factored(full, r):
    """Each block matrix as A @ B of rank r, from its singular value decomposition."""
    p = {}
    for k, W in full.items():
        if any(k.endswith(m) for m in MATRICES):
            U, S, Vt = torch.linalg.svd(W, full_matrices=False)
            p[k + ".A"] = (U[:, :r] * S[:r].sqrt()).contiguous()
            p[k + ".B"] = (S[:r].sqrt()[:, None] * Vt[:r]).contiguous()
        else:
            p[k] = W.clone()
    return p


def joined(p):
    w = {k: v for k, v in p.items() if not k.endswith((".A", ".B"))}
    for k in p:
        if k.endswith(".A"):
            w[k[:-2]] = p[k] @ p[k[:-2] + ".B"]
    return w


def rank_for(full, budget):
    kept = sum(W.numel() for k, W in full.items() if not any(k.endswith(m) for m in MATRICES))
    per_rank = sum(sum(W.shape) for k, W in full.items() if any(k.endswith(m) for m in MATRICES))
    return (budget - kept) // per_rank


def train(p, cfg, tokens, data, lr=1e-3, warmup=100):
    V = data[0]
    train_ids = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")[:STRETCH]
    top = np.load(DATA / "teacher-ids.npy", mmap_mode="r")
    probs = np.load(DATA / "teacher-p.npy", mmap_mode="r")
    params = [v.requires_grad_() for v in p.values()]
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    T, batch = cfg["t"], 128
    mask = torch.triu(torch.full((T, T), -1e9, device="cuda"), diagonal=1)
    steps, rng = tokens // (batch * T), np.random.default_rng(SEED + 1)
    for step in range(steps):
        x, y, i = windows(train_ids, T, batch, rng)
        z = forward(joined(p), torch.from_numpy(x).cuda(), cfg, mask)
        ids, q = (torch.from_numpy(a).cuda() for a in teacher_rows(top, probs, i, y, T, V))
        loss = -0.7 * (q * torch.log_softmax(z, dim=-1).gather(1, ids)).sum(dim=1).mean() \
            + 0.3 * F.cross_entropy(z, torch.from_numpy(y).cuda().reshape(-1))
        for g in opt.param_groups:
            g["lr"] = lr * min((step + 1) / warmup, 1 - 0.99 * step / steps)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for v in params:
        v.requires_grad_(False)


def svd(path, budgets):
    data = load_data()
    full = {k: v.cuda() for k, v in torch.load(path).items()}
    cfg = shape_of(full)
    r = rank_for(full, STUDENT)
    out = {"source": str(path), "parameters": sum(v.numel() for v in full.values()), "rank": int(r),
           "c": cfg["c"], "layers": cfg["layers"], "full": score(full, cfg, data)}
    p = factored(full, r)
    out["factored_parameters"] = sum(v.numel() for v in p.values())
    out["factored"] = score(joined(p), cfg, data)
    print(f"{Path(path).stem}: {out['parameters']:,} at {out['full']:.4f} -> rank {r}, "
          f"{out['factored_parameters']:,} at {out['factored']:.4f}", flush=True)
    done = 0
    for tokens in budgets:      # each budget carries on from the one before
        train(p, cfg, tokens - done, data)
        done = tokens
        out[f"retrained_{tokens}"] = score(joined(p), cfg, data)
        print(f"  after {tokens:,} tokens: {out[f'retrained_{tokens}']:.4f}", flush=True)
    (ROOT / "data" / "sweep" / f"compress-svd-{Path(path).stem}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    if sys.argv[1] == "quantize":
        quantize(sys.argv[2])
    else:
        svd(sys.argv[2], [int(t) for t in sys.argv[3:]])
