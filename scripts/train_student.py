"""A small transformer for the page, trained by gradopsy on FineWeb-Edu in the teacher's tokens.

python scripts/train_student.py text|distilled|student [steps] [resume]

text: the next token of the text, as every other model here learned. distilled: the teacher's
whole guess at it, its 16 likeliest tokens (scripts/gpt/label.py), renormalised. Both read windows
from the same stretch of the corpus, so the only thing that differs between them is what they are
asked to copy. student: the settings the sweep in PyTorch chose (scripts/gpt/sweep.py), with 70% of
the target the teacher's guess and 30% the text."""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gradopsy.data import one_hot
from gradopsy.data.bpe import BPE
from gradopsy.nn import CrossEntropyFromLogits, SoftCrossEntropyFromLogits
from gradopsy.nn.language import Transformer
from gradopsy.optim import Adam, LinearDecay
from gradopsy.tensor import Tensor
from gradopsy.training import Trainer

DATA = ROOT / "data" / "processed" / "fineweb-bpe"
OUT = ROOT / "demos" / "public" / "language"

SIZE = {"t": 64, "c": 256, "heads": 8, "layers": 6}
STRETCH = 100_000_000       # tokens at the start of the training split the students read from
RUNS = {
    "text":      {"batch": 32, "lr": 1e-3, "warmup": 0, "schedule": "linear", "soft": 0.0, "steps": 40_000},
    "distilled": {"batch": 32, "lr": 1e-3, "warmup": 0, "schedule": "linear", "soft": 1.0, "steps": 40_000},
    "student":   {"batch": 128, "lr": 6e-3, "warmup": 200, "schedule": "wsd", "soft": 0.7, "steps": 20_000},
}
BATCH = 32                  # the sweep's and the replica's starting point
LR = 1e-3
STEPS = 40_000
EVAL_EVERY = 500
SAVE_EVERY = 1000
SEED = 0
FLOAT = np.float32


def windows(ids, t, size, rng):
    i = rng.integers(0, len(ids) - t - 1, size=size)
    seq = ids[i[:, None] + np.arange(t + 1)].astype(np.int64)
    return seq[:, :-1], seq[:, 1:], i


def teacher_rows(top, probs, i, y, t, V):
    """The teacher's top tokens and their renormalised probabilities at the t targets of each window.
    The last rows of the stretch were never labelled; there the text's own next token stands in."""
    rows = i[:, None] + np.arange(t)
    ids, p = top[rows].reshape(-1, top.shape[1]).astype(np.int64), probs[rows].reshape(-1, top.shape[1]).astype(FLOAT)
    blank = p.sum(axis=1) == 0
    ids[blank] = (y.reshape(-1)[blank, None] + np.arange(top.shape[1])) % V   # distinct, all but the first at 0
    p[blank, 0] = 1
    return ids, p / p.sum(axis=1, keepdims=True)


def teacher_targets(top, probs, i, y, t, V):
    """The same as dense rows that sum to one."""
    ids, p = teacher_rows(top, probs, i, y, t, V)
    q = np.zeros((len(ids), V), dtype=FLOAT)
    np.put_along_axis(q, ids, p, axis=1)
    return q


def mixed_targets(top, probs, i, y, t, V, soft):
    """soft of the teacher's distribution and the rest on the text's own next token. Cross-entropy is
    linear in its target, so this is the same as weighting the two losses."""
    q = soft * teacher_targets(top, probs, i, y, t, V)
    q[np.arange(len(q)), y.reshape(-1)] += 1 - soft
    return q


class WarmupHoldDecay:
    """Up to alpha_0 in the first warmup steps, held there, and straight down to 1% of it over the last fifth."""
    def __init__(self, optimizer, alpha_0, warmup, k_max):
        self.opt, self.alpha_0, self.warmup, self.k_max = optimizer, alpha_0, warmup, k_max
        self.k = 1
        self.opt.lr = self.alpha(self.k)

    def alpha(self, k):
        if k <= self.warmup:
            return self.alpha_0 * k / self.warmup
        f = (k - self.warmup) / max(self.k_max - self.warmup, 1)
        return self.alpha_0 * (1 if f < 0.8 else 1 - 0.99 * (f - 0.8) / 0.2)

    def step(self):
        self.k += 1
        self.opt.lr = self.alpha(self.k)


def as_input(x, V):
    B, T = x.shape
    return one_hot(x.reshape(-1), V).reshape(B, T, V)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "text"
    run = RUNS[mode]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else run["steps"]
    resume = "resume" in sys.argv
    name = f"transformer-fineweb-{mode}"
    batch, soft = run["batch"], run["soft"]

    bpe = BPE.load(OUT / "bpe-fineweb.json")
    V, T = len(bpe), SIZE["t"]
    train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")[:STRETCH]
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    per_unit = len(bpe.decode(val[:1_000_000].tolist())) / min(len(val), 1_000_000)

    # the same 128 held-out windows every time, so the curve moves only because the model does
    xv, yv, _ = windows(val, T, 128, np.random.default_rng(1))
    size = {**SIZE, "corpus": "fineweb", "unit": "tokens", "vocab": V, "mode": mode, **run, "steps": steps}

    np.random.seed(SEED)
    net = Transformer(V, T, SIZE["c"], SIZE["heads"], SIZE["layers"])
    for _, p in net.parameters():
        p.data = p.data.astype(FLOAT)
    opt = Adam(net.parameters(), lr=run["lr"])
    if run["schedule"] == "wsd":
        scheduler = WarmupHoldDecay(opt, run["lr"], run["warmup"], steps)
    else:
        scheduler = LinearDecay(opt, run["lr"], steps)
    loss = SoftCrossEntropyFromLogits() if soft > 0 else CrossEntropyFromLogits()
    trainer = Trainer(net, loss, opt, scheduler=scheduler)
    if soft > 0:
        top = np.load(DATA / "teacher-ids.npy", mmap_mode="r")
        probs = np.load(DATA / "teacher-p.npy", mmap_mode="r")

    log, first = [], 0
    if resume:
        saved = np.load(OUT / f"{name}.npz")
        for key, p in net.parameters():
            p.data = saved[key].astype(FLOAT)
        log = json.loads((OUT / f"{name}-log.json").read_text())
        first = max(e["step"] for e in log if e["step"] % SAVE_EVERY == 0)
        log = [e for e in log if e["step"] < first]
        scheduler.k = trainer.k = first
        opt.lr = scheduler.alpha(first)
        if (OUT / f"{name}-adam.npz").exists():
            state = np.load(OUT / f"{name}-adam.npz")
            opt.m = [state[f"m{j}"] for j in range(len(opt.m))]
            opt.v = [state[f"v{j}"] for j in range(len(opt.v))]
            opt.k = int(state["k"])
        print(f"resuming {name} at step {first}", flush=True)

    running, started = [], time.time()
    rng = np.random.default_rng(SEED + first)
    for step in range(first, steps + 1):
        if step % EVAL_EVERY == 0:
            val_loss = 0
            for i in range(0, len(xv), 32):
                z = net(Tensor(as_input(xv[i:i + 32], V), dtype=FLOAT))
                val_loss += CrossEntropyFromLogits()(z, Tensor(yv[i:i + 32])).data.item() / 4
            train_loss = float(np.mean(running)) if running else None
            log.append({"step": step, "tokens": step * batch * T, "train": train_loss, "val": val_loss,
                        "bits_per_char": val_loss / np.log(2) / per_unit})
            (OUT / f"{name}-log.json").write_text(json.dumps(log))
            running = []
            hours = (time.time() - started) / 3600
            print(f"step {step:6d}  train {train_loss or 0:.4f}  val {val_loss:.4f}  {log[-1]['bits_per_char']:.3f} bits/char  {hours:.2f} h", flush=True)

        if step % SAVE_EVERY == 0 and step > 0:
            net.save(OUT / f"{name}.npz")
            (OUT / f"{name}-size.json").write_text(json.dumps(size))
            if mode == "student":       # keeps Adam too, so a resume carries on where it stopped
                np.savez(OUT / f"{name}-adam.npz", k=opt.k, **{f"m{j}": m for j, m in enumerate(opt.m)},
                         **{f"v{j}": v for j, v in enumerate(opt.v)})
        if run["schedule"] == "wsd" and step == int(0.8 * steps):
            net.save(OUT / f"{name}-hold.npz")      # before the decay: a longer run can start again from here
        if step == steps:
            break

        x, y, i = windows(train, T, batch, rng)
        target = mixed_targets(top, probs, i, y, T, V, soft) if soft > 0 else y
        running.append(trainer.step(as_input(x, V), target)["loss"])
        gc.collect()        # autograd's graph is made of cycles; without this every step's arrays pile up

    net.save(OUT / f"{name}.npz")
    (OUT / f"{name}-size.json").write_text(json.dumps(size))


if __name__ == "__main__":
    main()
