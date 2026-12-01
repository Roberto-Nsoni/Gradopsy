import json

import numpy as np

from corpus import OUT, args, load, name

from gradopsy.data import one_hot
from gradopsy.nn import CrossEntropyFromLogits
from gradopsy.nn.language import WindowMLP
from gradopsy.ops import Softmax
from gradopsy.optim import Adam, LinearDecay
from gradopsy.tensor import Tensor
from gradopsy.training import Trainer

K = 64
D = 16
H = 512
BATCH = 128
LR = 3e-3
STEPS = 24_000
SEED = 0
FLOAT = np.float32


def windows(ids, k, size, rng):
    i = rng.integers(k, len(ids), size=size)
    xb = ids[i[:, None] - k + np.arange(k)]
    yb = ids[i]
    return xb, yb


def val_loss(net, xv, yv, V, chunk=250):
    """The held-out loss in chunks: a window of 64 one-hot tokens is large."""
    total = 0.0
    for i in range(0, len(xv), chunk):
        z = net(Tensor(one_hot(xv[i:i + chunk].reshape(-1), V), dtype=FLOAT))
        total += CrossEntropyFromLogits()(z, Tensor(yv[i:i + chunk])).data.item() * len(xv[i:i + chunk])
    return total / len(xv)


def main():
    steps = args(STEPS)
    model = name("mlp")
    ids, V, per_unit, decode = load()
    batch = BATCH

    cut = int(0.9 * len(ids))
    train, val = ids[:cut], ids[cut:]

    # the same held-out windows every time, so the curve moves only because the model does
    xv, yv = windows(val, K, 1_000, np.random.default_rng(1))
    OUT.mkdir(parents=True, exist_ok=True)
    log = []

    np.random.seed(SEED)
    net = WindowMLP(V, K, D, H)
    for _, p in net.parameters():
        p.data = p.data.astype(FLOAT)            # float32: twice the text in the same hours
    opt = Adam(net.parameters(), lr=LR)
    trainer = Trainer(net, CrossEntropyFromLogits(), opt, scheduler=LinearDecay(opt, LR, steps))

    rng = np.random.default_rng(SEED)
    for step in range(steps):
        xb, yb = windows(train, K, batch, rng)
        loss = trainer.step(one_hot(xb.reshape(-1), V), yb)["loss"]

        if step % 2000 == 0:
            v = val_loss(net, xv, yv, V)
            log.append({"step": step, "chars": round(step * batch * per_unit), "train": loss, "val": v,
                        "bits_per_char": v / np.log(2) / per_unit})
            (OUT / f"{model}-log.json").write_text(json.dumps(log))
            print(f"step {step:6d}  loss {loss:.4f}  val {v:.4f}  {log[-1]['bits_per_char']:.3f} bits/char", flush=True)

    net.save(OUT / f"{model}.npz")

    out = list(ids[:K])
    for _ in range(150):
        p = Softmax.forward(net(Tensor(one_hot(np.array(out[-K:]), V), dtype=FLOAT)).data)[0]
        out.append(int(rng.choice(V, p=p / p.sum())))
    print(decode(out[K:]))


if __name__ == "__main__":
    main()
