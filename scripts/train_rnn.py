import json

import numpy as np

from corpus import OUT, args, load, name

from gradopsy.data import one_hot
from gradopsy.nn import CrossEntropyFromLogits
from gradopsy.nn.language import RNN
from gradopsy.ops import Softmax
from gradopsy.optim import Adam
from gradopsy.tensor import Tensor

H = 256
T = 64
BATCH = 64
LR = 2e-3
CLIP = 1.0
STEPS = 2_500
SEED = 0
FLOAT = np.float32


def rnn_loss(net, xs, ys):
    loss_f = CrossEntropyFromLogits()
    logits, _ = net(xs)
    loss = 0
    for z, y in zip(logits, ys):
        loss = loss + loss_f(z, Tensor(y))
    return loss * (1 / len(xs))


def sequences(ids, t, size, rng):
    i = rng.integers(0, len(ids) - t - 1, size=size)
    seq = ids[i[:, None] + np.arange(t + 1)]
    return seq[:, :-1], seq[:, 1:]


def as_steps(x, y, V):
    xs = [one_hot(x[:, t], V) for t in range(x.shape[1])]
    ys = [y[:, t] for t in range(y.shape[1])]
    return xs, ys


def clip_gradients(params, max_norm):
    norm = np.sqrt(sum((p.grad ** 2).sum() for p in params))
    if norm > max_norm:
        for p in params:
            p.grad *= max_norm / norm


def main():
    steps = args(STEPS)
    model = name("rnn")
    ids, V, per_unit, decode = load()

    cut = int(0.9 * len(ids))
    train, val = ids[:cut], ids[cut:]

    # the same held-out sequences every time, so the curve moves only because the model does
    xv, yv = sequences(val, T, 128, np.random.default_rng(1))
    OUT.mkdir(parents=True, exist_ok=True)
    log = []

    np.random.seed(SEED)
    net = RNN(V, H)
    for _, p in net.parameters():
        p.data = p.data.astype(FLOAT)            # float32: twice the text in the same hours
    params = [p for _, p in net.parameters()]
    opt = Adam(net.parameters(), lr=LR)

    rng = np.random.default_rng(SEED)
    for step in range(steps):
        x, y = sequences(train, T, BATCH, rng)

        opt.zero_grad()
        loss = rnn_loss(net, *as_steps(x, y, V))
        loss.backward()
        clip_gradients(params, CLIP)
        opt.step()

        if step % 500 == 0:
            val_loss = rnn_loss(net, *as_steps(xv, yv, V)).data.item()
            log.append({"step": step, "chars": round(step * BATCH * T * per_unit), "train": loss.data.item(), "val": val_loss,
                        "bits_per_char": val_loss / np.log(2) / per_unit})
            (OUT / f"{model}-log.json").write_text(json.dumps(log))
            print(f"step {step:6d}  loss {loss.data.item():.4f}  val {val_loss:.4f}  {log[-1]['bits_per_char']:.3f} bits/char", flush=True)

    net.save(OUT / f"{model}.npz")

    W, U, b = net.W.data, net.U.data, net.b.data
    Wo, bo = net.out.W.data, net.out.b.data
    h, out = np.zeros(H), [int(ids[0])]
    for _ in range(150):
        h = np.tanh(W[out[-1]] + h @ U + b)
        p = Softmax.forward(h @ Wo + bo)
        out.append(int(rng.choice(V, p=p / p.sum())))
    print(decode(out))


if __name__ == "__main__":
    main()
