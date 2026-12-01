import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gradopsy.data import load_mnist, iterate_minibatches
from gradopsy.nn import (Sequential, Linear, ReLU, Conv2D, MaxPool2D, Flatten,
                         CrossEntropyFromLogits)
from gradopsy.optim import Adam
from gradopsy.tensor import Tensor
from gradopsy.training import Trainer

DATA = ROOT / "data" / "raw" / "mnist"

MODEL = "cnn"
BATCH = 64
LR = 1e-3
EPOCHS = 10
SEED = 0


def build(model):
    if model == "mlp":
        return Sequential(Linear(784, 256), ReLU(), Linear(256, 128), ReLU(), Linear(128, 10))
    return Sequential(Conv2D(1, 8, 5, padding=2), ReLU(), MaxPool2D(2),
                      Conv2D(8, 16, 5, padding=2), ReLU(), MaxPool2D(2),
                      Flatten(), Linear(16 * 7 * 7, 10))


def main():
    shape = (-1, 784) if MODEL == "mlp" else (-1, 1, 28, 28)
    X, y = load_mnist(DATA, "train")
    Xt, yt = load_mnist(DATA, "test")
    X, Xt = X.reshape(shape) / 255.0, Xt.reshape(shape) / 255.0

    np.random.seed(SEED)
    net = build(MODEL)
    trainer = Trainer(net, CrossEntropyFromLogits(), Adam(net.parameters(), lr=LR))

    rng = np.random.default_rng(SEED)
    for epoch in range(EPOCHS):
        for Xb, yb in iterate_minibatches(X, y, BATCH, rng=rng):
            loss = trainer.step(Xb, yb)["loss"]

        preds = np.concatenate([net(Tensor(Xt[i:i + 1000])).data.argmax(axis=1)
                                for i in range(0, len(Xt), 1000)])
        print(f"epoch {epoch + 1}/{EPOCHS}  loss {loss:.4f}  test acc {(preds == yt).mean():.4f}")


if __name__ == "__main__":
    main()
