import json

import numpy as np

from corpus import OUT, args, load, name

from gradopsy.data import one_hot, iterate_minibatches
from gradopsy.nn import Linear, CrossEntropyFromLogits
from gradopsy.ops import Softmax
from gradopsy.optim import Adam
from gradopsy.tensor import Tensor
from gradopsy.training import Trainer

BATCH = 4096
LR = 0.1
SEED = 0


def main():
    steps = args(0)                  # 0: one whole pass over the training text
    model = name("bigram")
    ids, V, per_unit, decode = load()
    cut = int(0.9 * len(ids))
    x, y = ids[:cut - 1], ids[1:cut]
    xv, yv = ids[cut:-1][:20_000], ids[cut + 1:][:20_000]

    net = Linear(V, V, bias=False)
    net.W.data = np.zeros((V, V), dtype=np.float32)
    trainer = Trainer(net, CrossEntropyFromLogits(), Adam(net.parameters(), lr=LR))

    rng = np.random.default_rng(SEED)
    for step, (xb, yb) in enumerate(iterate_minibatches(x, y, BATCH, rng=rng)):
        loss = trainer.step(one_hot(xb, V), yb)["loss"]
        if step % 100 == 0:
            print(f"step {step:6d}  loss {loss:.4f}")
        if steps and step + 1 >= steps:
            break

    val = CrossEntropyFromLogits()(net(Tensor(one_hot(xv, V), dtype=np.float32)), Tensor(yv)).data.item()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{model}-log.json").write_text(json.dumps([{"step": step, "val": val, "bits_per_char": val / np.log(2) / per_unit}]))
    net.save(OUT / f"{model}.npz")

    P = Softmax.forward(net.W.data)
    out = [int(ids[0])]
    for _ in range(150):
        out.append(int(rng.choice(V, p=P[out[-1]])))
    print(decode(out))


if __name__ == "__main__":
    main()
