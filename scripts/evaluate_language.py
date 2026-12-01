"""The four language models on the same held-out positions of FineWeb-Edu, in bits per character.

The bits of each target token are spread over the characters it spells. The weights are kept in
float16, the ones the page downloads, and scored as such; the float32 ones are kept in
data/weights/ before they are replaced.

python scripts/evaluate_language.py [model ...]"""
import json
import sys

import numpy as np

from corpus import OUT, ROOT, held_out, name

from gradopsy.data import one_hot
from gradopsy.nn import Linear
from gradopsy.nn.language import WindowMLP, RNN, Transformer
from gradopsy.ops import Softmax
from gradopsy.tensor import Tensor

ARCHS = ["bigram", "mlp", "rnn", "transformer"]
WINDOW = 64
POSITIONS = 4000
SEED = 0
FULL = ROOT / "data" / "weights"


def build(model, saved, V):
    if model.startswith("bigram"):
        return Linear(V, V, bias=False)
    if model.startswith("mlp"):
        d = saved["E"].shape[1]
        return WindowMLP(V, saved["hidden.W"].shape[0] // d, d, saved["hidden.W"].shape[1])
    if model.startswith("rnn"):
        return RNN(V, saved["U"].shape[0])
    layers = len([k for k in saved.files if k.endswith(".ln1.gamma")])
    heads = json.loads((OUT / f"{model}-size.json").read_text())["heads"]
    return Transformer(V, saved["P"].shape[0], saved["E"].shape[1], heads, layers)


def next_probs(model, net, windows, V):
    B, T = windows.shape
    if model.startswith("bigram"):
        return Softmax.forward(net.W.data[windows[:, -1]])
    if model.startswith("mlp"):
        x = one_hot(windows[:, -net.k:].reshape(-1), V)
        return Softmax.forward(net(Tensor(x)).data)
    if model.startswith("rnn"):
        logits, _ = net([one_hot(windows[:, t], V) for t in range(T)])
        return Softmax.forward(logits[-1].data)
    x = one_hot(windows.reshape(-1), V).reshape(B, T, V)
    return Softmax.forward(net(Tensor(x)).data.reshape(B, T, V)[:, -1])


def main():
    path = OUT / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    val, V, decode = held_out()
    rng = np.random.default_rng(SEED)
    i = rng.integers(WINDOW, len(val), size=POSITIONS)
    windows = val[i[:, None] - WINDOW + np.arange(WINDOW)]
    targets = val[i]
    chars = sum(len(decode([int(t)])) for t in targets)

    for arch in ARCHS:
        model = name(arch)
        if (sys.argv[1:] and model not in sys.argv[1:]) or not (OUT / f"{model}.npz").exists():
            continue
        saved = np.load(OUT / f"{model}.npz")
        net = build(model, saved, V)
        weights = {}
        for key, p in net.parameters():
            weights[key] = saved[key].astype(np.float16)
            p.data = weights[key].astype(np.float64)
        net.freeze()

        bits = 0.0
        for s in range(0, POSITIONS, 250):
            p = next_probs(model, net, windows[s:s + 250], V)
            bits += -np.log2(p[np.arange(len(p)), targets[s:s + 250]]).sum()
        bits = float(bits / chars)

        if saved[key].dtype != np.float16:
            FULL.mkdir(parents=True, exist_ok=True)
            np.savez(FULL / f"{model}-f32.npz", **saved)
        np.savez(OUT / f"{model}.npz", **weights)
        results[model] = {"bits_per_char": round(bits, 4), "parameters": int(sum(w.size for w in weights.values())),
                          "context": 1 if arch == "bigram" else WINDOW, "unit": "tokens"}
        print(f"{model:28s} {bits:.4f} bits/char  {results[model]['parameters']:>9} parameters", flush=True)

    results["positions"] = POSITIONS
    results["uniform_bits"] = round(float(np.log2(41)), 4)
    path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
