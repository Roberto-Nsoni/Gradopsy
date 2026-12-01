"""The word map: what each model holds after reading a space and a word, for the 2,000 commonest words.

python scripts/embed_words.py [model ...]"""
import json
import sys

import numpy as np

from corpus import OUT, load, name
from evaluate_language import ARCHS, build

from gradopsy.data import one_hot
from gradopsy.data.bpe import BPE
from gradopsy.tensor import Tensor

WORDS = 2000


def frequent_words(text, n):
    counts = {}
    for word in text.split():
        word = word.strip(".,'")
        if len(word) >= 2:
            counts[word] = counts.get(word, 0) + 1
    return sorted(counts, key=counts.get, reverse=True)[:n]


def word_vector(arch, net, encode, V, word):
    """What the model holds after reading a space and the word: the vector it predicts from."""
    ids = encode(" " + word)
    if arch == "mlp":
        window = (list(encode("\n")) * net.k + list(ids))[-net.k:]
        return net.features(Tensor(one_hot(np.array(window), V))).data[0]
    if arch == "rnn":
        _, h = net([one_hot(ids[t:t + 1], V) for t in range(len(ids))])
        return h.data[0]
    x = one_hot(ids, V).reshape(1, len(ids), V)
    return net.features(Tensor(x)).data[0, -1]


def main():
    ids, V, _, decode = load()
    bpe = BPE.load(OUT / "bpe-fineweb.json")
    encode = lambda text: np.array(bpe.encode(text))
    words = frequent_words(decode(ids[:5_000_000].tolist()), WORDS)       # the commonest words of the text the models read
    (OUT / "words.json").write_text(json.dumps(words))
    print(f"{len(words)} words, from {words[:8]} to {words[-4:]}")

    for arch in ARCHS[1:]:
        model = name(arch)
        if (sys.argv[1:] and model not in sys.argv[1:]) or not (OUT / f"{model}.npz").exists():
            continue
        saved = np.load(OUT / f"{model}.npz")
        net = build(model, saved, V)
        for key, p in net.parameters():
            p.data = saved[key].astype(np.float64)
        net.freeze()

        vectors = np.array([word_vector(arch, net, encode, V, w) for w in words])
        mean = vectors.mean(axis=0)
        _, s, vt = np.linalg.svd(vectors - mean, full_matrices=False)
        axes = vt[:2]
        coords = (vectors - mean) @ axes.T
        share = float((s[:2] ** 2).sum() / (s ** 2).sum())

        np.savez(OUT / f"words-{model}.npz", vectors=vectors.astype(np.float16), mean=mean.astype(np.float32),
                 axes=axes.astype(np.float32), coords=coords.astype(np.float32), share=np.float32(share))
        print(f"{model:28s} {vectors.shape[1]} dimensions, two axes hold {share:.0%}", flush=True)


if __name__ == "__main__":
    main()
