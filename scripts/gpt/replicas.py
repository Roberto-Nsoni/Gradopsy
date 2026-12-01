"""The models of the website trained again in PyTorch: the same starting weights, batches, optimiser
and schedule as the engine's runs (scripts/export_recognize.py, train_bigram.py, train_mlp.py,
train_rnn.py; the transformer is scripts/gpt/replica.py).

python scripts/gpt/replicas.py mnist|bigram|mlp|rnn|all
python scripts/gpt/replicas.py score

Training writes data/replica/<model>-cuda.npz with the engine's parameter names. score measures the
engine's model and PyTorch's the same way, MNIST on its test set with float32 weights and the
language models on scripts/evaluate_language.py's 4,000 held-out positions with float16 weights,
and writes paper/results/replicas.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import export_recognize as rec
import train_bigram
import train_mlp
import train_rnn
from corpus import OUT, held_out, load

from gradopsy.data import iterate_minibatches, load_mnist
from gradopsy.nn import Linear
from gradopsy.nn.language import RNN, WindowMLP

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = "cuda"
PATH = ROOT / "data" / "replica"


def start(net):
    """The engine's initial weights as float32 tensors that require a gradient."""
    return {k: torch.tensor(p.data.astype(np.float32), device=DEV, requires_grad=True) for k, p in net.parameters()}


def save(arch, w):
    PATH.mkdir(exist_ok=True)
    np.savez(PATH / f"{arch}-cuda.npz", **{k: v.detach().cpu().numpy() for k, v in w.items()})


def bigram():
    ids, V, _, _ = load()
    cut = int(0.9 * len(ids))
    x, y = ids[:cut - 1], ids[1:cut]
    W = torch.zeros((V, V), device=DEV, requires_grad=True)
    opt = torch.optim.Adam([W], lr=train_bigram.LR, betas=(0.9, 0.999), eps=1e-8)
    rng = np.random.default_rng(train_bigram.SEED)
    for xb, yb in iterate_minibatches(x, y, train_bigram.BATCH, rng=rng):
        loss = F.cross_entropy(W[torch.from_numpy(xb).to(DEV)], torch.from_numpy(yb).to(DEV))
        opt.zero_grad()
        loss.backward()
        opt.step()
    save("bigram", {"W": W})


def mlp():
    ids, V, _, _ = load()
    train = ids[:int(0.9 * len(ids))]
    steps, batch, K = train_mlp.STEPS, train_mlp.BATCH, train_mlp.K
    np.random.seed(train_mlp.SEED)
    w = start(WindowMLP(V, K, train_mlp.D, train_mlp.H))
    opt = torch.optim.Adam(w.values(), lr=train_mlp.LR, betas=(0.9, 0.999), eps=1e-8)
    alpha = lambda k: 0.01 * train_mlp.LR if k > steps else (1 - k / steps) * train_mlp.LR + (k / steps) * 0.01 * train_mlp.LR
    rng = np.random.default_rng(train_mlp.SEED)
    for step in range(steps):
        xb, yb = train_mlp.windows(train, K, batch, rng)
        emb = w["E"][torch.from_numpy(xb).to(DEV)].reshape(batch, -1)      # a one-hot times E is a row of E
        z = torch.tanh(emb @ w["hidden.W"] + w["hidden.b"]) @ w["out.W"] + w["out.b"]
        loss = F.cross_entropy(z, torch.from_numpy(yb).to(DEV))
        for g in opt.param_groups:
            g["lr"] = alpha(step + 1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    save("mlp", w)


def rnn():
    ids, V, _, _ = load()
    train = ids[:int(0.9 * len(ids))]
    steps = train_rnn.STEPS
    np.random.seed(train_rnn.SEED)
    w = start(RNN(V, train_rnn.H))
    opt = torch.optim.Adam(w.values(), lr=train_rnn.LR, betas=(0.9, 0.999), eps=1e-8)
    rng = np.random.default_rng(train_rnn.SEED)
    for step in range(steps):
        x, y = train_rnn.sequences(train, train_rnn.T, train_rnn.BATCH, rng)
        x, y = torch.from_numpy(x).to(DEV), torch.from_numpy(y).to(DEV)
        h = torch.zeros((x.shape[0], train_rnn.H), device=DEV)
        loss = 0
        for t in range(x.shape[1]):
            h = torch.tanh(w["W"][x[:, t]] + h @ w["U"] + w["b"])
            loss = loss + F.cross_entropy(h @ w["out.W"] + w["out.b"], y[:, t])
        loss = loss * (1 / x.shape[1])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(w.values(), train_rnn.CLIP)
        opt.step()
    save("rnn", w)


def mnist_forward(model, w, x):
    if model == "mlp":
        h = torch.relu(x @ w["0.W"] + w["0.b"])
        h = torch.relu(h @ w["2.W"] + w["2.b"])
        return h @ w["4.W"] + w["4.b"]
    h = F.max_pool2d(torch.relu(F.conv2d(x, w["0.W"], w["0.b"], padding=2)), 2)
    h = F.max_pool2d(torch.relu(F.conv2d(h, w["3.W"], w["3.b"], padding=2)), 2)
    return h.reshape(len(h), -1) @ w["7.W"] + w["7.b"]


def mnist():
    """Seed 0 of both networks, the one the page loads, in float64 as the engine trained it."""
    X, y = load_mnist(rec.DATA, "train")
    X = X.astype(np.float64) / 255.0
    for model in ("mlp", "cnn"):
        np.random.seed(0)
        net = rec.build(model)
        w = {k: torch.tensor(p.data, dtype=torch.float64, device=DEV, requires_grad=True) for k, p in net.parameters()}
        total = int(np.ceil(len(X) / rec.BATCH)) * rec.EPOCHS[model]
        alpha = lambda k: 0.01 * rec.LR if k > total else (1 - k / total) * rec.LR + (k / total) * 0.01 * rec.LR
        opt = torch.optim.Adam(w.values(), lr=rec.LR, betas=(0.9, 0.999), eps=1e-8)
        rng, k = np.random.default_rng(0), 0
        for epoch in range(rec.EPOCHS[model]):
            for Xb, yb in iterate_minibatches(X, y, rec.BATCH, rng=rng):
                x = torch.from_numpy(rec.augment(Xb, rng).reshape(rec.SHAPE[model])).to(DEV)
                loss = F.cross_entropy(mnist_forward(model, w, x), torch.from_numpy(yb.astype(np.int64)).to(DEV))
                k += 1
                for g in opt.param_groups:
                    g["lr"] = alpha(k)
                opt.zero_grad()
                loss.backward()
                opt.step()
            print(f"  {model} epoch {epoch + 1}", flush=True)
        save(f"mnist-{model}", w)


def score():
    import evaluate_language as ev
    val, V, decode = held_out()
    rng = np.random.default_rng(ev.SEED)
    i = rng.integers(ev.WINDOW, len(val), size=ev.POSITIONS)
    windows = val[i[:, None] - ev.WINDOW + np.arange(ev.WINDOW)]
    targets = val[i]
    chars = sum(len(decode([int(t)])) for t in targets)

    def bits(arch, path):
        saved = np.load(path)
        if arch == "bigram":
            net = Linear(V, V, bias=False)
        elif arch == "mlp":
            d = saved["E"].shape[1]
            net = WindowMLP(V, saved["hidden.W"].shape[0] // d, d, saved["hidden.W"].shape[1])
        elif arch == "rnn":
            net = RNN(V, saved["U"].shape[0])
        else:
            from gradopsy.nn.language import Transformer
            net = Transformer(V, 64, 256, 8, 6)
        for k, p in net.parameters():
            p.data = saved[k].astype(np.float16).astype(np.float64)
        net.freeze()
        total = 0.0
        for s in range(0, ev.POSITIONS, 250):
            p = ev.next_probs(arch, net, windows[s:s + 250], V)
            total += -np.log2(p[np.arange(len(p)), targets[s:s + 250]]).sum()
        return round(float(total / chars), 4)

    out = {}
    Xt, yt = load_mnist(rec.DATA, "test")
    Xt = Xt.astype(np.float64) / 255.0
    for model in ("mlp", "cnn"):
        res = json.loads((ROOT / "demos" / "public" / "recognize" / "results.json").read_text())[model]
        theirs = np.load(PATH / f"mnist-{model}-cuda.npz")
        w = {k: torch.tensor(theirs[k].astype(np.float32).astype(np.float64), device=DEV) for k in theirs.files}
        with torch.no_grad():
            pred = torch.cat([mnist_forward(model, w, torch.from_numpy(Xt[i:i + 1000].reshape(rec.SHAPE[model])).to(DEV)).argmax(1)
                              for i in range(0, len(Xt), 1000)]).cpu().numpy()
        mine = next(r for r in res["runs"] if r["seed"] == 0)["test_accuracy"]
        out[f"mnist-{model}"] = {"gradopsy": round(mine, 4), "pytorch": round(float((pred == yt).mean()), 4)}
        print(model, out[f"mnist-{model}"], flush=True)

    pairs = {"bigram": OUT / "bigram-fineweb-tokens.npz", "mlp": OUT / "mlp-fineweb-tokens.npz",
             "rnn": OUT / "rnn-fineweb-tokens.npz",
             "transformer": ROOT / "data" / "student-checkpoints" / "transformer-fineweb-text.npz"}
    for arch, mine in pairs.items():
        theirs = PATH / (f"{arch}-cuda.npz" if arch != "transformer" else "transformer-text-cuda.npz")
        out[arch] = {"gradopsy": bits(arch, mine), "pytorch": bits(arch, theirs)}
        print(arch, out[arch], flush=True)
    (ROOT / "paper" / "results" / "replicas.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "score":
        score()
    else:
        for arch in (["mnist", "bigram", "mlp", "rnn"] if what == "all" else [what]):
            {"mnist": mnist, "bigram": bigram, "mlp": mlp, "rnn": rnn}[arch]()
            print(arch, "done", flush=True)
