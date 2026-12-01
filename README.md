# Gradopsy

A machine-learning engine written from scratch on top of NumPy (tensors with reverse-mode
automatic differentiation, layers, losses, first-order optimizers, BFGS and damped Newton) and a website
that runs that same engine in the browser, through Pyodide, to show it working.

**Live:** [gradopsy.rupar.workers.dev](https://gradopsy.rupar.workers.dev/)

The page loads the Python package and asks it for every prediction, gradient and training step it
draws; JavaScript only draws them.

## The engine (`src/gradopsy/`)

- **Autograd.** A `Tensor` records the graph as operations run, and `backward()` walks it in
  reverse topological order, applying each operation's own gradient rule. Broadcasting is handled
  in the backward pass.
- **Operations.** Addition, product, power, matrix product, exp, log, sum, mean, transpose,
  reshape, ReLU, sigmoid, tanh, 2D convolution and max pooling.
- **Layers and losses.** `Linear`, `Conv2D`, `MaxPool2D`, `Flatten`, `Sequential`, `MLP`; MSE,
  cross-entropy from logits (fused with the softmax), binary cross-entropy from logits, and
  cross-entropy against a whole distribution (for distillation).
- **Language models.** A byte-pair encoding tokeniser trained from scratch, and a window MLP, an
  Elman RNN and a GPT-style transformer (layer norm, causal multi-head attention, residual blocks)
  built from the same `Tensor` and `Module`.
- **Optimizers.** SGD, Momentum, RMSProp and Adam; BFGS and damped Newton with a
  finite-difference Hessian, with a strong-Wolfe line search; a linear learning-rate decay.
- **Training.** A steppable `Trainer`, early stopping, a recorder of parameter trajectories, 2D
  datasets and test surfaces for the optimizers, and an MNIST reader.

Every operation's gradient is checked against a numerical gradient (`tests/test_autograd.py`), and
the layers, optimizers and training loop have tests of their own: 141 tests in total.

## The website (`demos/`)

Vite + React, with the engine loaded into the page by Pyodide.

- **playground:** draw a 2D dataset, build a network layer by layer, and watch it train live.
  Every neuron is drawn as its own field over the plane, and the training history can be rewound.
- **recognize:** draw a digit and read it with two networks trained on MNIST by the engine. The
  whole forward pass is laid out stage by stage, and pointing at any value shows how it was
  computed, with the network's own numbers.
- **language:** type, and four models of FineWeb-Edu trained by the engine (a bigram, an MLP, an
  RNN and a transformer) predict the next character as you go. A keyboard whose keys grow with
  their probability, the history of every choice as an arithmetic-coding interval, a model that
  writes on by itself, and a map of where words live in each model.

| playground | recognize | language |
|---|---|---|
| ![playground](docs/playground.gif) | ![recognize](docs/recognize.gif) | ![language](docs/language.gif) |

## Results

### Linear regression against the closed form

The optimizers of the engine have to land on the weights of the normal equations,
$w^* = (X^\top X)^{-1} X^\top y$. Steps until $\lVert w - w^* \rVert < 10^{-6}$, on 200 points with
3 features, well conditioned and with the features on scales 1, 10 and 100 (condition number
about 9300). SGD is full-batch gradient descent with $\alpha = 1/L$, for $L$ the largest eigenvalue of
the Hessian; Momentum uses the same $\alpha$ with $\beta = 0.9$, a step about ten times larger, which
is why it is slower on the easy problem:

| optimizer | well conditioned | scales 1, 10, 100 |
|---|---:|---:|
| SGD | 9 | not in 500 |
| Momentum | 270 | not in 500 |
| Adam | 286 | 379 |
| BFGS | 7 | 8 |
| Newton | 2 | 2 |

### MNIST

MNIST test accuracy, mean ± standard deviation over three seeds, measured on the float32 weights
the website loads (`demos/public/recognize/results.json`):

| model | parameters | test accuracy | moved and resized test |
|---|---:|---:|---:|
| MLP 784 → 256 → 128 → 10 | 235,146 | 98.48 % ± 0.09 | 97.38 % |
| CNN (two conv + pool blocks, linear) | 11,274 | 98.65 % ± 0.17 | 97.49 % |

Both are trained with Adam and random scaling and shifting of the training digits, so the website
can read a digit wherever and however large it is drawn.

### Language models

Bits per character on held-out FineWeb-Edu, all four reading the same 2,048-token BPE and all
trained by the engine on the CPU. The transformer is distilled from a 156M-parameter teacher
trained in PyTorch: it learns from the teacher's 16 likeliest next tokens as well as from the text.
Its settings were chosen on a GPU with a PyTorch copy of it (below). With them, the teacher and
164M tokens it reaches 1.42; the same network with the first settings, on the text alone and 82M
tokens, reached 1.52.

| model | parameters | bits per character |
|---|---:|---:|
| bigram | 4.2M | 2.14 |
| MLP, 64 tokens side by side | 1.6M | 2.38 |
| RNN | 1.1M | 1.93 |
| transformer, 6 layers × 256 | 5.8M | 1.42 |

A PyTorch copy of the same transformer, started from the same weights and fed the same batches,
gives the same gradients to 2e-16 in float64 and the same learning curve; it was used to choose the
transformer's settings on the GPU before the engine trained it.

## The paper (`paper/`)

**Read it:** [paper/main.pdf](paper/main.pdf)

A LaTeX write-up of the engine: the autodiff, every operation with its gradient, the losses and
optimizers, how it is tested, how it runs in the browser, and the experiments. The MNIST table
comes from `paper/make_tables.py`; the language models' tables, figure and numbers from
`paper/make_language.py` (reading `paper/results/`); and the rest of the experiments (linear
regression against the closed form, learning curves, shifted digits) from the notebook
`paper/experiments.ipynb`.

## Running it

Python 3.12 or newer.

```bash
pip install -e ".[dev]"
pytest -q                                  # the 141 tests

python scripts/get_mnist.py                # MNIST into data/raw/mnist
python scripts/export_recognize.py --report     # both models x 3 seeds -> demos/public/recognize/

# the language models: FineWeb-Edu, the tokeniser, the four models, then their scores
# (pip install -e ".[corpus]", and PyTorch on a GPU for scripts/gpt/)
python scripts/gpt/fineweb_bpe.py          # FineWeb-Edu cleaned, BPE of 2,048 learned and applied
python scripts/train_bigram.py
python scripts/train_mlp.py
python scripts/train_rnn.py
python scripts/gpt/train_gpt.py           # the teacher: 7 hours of PyTorch on a GPU
python scripts/gpt/label.py                # its 16 likeliest next tokens at every position
python scripts/train_student.py student 20000
python scripts/evaluate_language.py
python scripts/embed_words.py

cd paper
python make_tables.py
python make_language.py
jupyter nbconvert --to notebook --execute --inplace experiments.ipynb
```

The website (needs Node and [uv](https://docs.astral.sh/uv/), which builds the engine's wheel):

```bash
cd demos
npm install
npm run dev
```

## License

MIT, see [LICENSE](LICENSE).
