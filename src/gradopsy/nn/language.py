import numpy as np

from gradopsy.tensor import Tensor
from gradopsy.nn.module import Module, Linear, Sequential


def softmax(x: Tensor) -> Tensor:
    # Minus the max of each row so the exp never overflows
    e = (x - Tensor(x.data.max(axis=-1, keepdims=True), dtype=x.data.dtype)).exp()
    return e / e.sum(axis=-1)


class WindowMLP(Module):
    """A simple MLP that takes a window of k one-hot vectors and outputs a one-hot vector."""
    def __init__(self, V: int, k: int, d: int, h: int) -> None:
        super().__init__()
        self.k = k
        self.E = Tensor(np.random.normal(0, 1, (V, d)), requires_grad=True)
        self.hidden = Linear(k * d, h)
        self.out = Linear(h, V)

    def features(self, x: Tensor) -> Tensor:
        B = x.shape[0] // self.k
        emb = (x @ self.E).reshape(B, -1)

        return self.hidden(emb).tanh()

    def forward(self, x: Tensor) -> Tensor:
        return self.out(self.features(x))


class RNN(Module):
    """A simple recurrent neural network, with tanh activations and a linear output layer."""
    def __init__(self, V: int, h: int) -> None:
        super().__init__()
        self.h = h
        self.W = Tensor(np.random.normal(0, 1 / np.sqrt(V), (V, h)), requires_grad=True)
        self.U = Tensor(np.random.normal(0, 1 / np.sqrt(h), (h, h)), requires_grad=True)
        self.b = Tensor(np.zeros(h), requires_grad=True)
        self.out = Linear(h, V)

    def forward(self, xs: list, h: Tensor | None = None) -> tuple[list[Tensor], Tensor]:
        dtype = self.W.data.dtype

        if h is None:
            h = Tensor(np.zeros((xs[0].shape[0], self.h)), dtype=dtype)

        logits = []
        for x in xs:
            h = (Tensor(x, dtype=dtype) @ self.W + h @ self.U + self.b).tanh()
            logits.append(self.out(h))

        return logits, h


class LayerNorm(Module):
    """Layer normalization, applied to the last dimension of the input."""
    def __init__(self, c: int) -> None:
        super().__init__()
        self.gamma = Tensor(np.ones(c), requires_grad=True)
        self.beta = Tensor(np.zeros(c), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        centred = x - x.mean(axis=-1)
        var = (centred ** 2).mean(axis=-1)

        return centred * (var + 1e-5) ** -0.5 * self.gamma + self.beta


class Attention(Module):
    """Multi-head self-attention, with a causal mask."""
    def __init__(self, c: int, heads: int, t: int) -> None:
        super().__init__()
        self.heads = heads
        self.q = Linear(c, c)
        self.k = Linear(c, c)
        self.v = Linear(c, c)
        self.proj = Linear(c, c)

        # A very negative number above the diagonal as a mask
        self.mask = np.triu(np.full((t, t), -1e9), k=1)
        self.weights = None

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape
        dk = C // self.heads

        # (B, T, C) -> (B, heads, T, dk)
        q = self.q(x).reshape(B, T, self.heads, dk).transpose(0, 2, 1, 3)
        k = self.k(x).reshape(B, T, self.heads, dk).transpose(0, 2, 1, 3)
        v = self.v(x).reshape(B, T, self.heads, dk).transpose(0, 2, 1, 3)

        att = q @ k.transpose(0, 1, 3, 2) * (1 / np.sqrt(dk))
        att = softmax(att + Tensor(self.mask[:T, :T], dtype=att.data.dtype))
        self.weights = att.data

        out = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, C)

        return self.proj(out)


class Block(Module):
    """A transformer block: layer norm, multi-head attention, residual connection, feedforward MLP, another residual connection."""
    def __init__(self, c: int, heads: int, t: int) -> None:
        super().__init__()
        self.ln1 = LayerNorm(c)
        self.attn = Attention(c, heads, t)
        self.ln2 = LayerNorm(c)
        self.fc1 = Linear(c, 4 * c)
        self.fc2 = Linear(4 * c, c)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(self.fc1(self.ln2(x)).relu())

        return x


class Transformer(Module):
    """GPT-style transformer: a stack of blocks, with a layer norm and linear output layer."""
    def __init__(self, V: int, t: int, c: int, heads: int, layers: int) -> None:
        super().__init__()
        self.t = t
        self.E = Tensor(np.random.normal(0, 0.1, (V, c)), requires_grad=True)
        self.P = Tensor(np.random.normal(0, 0.1, (t, c)), requires_grad=True)
        self.blocks = Sequential(*[Block(c, heads, t) for _ in range(layers)])
        self.ln = LayerNorm(c)
        self.head = Linear(c, V)

    def features(self, x: Tensor) -> Tensor:
        """x is one-hot, (B, T, V). Returns the last hidden vector of every position, (B, T, C)."""
        B, T, V = x.shape

        # A text shorter than the window only uses the first T positions (only when predicting)
        if T == self.t:
            P = self.P
        else:
            P = Tensor(self.P.data[:T], dtype=self.P.data.dtype)

        h = (x.reshape(B * T, V) @ self.E).reshape(B, T, -1) + P

        return self.ln(self.blocks(h))

    def forward(self, x: Tensor) -> Tensor:
        B, T, V = x.shape

        return self.head(self.features(x)).reshape(B * T, V)
