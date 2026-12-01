import numpy as np
from typing import Any

type Array = np.typing.NDArray[Any]
type ScalarLike = int | float

def reduce_grad(grad: Array, shape: tuple[int, ...]) -> Array:
    # Expand dims
    while len(grad.shape) > len(shape):
        grad = grad.sum(axis = 0)

    # If some dim = 1 because of the "keepdims" of sum() and mean()
    for i in range(len(grad.shape)):
        (new_dim, orig_dim) = shape[i], grad.shape[i]
        if new_dim == 1 and orig_dim != 1:
            grad = grad.sum(axis = i, keepdims=True)

    return grad


# --- Operation functions ---

class Neg:
    @staticmethod
    def forward(a: Array) -> Array:
        return -a
    
    @staticmethod
    def backward(ret_grad: Array) -> Array:
        return -ret_grad

class Add:
    @staticmethod
    def forward(a: Array, b: Array) -> Array:
        return a + b

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> tuple[Array, Array]:
        a_shape, b_shape = ctx['a_shape'], ctx['b_shape']
        a_grad = reduce_grad(ret_grad, a_shape)
        b_grad = reduce_grad(ret_grad, b_shape)
        return a_grad, b_grad

class Mul:
    @staticmethod
    def forward(a: Array, b: Array) -> Array:
        return a * b

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> tuple[Array, Array]:
        a, b = ctx["a"], ctx["b"]
        a_shape, b_shape = ctx["a_shape"], ctx["b_shape"]

        a_grad = ret_grad * b
        b_grad = ret_grad * a

        a_grad = reduce_grad(a_grad, a_shape)
        b_grad = reduce_grad(b_grad, b_shape)

        return a_grad, b_grad

class MatMul:
    @staticmethod
    def forward(a: Array, b: Array) -> Array:
        return a @ b

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> tuple[Array, Array]:
        a, b = ctx["a"], ctx["b"]
        a_shape, b_shape = ctx["a_shape"], ctx["b_shape"]

        a_grad = ret_grad @ np.swapaxes(b, -1, -2)
        b_grad = np.swapaxes(a, -1, -2) @ ret_grad

        a_grad = reduce_grad(a_grad, a_shape)
        b_grad = reduce_grad(b_grad, b_shape)

        return a_grad, b_grad

class Pow:
    @staticmethod
    def forward(a: Array, b: int) -> Array:
        return a ** b

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> Array:
        a, b = ctx["a"], ctx["b"]
        a_grad = ret_grad * b * (a ** (b - 1)) 
        return a_grad
    
class Exp:
    @staticmethod
    def forward(a: Array, b: ScalarLike | None) -> Array:
        if b is None: b = np.e
        return b ** a

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> Array:
        a, b = ctx["a"], ctx["b"]
        if b is None: b = np.e
        a_grad = ret_grad * (b ** a) * np.log(b)
        return a_grad

class Log:
    @staticmethod
    def forward(a: Array, b: ScalarLike | None = None) -> Array:
        if b is None:
            return np.log(a)
        return np.log(a) / np.log(b)

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> Array:
        a, b = ctx["a"], ctx["b"]
        if b is None:
            return ret_grad * 1 / a
        a_grad = ret_grad * 1 / (a * np.log(b))
        return a_grad

class Sum:
    @staticmethod
    def forward(a: Array, axis: Any) -> Array:
        return a.sum(axis=axis, keepdims=True)

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> Array:
        a_shape = ctx["a_shape"]
        grad = np.broadcast_to(ret_grad, a_shape)
        return grad


class Mean:
    @staticmethod
    def forward(a: Array, axis: Any) -> Array:
        return a.mean(axis=axis, keepdims=True)

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> tuple[Array]:
        a_shape = ctx["a_shape"]
        size = ctx["a_size"]
        out_size = ctx["out_size"]

        N = size / out_size
        grad = np.broadcast_to(ret_grad, a_shape) / N

        return grad

# --- Activation functions ---

class ReLU:
    @staticmethod
    def forward(a: Array) -> Array:
        return np.maximum(0, a)

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> Array:
        a = ctx["a"]
        return ret_grad * (a > 0)

class Sigmoid:
    @staticmethod
    def forward(a: Array) -> Array:
        return 1 / (1 + np.exp(-a))

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> Array:
        sig = ctx["sig"] # reuse forward calc for efficiency
        grad = ret_grad * sig * (1 - sig)
        return grad

class Tanh:
    @staticmethod
    def forward(a: Array) -> Array:
        return np.tanh(a)

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> Array:
        tanh = ctx["tanh"] # reuse forward calc for efficiency
        grad = ret_grad * (1 - tanh * tanh)
        return grad

# --- Loss functions ---

class Softmax:
    """
    Softmax activation:
    softmax(z_i) = exp(z_i) / sum_j exp(z_j)
                 = exp(z_i - max(z)) / sum_j exp(z_j - max(z))
    """
    @staticmethod
    def forward(a: Array, axis: int = -1) -> Array:
        e = np.exp(a - a.max(axis=axis, keepdims=True))
        return e / e.sum(axis=axis, keepdims=True)

class CrossEntropy:
    """
    Cross-entropy over logits z, fused with softmax:
    L_CE = -1/n * sum[ln(softmax(z)_y)]
         = 1/n * sum[-z_y + ln(sum_j exp(z_j))]
    """
    @staticmethod
    def forward(z: Array, y: Array) -> Array:
        n = z.shape[0]
        zmax = z.max(axis=1, keepdims=True)
        logsumexp = zmax + np.log(np.exp(z - zmax).sum(axis=1, keepdims=True))
        return (logsumexp - z[np.arange(n), y][:, None]).mean(keepdims=True)

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> Array:
        z, y = ctx["z"], ctx["y"]
        n = z.shape[0]

        grad = Softmax.forward(z)
        grad[np.arange(n), y] -= 1

        return ret_grad * grad / n

class BCEWithLogits:
    """
    Binary cross-entropy over logits z:
    L_BCE = -1/n * sum[y*ln(sigmoid(z)) + (1-y)*ln(1-sigmoid(z))]
          = 1/n * sum[max(z, 0) - z*y + ln(1 + exp(-|z|))]
    """
    @staticmethod
    def forward(z: Array, y: Array) -> Array:
        return (np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean(keepdims=True)

    @staticmethod
    def backward(ctx: dict[str, Any], ret_grad: Array) -> Array:
        z, y = ctx["z"], ctx["y"]
        return ret_grad * (Sigmoid.forward(z) - y) / z.size
