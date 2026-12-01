import numpy as np

from gradopsy.tensor import Tensor
from gradopsy.ops import CrossEntropy, BCEWithLogits

class Loss:
    def __call__(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        return self.forward(y_pred, y_true)

    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        raise NotImplementedError


class MSE(Loss):
    """
    Implements the Mean Squere Error:
        1/n * sum[(hat(y) - y) ^ 2]
    """
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        return ((y_pred - y_true) ** 2).mean()


class CrossEntropyFromLogits(Loss):
    """
    Implements the multiclass Cross-Entropy taking the logits z (no Softmax layer before it):
        1/n * sum[-z_y + ln(sum_j exp(z_j))]
    Fused: the node is built by hand so the softmax stays out of the graph.
    """
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        z = y_pred.data
        y = y_true.data.astype(int).reshape(-1)     # labels can come as (n,) or (n, 1)

        ret = Tensor(CrossEntropy.forward(z, y), requires_grad=y_pred.requires_grad, dtype=y_pred.data.dtype)

        if y_pred.requires_grad:
            ctx = {"z": z, "y": y}

            def _backward():
                y_pred.grad += CrossEntropy.backward(ctx, ret.grad)

            ret._prev = {y_pred}
            ret._backward = _backward
            ret._op = "cross_entropy"

        return ret


class BCEWithLogitsLoss(Loss):
    """
    Implements the Binary Cross-Entropy taking the logit z:
        1/n * sum[max(z, 0) - z*y + ln(1 + exp(-|z|))]
    Same trick as the Cross-Entropy: fused so ln(1 - hat(y)) never blows up.
    """
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        z, y = y_pred.data, y_true.data.reshape(y_pred.shape)

        ret = Tensor(BCEWithLogits.forward(z, y), requires_grad=y_pred.requires_grad, dtype=y_pred.data.dtype)

        if y_pred.requires_grad:
            ctx = {"z": z, "y": y}

            def _backward():
                y_pred.grad += BCEWithLogits.backward(ctx, ret.grad)

            ret._prev = {y_pred}
            ret._backward = _backward
            ret._op = "bce_with_logits"

        return ret


class SoftCrossEntropyFromLogits(Loss):
    """
    Implements the Cross-Entropy against a whole distribution q per row instead of one label:
        1/n * sum_i sum_j[-q_ij * ln(softmax(z_i)_j)]
    With q one-hot it is the same as CrossEntropyFromLogits. Gradient: (softmax(z) - q) / n
    """
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        z, q = y_pred.data, y_true.data.reshape(y_pred.shape)

        # log-softmax, minus the max of each row so the exp never overflows
        z_max = z.max(axis=1, keepdims=True)
        log_p = z - z_max - np.log(np.exp(z - z_max).sum(axis=1, keepdims=True))

        loss = -(q * log_p).sum(axis=1).mean(keepdims=True)
        ret = Tensor(loss, requires_grad=y_pred.requires_grad, dtype=z.dtype)

        if y_pred.requires_grad:
            def _backward():
                y_pred.grad += ret.grad * (np.exp(log_p) - q) / z.shape[0]

            ret._prev = {y_pred}
            ret._backward = _backward
            ret._op = "soft_cross_entropy"

        return ret
