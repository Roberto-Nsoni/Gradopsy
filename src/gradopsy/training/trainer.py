import numpy as np

from gradopsy.tensor import Tensor
from gradopsy.nn import Module, Loss
from gradopsy.optim import Optimizer, flat_params, flat_grad


def make_snapshot(k: int, loss: float, params, opt: Optimizer) -> dict:
    """
    What one step looked like. This dict is the contract with the visualization, and both
    the Trainer and the SurfaceRunner build it, so both feed the same viz.
    """
    return {
        "k": k,
        "loss": loss,
        "lr": opt.lr,
        "grad_norm": float(np.linalg.norm(flat_grad(params))),
        "params": flat_params(params),
        "state": opt.state(),
    }


class Trainer:
    def __init__(self, model: Module, loss_f: Loss, optimizer: Optimizer, scheduler=None):
        self.model = model
        self.loss_f = loss_f
        self.opt = optimizer
        self.scheduler = scheduler

        self.k = 0

    def step(self, X, y) -> dict:
        # The batch in the same precision as the weights
        dtype = next(iter(self.model.parameters()))[1].data.dtype
        X_t, y_t = Tensor(X, dtype=dtype), Tensor(y)

        def closure():
            self.opt.zero_grad()
            loss = self.loss_f(self.model(X_t), y_t)
            loss.backward()
            return loss.data.item()

        loss = self.opt.step(closure)

        if self.scheduler is not None:
            self.scheduler.step()

        self.k += 1

        params = [p for _, p in self.model.parameters()]

        return make_snapshot(self.k, loss, params, self.opt)
