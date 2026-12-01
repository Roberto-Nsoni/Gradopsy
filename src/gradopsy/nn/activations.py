import numpy as np

from gradopsy.tensor import Tensor
from gradopsy.nn.module import Module

class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()

class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()

class GELU(Module):
    """
    GELU in its tanh approximation:
        x * phi(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    """
    def forward(self, x: Tensor) -> Tensor:
        return 0.5 * x * (1 + (float(np.sqrt(2 / np.pi)) * (x + 0.044715 * x ** 3)).tanh())
