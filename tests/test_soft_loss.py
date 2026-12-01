import numpy as np

from gradopsy.nn import CrossEntropyFromLogits, SoftCrossEntropyFromLogits
from gradopsy.tensor import Tensor


def test_one_hot_targets_match_the_hard_loss():
    rng = np.random.default_rng(0)
    z, y = rng.normal(size=(5, 7)), rng.integers(0, 7, 5)
    a, b = Tensor(z, requires_grad=True), Tensor(z, requires_grad=True)
    soft, hard = SoftCrossEntropyFromLogits()(a, Tensor(np.eye(7)[y])), CrossEntropyFromLogits()(b, Tensor(y))
    soft.backward()
    hard.backward()
    assert np.allclose(soft.data, hard.data) and np.allclose(a.grad, b.grad)


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    z, q = rng.normal(size=(4, 6)), rng.dirichlet(np.ones(6), 4)
    t = Tensor(z, requires_grad=True)
    SoftCrossEntropyFromLogits()(t, Tensor(q)).backward()
    f = lambda zz: SoftCrossEntropyFromLogits()(Tensor(zz), Tensor(q)).data.item()
    num = np.zeros_like(z)
    for i in range(4):
        for j in range(6):
            d = np.zeros_like(z)
            d[i, j] = 1e-6
            num[i, j] = (f(z + d) - f(z - d)) / 2e-6
    assert np.allclose(num, t.grad, atol=1e-8)
