import operator

import numpy as np
import pytest

from nova.src.backend.core import Tensor

OPS = [
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.pow,
    operator.ge,
    operator.gt,
]
# Larger than a SIMD register, with values either side of every scalar.
X = np.linspace(0.5, 4.0, 10, dtype=np.float32)


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize(
    "a, b",
    [
        (np.array([2.0], dtype=np.float32), X),
        (X, np.array([2.0], dtype=np.float32)),
        (np.array([[1.5], [2.5]], dtype=np.float32), X.reshape(2, 5)),
        (X.reshape(2, 5), np.array([[1.5], [2.5]], dtype=np.float32)),
    ],
    ids=["scalar-tensor", "tensor-scalar", "column-matrix", "matrix-column"],
)
def test_broadcast_keeps_operand_order(op, a, b):
    x, y = Tensor(a, requires_grad=False), Tensor(b, requires_grad=False)
    result = op(x, y).to_numpy()
    np.testing.assert_allclose(result, op(a, b).astype(np.float32), rtol=1e-5)
