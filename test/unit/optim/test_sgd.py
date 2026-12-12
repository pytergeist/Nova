import uuid

import numpy as np
import pytest

from nova.src.backend.core import Tensor, grad_tape
from nova.src.backend.parameter import Parameter
from nova.src.optim.sgd import SGD


@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_sgd_matches_reference_over_several_steps(momentum):
    lr = 0.1
    start = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    param = Parameter(
        uuid=uuid.uuid4(),
        name="w",
        trainable=True,
        tensor=Tensor(start, requires_grad=True),
        requires_grad=True,
    )
    optimiser = SGD([param], lr=lr, momentum=momentum)
    optimiser.build()

    expected, velocity = start.copy(), np.zeros_like(start)
    for _ in range(5):
        with grad_tape():
            (param.tensor * param.tensor).backward()
        optimiser.step()

        velocity = momentum * velocity + (1 - momentum) * 2 * expected
        expected = expected - lr * velocity
        np.testing.assert_allclose(param.tensor.to_numpy(), expected, rtol=1e-5)
