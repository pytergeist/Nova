import numpy as np

from nova import memory
from nova.src.backend.core import Tensor, grad_tape


def ones(*shape):
    return Tensor(np.ones(shape, dtype=np.float32), requires_grad=True)


def test_gradient_memory_does_not_grow_with_steps():
    weight = ones(10, 10)

    def step():
        x = ones(8, 10)
        with grad_tape():
            (x @ weight).backward()

    step()
    after_one = memory.stats()["allocated_bytes"]
    for _ in range(20):
        step()
    assert memory.stats()["allocated_bytes"] == after_one


def test_gradient_outlives_tape_and_copy_is_freed_with_tensor():
    before = memory.stats()["allocated_bytes"]
    x = ones(10, 10)
    with grad_tape():
        (x + x).backward()
    np.testing.assert_array_equal(x.grad.to_numpy(), np.full((10, 10), 2.0))
    del x
    assert memory.stats()["allocated_bytes"] == before


def test_tensor_reused_in_a_different_position_on_a_new_tape():
    w, other = ones(2), ones(2)
    with grad_tape():
        (w * Tensor([5.0, 5.0])).backward()
    with grad_tape():
        # `other` now takes the position `w` had on the first tape.
        doubled = other * Tensor([2.0, 2.0])
        (doubled + w * Tensor([3.0, 3.0])).backward()
    np.testing.assert_array_equal(other.grad.to_numpy(), [2.0, 2.0])
    np.testing.assert_array_equal(w.grad.to_numpy(), [3.0, 3.0])
