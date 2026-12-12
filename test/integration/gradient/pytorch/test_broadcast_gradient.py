"""Gradients of broadcast and reduced tensors must have the tensor's own shape."""

import numpy as np
import pytest
import torch

from nova.src.backend.core import Tensor, grad_tape

RNG = np.random.default_rng(0)
OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "maximum": lambda a, b: a.maximum(b),
}


def values(shape):
    return RNG.uniform(0.5, 2.0, size=shape).astype(np.float32)


def nova_grads(fn, *arrays):
    tensors = [Tensor(a, requires_grad=True) for a in arrays]
    with grad_tape():
        out = fn(*tensors)
        out.backward()
    return out.to_numpy(), [t.grad.to_numpy() for t in tensors]


def torch_grads(fn, *arrays):
    tensors = [torch.tensor(a, requires_grad=True) for a in arrays]
    out = fn(*tensors)
    out.backward(torch.ones_like(out))
    return out.detach().numpy(), [t.grad.numpy() for t in tensors]


def assert_same_grads(fn, *arrays):
    out, grads = nova_grads(fn, *arrays)
    expected_out, expected_grads = torch_grads(fn, *arrays)
    np.testing.assert_allclose(out.reshape(expected_out.shape), expected_out, rtol=1e-5)
    for grad, expected in zip(grads, expected_grads):
        assert grad.shape == expected.shape
        np.testing.assert_allclose(grad, expected, rtol=1e-5)


@pytest.mark.parametrize("op", ["add", "sub"])
@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        ((4, 3), (3,)),
        ((3,), (4, 3)),
        ((4, 3), (1, 3)),
        ((4, 3), (4, 1)),
        ((2, 4, 3), (4, 1)),
    ],
)
def test_broadcast_gradient_matches_pytorch(op, a_shape, b_shape):
    assert_same_grads(OPS[op], values(a_shape), values(b_shape))


@pytest.mark.parametrize("op", OPS)
def test_scalar_gradient_matches_pytorch(op):
    assert_same_grads(OPS[op], values((4, 3)), values((1,)))


@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("axis", [None, 0, 1, 2])
@pytest.mark.parametrize("keepdim", [False, True])
def test_reduction_gradient_matches_pytorch(reduction, axis, keepdim):
    if axis is None:
        if keepdim:
            pytest.skip("keepdim needs an axis")
        assert_same_grads(lambda x: getattr(x, reduction)(), values((2, 4, 3)))
        return
    # Square first so the upstream gradient is not simply ones.
    assert_same_grads(
        lambda x: getattr(x * x, reduction)(axis, keepdim) ** 2.0, values((2, 4, 3))
    )


@pytest.mark.parametrize("op", OPS)
def test_scalar_on_the_left_gradient_matches_pytorch(op):
    assert_same_grads(OPS[op], values((1,)), values((4, 3)))
