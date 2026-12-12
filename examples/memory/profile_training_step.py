"""Profile the memory used by a few training steps of a small MLP.

Run from the repository root:

    python -m examples.memory.profile_training_step

Prints a summary, and writes to examples/memory/output/:

    step.json   timeline; open it at https://ui.perfetto.dev
    pool.html   map of the memory pool; open it in a browser
"""

from pathlib import Path

import numpy as np

from nova import memory
from nova.src.backend.core import Tensor, grad_tape
from nova.src.blocks.activations import ReLU
from nova.src.blocks.core import InputBlock
from nova.src.blocks.core.linear import Linear
from nova.src.losses import MeanSquaredError
from nova.src.models import Model
from nova.src.optim.sgd import SGD

OUTPUT = Path(__file__).parent / "output"
OUTPUT.mkdir(exist_ok=True)

inp = InputBlock((None, 10))
h = ReLU()(Linear(100, "random_normal")(inp))
out = ReLU()(Linear(10, "random_normal")(h))
model = Model(inputs=[inp], outputs=[out])
opt = SGD(model.parameters(), lr=1e-3, momentum=0.9)
opt.build()
loss_fn = MeanSquaredError()

with memory.trace(OUTPUT / "step.json") as t:
    for _ in range(5):
        with memory.tag("step"):
            x = Tensor(np.random.randn(64, 10).astype(np.float32))
            y = Tensor(np.random.randn(64, 10).astype(np.float32))
            with grad_tape():
                loss = loss_fn(model(x), y)
                loss.backward()
            with memory.tag("optimizer"):
                opt.step()

print(t.summary())
memory.save_pool_map(OUTPUT / "pool.html")
print(f"\nWrote step.json and pool.html to {OUTPUT}")
