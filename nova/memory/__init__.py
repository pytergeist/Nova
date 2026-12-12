"""Inspect and visualise the memory used by Fusion's allocator.

>>> from nova import memory
>>> with memory.trace("step.json") as t:
...     with memory.tag("step"):
...         train_step()
>>> print(t.summary())
>>> memory.save_pool_map("pool.html")

Open the trace file at https://ui.perfetto.dev, and the pool map in a browser.

Only buffers owned by the default Fusion allocator are visible here: NumPy arrays
and other Python objects are not.
"""

from ._pool import PoolSnapshot, save_pool_map, snapshot
from ._trace import PeakUsage, Trace, reset_peak_stats, stats, tag, trace

__all__ = [
    "PeakUsage",
    "PoolSnapshot",
    "Trace",
    "reset_peak_stats",
    "save_pool_map",
    "snapshot",
    "stats",
    "tag",
    "trace",
]
