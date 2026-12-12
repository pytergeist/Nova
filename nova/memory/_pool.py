import json
import os
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

from nova.src.backend.core.clib import memory as _memory

from ._format import tag_paths

_TEMPLATE = Path(__file__).with_name("pool_map.html")


@dataclass
class PoolSnapshot:
    """The default allocator's layout at one moment.

    Each region is ``{"address", "size", "chunks"}``. Each chunk, in address order,
    is ``{"offset", "size", "requested_size", "state", "tag"}``, where state is:

    - ``"used"``: handed out to a tensor.
    - ``"free"``: available to the next allocation.
    - ``"stranded"``: free, but missing from the allocator's free lists, so it
      cannot be reused until a neighbouring chunk is freed and absorbs it.

    Tags are only known for memory allocated during a trace.
    """

    stats: Dict[str, int]
    regions: List[Dict[str, Any]]

    def bytes_in_state(self, state: str) -> int:
        return sum(
            c["size"] for r in self.regions for c in r["chunks"] if c["state"] == state
        )

    def to_html(self) -> str:
        """A self-contained page showing every region and its chunks."""
        data = json.dumps({"stats": self.stats, "regions": self.regions})
        # Tag names are arbitrary text; keep them from closing the script element.
        data = data.replace("<", "\\u003c")
        return _TEMPLATE.read_text(encoding="utf-8").replace("__POOL_DATA__", data)


def snapshot() -> PoolSnapshot:
    """Capture the default allocator's regions and chunks."""
    paths = tag_paths()
    regions = sorted(_memory.regions(), key=lambda r: r["address"])
    starts = [r["address"] for r in regions]
    for region in regions:
        region["chunks"] = []
    for chunk in sorted(_memory.chunks(), key=lambda c: c["address"]):
        region = regions[bisect_right(starts, chunk["address"]) - 1]
        if chunk["in_use"]:
            state = "used"
        else:
            state = "free" if chunk["reusable"] else "stranded"
        region["chunks"].append(
            {
                "offset": chunk["address"] - region["address"],
                "size": chunk["size"],
                "requested_size": chunk["requested_size"],
                "state": state,
                "tag": paths[chunk["tag"]],
            }
        )
    return PoolSnapshot(stats=_memory.stats(), regions=regions)


def save_pool_map(path: Union[str, "os.PathLike[str]"]) -> None:
    """Write the current pool layout as a standalone HTML page."""
    Path(path).write_text(snapshot().to_html(), encoding="utf-8")
