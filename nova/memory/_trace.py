import json
import os
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Union

import numpy as np

from nova.src.backend.core.clib import memory as _memory

from ._format import format_bytes, tag_paths

BEFORE_TRACE = "(allocated before the retained trace)"

PathLike = Union[str, "os.PathLike[str]"]


def stats() -> Dict[str, int]:
    """Current and peak usage of the default allocator.

    Always available, with or without a trace. ``requested`` is what callers asked
    for, ``allocated`` includes rounding, ``reserved`` is what the pool holds.
    """
    return _memory.stats()


def reset_peak_stats() -> None:
    """Reset the peak counters in :func:`stats` to current usage."""
    _memory.reset_peak_stats()


def tag(name: str) -> Any:
    """Context manager attributing allocations inside it to ``name``.

    Tags nest, and do nothing unless a trace is already recording. Prefer a small
    fixed set of names: each distinct path is remembered for the process lifetime.
    """
    return _memory.TagScope(name)


@dataclass
class PeakUsage:
    """What was live when allocated bytes peaked."""

    time_ms: float
    requested_bytes: int
    allocated_bytes: int
    reserved_bytes: int
    #: Allocated bytes by tag path, largest first. Sums to ``allocated_bytes``.
    by_tag: Dict[str, int]


@dataclass
class Trace:
    """A recording of allocator activity. Filled in when :func:`trace` exits."""

    events: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=_memory.events().dtype)
    )
    #: Oldest events lost because the buffer filled up.
    dropped: int = 0
    #: Tag path for each tag id used in ``events``.
    tags: List[str] = field(default_factory=tag_paths)

    @property
    def memory_events(self) -> np.ndarray:
        """``events`` without tag begin/end markers."""
        return self.events[self.events["kind"] <= _memory.REGION_ACQUIRE]

    def _totals(self, column: str) -> np.ndarray:
        """``column`` summed over all allocators, after each memory event."""
        events = self.memory_events
        total = np.zeros(len(events), dtype=np.int64)
        for allocator in np.unique(events["allocator_id"]):
            at = np.flatnonzero(events["allocator_id"] == allocator)
            values = events[column][at].astype(np.int64)
            # Hold each value until that allocator's next event. Before its first
            # event, the first value is the best estimate available.
            last = np.searchsorted(at, np.arange(len(events)), side="right") - 1
            total += values[np.maximum(last, 0)]
        return total

    def peak(self) -> Optional[PeakUsage]:
        """Usage at the moment of peak allocated bytes, or None if empty."""
        events = self.memory_events
        if len(events) == 0:
            return None
        allocated = self._totals("allocated_bytes")
        at = int(np.argmax(allocated))

        live: Dict[int, Any] = {}
        for event in events[: at + 1]:
            if event["kind"] == _memory.ALLOC:
                live[int(event["address"])] = event
            elif event["kind"] == _memory.FREE:
                live.pop(int(event["address"]), None)

        by_tag: Counter = Counter()
        for event in live.values():
            by_tag[self.tags[event["tag"]]] += int(event["size"])
        unseen = int(allocated[at]) - sum(by_tag.values())
        if unseen > 0:
            by_tag[BEFORE_TRACE] = unseen

        return PeakUsage(
            time_ms=float(events["time_ns"][at]) / 1e6,
            requested_bytes=int(self._totals("requested_bytes")[at]),
            allocated_bytes=int(allocated[at]),
            reserved_bytes=int(self._totals("reserved_bytes")[at]),
            by_tag=dict(by_tag.most_common()),
        )

    def summary(self, top: int = 10) -> str:
        """Human-readable report of peak usage and the busiest tags."""
        peak = self.peak()
        if peak is None:
            return "No memory events recorded."

        allocs = self.events[self.events["kind"] == _memory.ALLOC]
        waste = peak.allocated_bytes - peak.requested_bytes
        lines = [
            f"Peak allocated {format_bytes(peak.allocated_bytes)} "
            f"at {peak.time_ms:.2f} ms",
            f"  requested {format_bytes(peak.requested_bytes)}, "
            f"rounding waste {format_bytes(waste)} "
            f"({_percent(waste, peak.allocated_bytes)} of allocated)",
            f"  reserved  {format_bytes(peak.reserved_bytes)}",
            "",
            "Live at peak",
        ]
        for name, size in list(peak.by_tag.items())[:top]:
            share = _percent(size, peak.allocated_bytes)
            lines.append(f"  {format_bytes(size):>10} {share:>6}  {name}")

        total: Counter = Counter()
        count: Counter = Counter()
        for tag_id, size in zip(allocs["tag"].tolist(), allocs["size"].tolist()):
            total[self.tags[tag_id]] += size
            count[self.tags[tag_id]] += 1
        lines += ["", f"Allocated over the trace ({len(allocs)} allocations)"]
        for name, size in total.most_common(top):
            lines.append(f"  {format_bytes(size):>10} {count[name]:>6}x {name}")

        if self.dropped:
            lines += [
                "",
                f"Warning: buffer full, oldest {self.dropped} events dropped. "
                "Pass a larger capacity to trace().",
            ]
        return "\n".join(lines)

    def to_perfetto(self) -> Dict[str, Any]:
        """The trace in Chrome JSON format, readable by Perfetto."""
        return {
            "displayTimeUnit": "ns",
            "otherData": {"dropped_events": self.dropped},
            "traceEvents": list(self._perfetto_events()),
        }

    def save(self, path: PathLike) -> None:
        """Write the trace for https://ui.perfetto.dev."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_perfetto(), f, separators=(",", ":"))

    def _perfetto_events(self) -> Iterator[Dict[str, Any]]:
        common = {"pid": 1, "tid": 1}
        yield {
            **common,
            "ph": "M",
            "name": "process_name",
            "args": {"name": "Fusion memory"},
        }
        yield {**common, "ph": "M", "name": "thread_name", "args": {"name": "Tags"}}

        open_tags = 0
        live: Dict[int, Dict[str, Any]] = {}
        fields = self.events.dtype.names
        for index, row in enumerate(self.events.tolist()):
            event = dict(zip(fields, row))
            kind = event["kind"]
            at = {**common, "ts": event["time_ns"] / 1e3}
            path = self.tags[event["tag"]]
            leaf = path.rsplit("/", 1)[-1]

            if kind == _memory.TAG_BEGIN:
                open_tags += 1
                yield {**at, "ph": "B", "name": leaf, "args": {"path": path}}
                continue
            if kind == _memory.TAG_END:
                # The matching begin may have been dropped from the buffer.
                if open_tags:
                    open_tags -= 1
                    yield {**at, "ph": "E"}
                continue

            # Each allocation is an async slice spanning its lifetime.
            if kind == _memory.ALLOC:
                # ids are per trace; the address alone is reused over time.
                slice_ = {"cat": "allocation", "id": index, "name": leaf}
                live[event["address"]] = slice_
                args = {
                    "tag": path,
                    "size": event["size"],
                    "requested_size": event["requested_size"],
                    "address": hex(event["address"]),
                }
                yield {**at, **slice_, "ph": "b", "args": args}
            elif kind == _memory.FREE:
                freed = live.pop(event["address"], None)
                if freed is not None:
                    yield {**at, **freed, "ph": "e"}

            for counter in ("requested", "allocated", "reserved"):
                yield {
                    **at,
                    "ph": "C",
                    "name": f"pool {event['allocator_id']} {counter}",
                    "args": {"bytes": event[f"{counter}_bytes"]},
                }


def _percent(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "0.0%"


@contextmanager
def trace(
    path: Optional[PathLike] = None, capacity: int = _memory.DEFAULT_CAPACITY
) -> Iterator[Trace]:
    """Record allocator activity inside the block.

    Args:
        path: If given, the trace is also written here for Perfetto, even if the
            block raises.
        capacity: Number of events to keep (about 80 bytes each). Once full, the
            oldest are dropped.

    Yields:
        A :class:`Trace`, populated when the block exits.
    """
    result = Trace()
    _memory.start(capacity)
    try:
        yield result
    finally:
        _memory.stop()
        result.events = _memory.events()
        result.dropped = _memory.dropped()
        result.tags = tag_paths()
        if path is not None:
            result.save(path)
