"""
Allocator stats and memory recording
"""

from __future__ import annotations
import numpy
import typing

__all__ = [
    "ALLOC",
    "DEFAULT_CAPACITY",
    "FREE",
    "REGION_ACQUIRE",
    "TAG_BEGIN",
    "TAG_END",
    "TagScope",
    "chunks",
    "dropped",
    "events",
    "is_recording",
    "regions",
    "reset_peak_stats",
    "start",
    "stats",
    "stop",
    "tags",
]

ALLOC: int
DEFAULT_CAPACITY: int
FREE: int
REGION_ACQUIRE: int
TAG_BEGIN: int
TAG_END: int

class TagScope:
    def __init__(self, name: str) -> None: ...
    def __enter__(self) -> None: ...
    def __exit__(self, *args: typing.Any) -> bool: ...

def chunks() -> list[dict[str, typing.Any]]:
    """
    Live and free chunks in the default allocator.
    """

def dropped() -> int:
    """
    Number of events overwritten because the buffer was full.
    """

def events() -> numpy.ndarray:
    """
    Recorded events, oldest first, as a structured NumPy array.
    """

def is_recording() -> bool: ...
def regions() -> list[dict[str, int]]:
    """
    Regions held by the default allocator.
    """

def reset_peak_stats() -> None:
    """
    Reset peak counters to current usage.
    """

def start(capacity: int = ...) -> None:
    """
    Start recording, discarding any previous recording.
    """

def stats() -> dict[str, int]:
    """
    Counters for the default allocator.
    """

def stop() -> None:
    """
    Stop recording.
    """

def tags() -> list[tuple[int, str]]:
    """
    (parent id, name) for every tag, indexed by tag id. 0 is the root.
    """
