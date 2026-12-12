import json

import numpy as np
import pytest

from nova import memory
from nova.src.backend.core import Tensor, grad_tape
from nova.src.backend.core.clib import memory as raw

# 100 float32s: 400 bytes requested, rounded up to 512.
REQUESTED = 400
ALLOCATED = 512


def make_tensor(requires_grad=False):
    return Tensor(np.ones((10, 10), dtype=np.float32), requires_grad=requires_grad)


def test_stats_follow_tensor_lifetime():
    before = memory.stats()
    t = make_tensor()
    during = memory.stats()
    del t
    after = memory.stats()

    assert during["requested_bytes"] - before["requested_bytes"] == REQUESTED
    assert during["allocated_bytes"] - before["allocated_bytes"] == ALLOCATED
    assert after["allocated_bytes"] == before["allocated_bytes"]


def test_reset_peak_stats():
    t = make_tensor()
    del t
    memory.reset_peak_stats()
    stats = memory.stats()
    assert stats["peak_allocated_bytes"] == stats["allocated_bytes"]


def test_peak_attributes_live_memory_to_tags():
    existing = make_tensor()
    baseline = memory.stats()["allocated_bytes"]
    with memory.trace() as t:
        with memory.tag("outer"):
            with memory.tag("inner"):
                a = make_tensor()
            b = make_tensor()
        del a, b
    del existing

    peak = t.peak()
    assert peak.allocated_bytes == baseline + 2 * ALLOCATED
    assert peak.by_tag["outer/inner"] == ALLOCATED
    assert peak.by_tag["outer"] == ALLOCATED
    assert sum(peak.by_tag.values()) == peak.allocated_bytes


def test_ops_are_tagged_in_both_directions():
    with memory.trace() as t:
        with grad_tape():
            x = make_tensor(requires_grad=True)
            y = x @ x
            y.backward()
    used = {t.tags[e["tag"]] for e in t.events if e["kind"] == raw.ALLOC}
    names = {name.lower() for name in used}
    assert any(n.startswith("matmul") for n in names), names
    assert any(n.startswith("backward/matmul") for n in names), names


def test_dropped_events_keep_peak_consistent():
    with memory.trace(capacity=4) as t:
        tensors = [make_tensor() for _ in range(10)]
    allocated = memory.stats()["allocated_bytes"]
    del tensors

    assert t.dropped > 0
    peak = t.peak()
    assert peak.allocated_bytes == allocated
    assert sum(peak.by_tag.values()) == allocated
    assert "dropped" in t.summary()


def test_trace_file_is_balanced(tmp_path):
    path = tmp_path / "trace.json"
    with memory.trace(path):
        with memory.tag("step"):
            kept = make_tensor()
            make_tensor()
    events = json.loads(path.read_text())["traceEvents"]
    phases = [e["ph"] for e in events]

    assert phases.count("B") == phases.count("E") > 0
    assert phases.count("b") == 2
    assert phases.count("e") == 1  # `kept` is still alive
    assert {e["name"] for e in events if e["ph"] == "b"} == {"step"}
    del kept


def test_trace_stops_and_saves_when_block_raises(tmp_path):
    path = tmp_path / "trace.json"
    with pytest.raises(ValueError):
        with memory.trace(path) as t:
            make_tensor()
            raise ValueError
    assert not raw.is_recording()
    assert path.exists()
    assert len(t.events) > 0


def test_empty_trace():
    with memory.trace() as t:
        pass
    assert t.peak() is None
    assert t.summary() == "No memory events recorded."


def test_snapshot_accounts_for_all_reserved_memory():
    with memory.trace():
        with memory.tag("kept"):
            t = make_tensor()
    snap = memory.snapshot()
    del t

    for region in snap.regions:
        offset = 0
        for chunk in region["chunks"]:
            assert chunk["offset"] == offset
            offset += chunk["size"]
        assert offset == region["size"]
    assert snap.bytes_in_state("used") == snap.stats["allocated_bytes"]
    assert any(c["tag"] == "kept" for r in snap.regions for c in r["chunks"])


def test_pool_map_escapes_tag_names(tmp_path):
    name = "</script><b>"
    with memory.trace():
        with memory.tag(name):
            t = make_tensor()
    path = tmp_path / "pool.html"
    memory.save_pool_map(path)
    del t
    html = path.read_text()
    assert name not in html
    assert "__POOL_DATA__" not in html
