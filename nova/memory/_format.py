from nova.src.backend.core.clib import memory as _memory

UNTAGGED = "(untagged)"


def format_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB"):
        if abs(n) < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GiB"


def tag_paths() -> list[str]:
    """Full path, such as "backward/MatMul", for every tag id."""
    paths: list[str] = []
    # A parent is always interned before its children.
    for parent, name in _memory.tags():
        paths.append(f"{paths[parent]}/{name}" if parent else name)
    paths[0] = UNTAGGED
    return paths
