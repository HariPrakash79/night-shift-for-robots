"""Take turns on memory-hungry work across processes.

Watching a shift and replaying one each need about 1 GB, and this machine has 3 GB. A file lock
serialises them whichever process asks, and the OS drops it if the holder is killed.
"""

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def heavy(work_root: Path) -> Iterator[None]:
    """Hold the machine-wide heavy-work lock for the duration of the block."""
    work_root.mkdir(parents=True, exist_ok=True)
    with (work_root / ".heavy.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
