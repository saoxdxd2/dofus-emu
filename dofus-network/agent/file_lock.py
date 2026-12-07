"""Small cross-process lock for files that are replaced or appended to."""

from __future__ import annotations

from contextlib import contextmanager
import errno
import os
import time
from pathlib import Path
from typing import Iterator


@contextmanager
def file_lock(path: Path, timeout: float = 5.0) -> Iterator[None]:
    """Lock a stable sidecar so callers can safely replace or append ``path``."""
    path = Path(path)
    with path.with_name(path.name + ".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()

            def acquire() -> None:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

            def release() -> None:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire() -> None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release() -> None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            try:
                acquire()
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError("file lock is busy: %s" % path) from exc
                time.sleep(0.01)
        try:
            yield
        finally:
            release()
