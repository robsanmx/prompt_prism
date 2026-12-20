"""Cross-platform atomic file writes, directory fsync, and advisory file locking."""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path
from typing import Iterator, Union

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None  # type: ignore[assignment]

try:
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None  # type: ignore[assignment]


def fsync_directory(directory: Union[str, Path]) -> None:
    """Best-effort ``os.fsync`` on a directory descriptor after atomic ``os.replace``."""
    dir_path = Path(directory)
    try:
        dir_fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def write_temp_synced(
    directory: Union[str, Path],
    prefix: str,
    content: str,
    *,
    suffix: str = ".tmp",
    encoding: str = "utf-8",
) -> Path:
    """Write ``content`` to a new temporary file in ``directory`` and ``fsync`` it."""
    dir_path = Path(directory)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=str(dir_path))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return tmp_path


def write_temp_bytes_synced(
    directory: Union[str, Path],
    prefix: str,
    data: bytes,
    *,
    suffix: str = ".bak",
) -> Path:
    """Write raw bytes to a synced temporary file in ``directory``."""
    dir_path = Path(directory)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=str(dir_path))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return tmp_path


def atomic_write_text(
    path: Union[str, Path],
    content: str,
    *,
    encoding: str = "utf-8",
    create_parents: bool = True,
) -> Path:
    """Atomically write UTF-8 text via sibling temp file, ``fsync``, and ``os.replace``."""
    target = Path(path)
    if create_parents:
        target.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = write_temp_synced(
        target.parent,
        prefix=f".{target.name}.",
        content=content,
        suffix=".tmp",
        encoding=encoding,
    )
    try:
        os.replace(tmp_path, target)
        fsync_directory(target.parent)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


@contextlib.contextmanager
def exclusive_file_lock(lock_path: Union[str, Path]) -> Iterator[None]:
    """Acquire an OS-level exclusive advisory lock on ``lock_path`` (mode ``0o600``).

    Uses ``fcntl.flock`` on POSIX and ``msvcrt.locking`` on Windows so concurrent
    processes and threads serialize read-modify-write updates safely.
    """
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if _fcntl is not None:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
            try:
                yield
            finally:
                try:
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
                except OSError:
                    pass
        elif _msvcrt is not None:  # pragma: no cover - Windows fallback
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            _msvcrt.locking(fd, _msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:  # pragma: no cover - unsupported platform fallback
            yield
    finally:
        os.close(fd)


__all__ = [
    "atomic_write_text",
    "exclusive_file_lock",
    "fsync_directory",
    "write_temp_bytes_synced",
    "write_temp_synced",
]
