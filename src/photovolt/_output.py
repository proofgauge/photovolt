"""Publish complete exports in the destination filesystem."""

import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def _snapshot(path: Path) -> tuple[int, ...] | None:
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise ValueError(f"Choose a regular file without links for output: {path}")
    return entry.st_dev, entry.st_ino, entry.st_size, entry.st_mtime_ns, entry.st_mode


@contextmanager
def staged_output(path: Path, suffix: str) -> Iterator[Path]:
    """Allow plain filenames, but never put one format under a different extension."""
    if path.suffix and path.suffix.lower() != suffix:
        raise ValueError(f"Expected a {suffix} output path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.parent.resolve(strict=True) / path.name
    before = _snapshot(target)
    with TemporaryDirectory(dir=target.parent, prefix=".photovolt-") as folder:
        staged = Path(folder) / ("export" + suffix)
        yield staged
        if not staged.stat().st_size:
            raise OSError("Export produced an empty file")
        if before is not None:
            staged.chmod(before[-1] & 0o777)
        if _snapshot(target) != before:
            raise OSError(f"Destination changed during export: {target}")
        staged.replace(target)
