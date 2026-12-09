"""Atomic reading and writing of sidecar files."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel

__all__ = [
    "SIDECAR_FORMAT",
    "SidecarFormatError",
    "atomic_write",
    "check_format",
    "load_yaml",
    "save_array",
    "save_yaml",
]

SIDECAR_FORMAT = 1
"""Format version written as ``format:`` at the top of every YAML sidecar.

It changes only when a change would mislead readers of the current format,
together with the major version of imzDesk. Files without the field were
written before it existed and read as format 1.
"""


class SidecarFormatError(ValueError):
    """A sidecar was written in a newer format than this version of imzDesk reads."""


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


_UMASK = _umask()


def atomic_write(path: str | os.PathLike, write: Callable[[Path], None]) -> None:
    """Write a file atomically.

    ``write`` receives a temporary path in the same directory; once it returns,
    the temporary file replaces ``path`` in a single rename. Readers therefore
    never observe a half-written file. Missing parent directories are created.

    Parameters
    ----------
    path : path-like
        Final destination.
    write : callable
        Called with the temporary path to write to.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=f".tmp{path.suffix}", dir=path.parent
    )
    os.close(fd)
    try:
        write(Path(tmp))
        os.chmod(tmp, 0o666 & ~_UMASK)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_array(arr: np.typing.ArrayLike, path: str | os.PathLike) -> None:
    """Atomically write an array as ``.npy``.

    Parameters
    ----------
    arr : array-like
        Array to write.
    path : path-like
        Destination.
    """
    data = np.ascontiguousarray(arr)
    atomic_write(path, lambda tmp: np.save(tmp, data, allow_pickle=False))


def save_yaml(model: BaseModel, path: str | os.PathLike) -> None:
    """Atomically write a pydantic model as UTF-8 YAML.

    The file starts with ``format:`` :data:`SIDECAR_FORMAT`.

    Parameters
    ----------
    model : pydantic.BaseModel
        Model to write.
    path : path-like
        Destination.
    """
    data = {"format": SIDECAR_FORMAT, **model.model_dump(mode="json")}
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None)
    atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def load_yaml[M: BaseModel](model: type[M], path: str | os.PathLike) -> M:
    """Read and validate a YAML file, returning defaults if it does not exist.

    Parameters
    ----------
    model : type of pydantic.BaseModel
        Model class to validate against. Must be constructible without
        arguments when the file may be missing.
    path : path-like
        Source file.

    Returns
    -------
    pydantic.BaseModel
        An instance of ``model``.

    Raises
    ------
    SidecarFormatError
        If the file was written in a newer format than :data:`SIDECAR_FORMAT`.
    """
    p = Path(path)
    if not p.exists():
        return model()
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if isinstance(data, dict):
        data = dict(data)
        check_format(data.pop("format", SIDECAR_FORMAT), p)
    return model.model_validate(data)


def check_format(version: object, path: str | os.PathLike) -> None:
    """Raise :class:`SidecarFormatError` unless ``version`` is a format this version reads.

    Parameters
    ----------
    version : object
        The ``format:`` value of a sidecar.
    path : path-like
        The sidecar, for the error message.
    """
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise SidecarFormatError(f"{path}: invalid sidecar format {version!r}")
    if version > SIDECAR_FORMAT:
        raise SidecarFormatError(
            f"{path} was written by a newer imzDesk (sidecar format {version}); "
            f"this version reads format {SIDECAR_FORMAT}, upgrade imzdesk to read it"
        )
