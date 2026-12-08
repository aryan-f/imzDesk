"""Locked classes: their pixels keep their class whatever a tool does.

The workbench compares the label raster before and after each edit and puts
back the pixels a locked class lost. Pixels may still be added to a locked
class from unlabeled pixels or from classes that are not locked.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def keep_locked(before: np.ndarray, after: np.ndarray, locked: Iterable[int]) -> np.ndarray | None:
    """The labels ``after`` an edit, with the pixels of locked classes as ``before`` it.

    Parameters
    ----------
    before, after : numpy.ndarray
        ``(height, width)`` label rasters (class ids; unlabeled pixels are 255).
    locked : iterable of int
        Ids of the locked classes.

    Returns
    -------
    numpy.ndarray or None
        The corrected raster, or ``None`` when the edit left every locked pixel alone.
    """
    if before.shape != after.shape:
        raise ValueError(f"label rasters differ in shape: {before.shape} and {after.shape}")
    ids = np.fromiter(locked, dtype=np.int64)
    if ids.size == 0:
        return None
    lost = np.isin(before, ids) & (after != before)
    if not lost.any():
        return None
    out = after.copy()
    out[lost] = before[lost]
    return out
