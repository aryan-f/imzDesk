"""Memory-mapped reader for imzML binary (``.ibd``) files."""

from __future__ import annotations

import itertools
import os
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from imzdesk.imzml.parser import ImzMLError, ImzMLIndex

__all__ = ["IbdReader", "SpectrumChunk"]


@dataclass(frozen=True)
class SpectrumChunk:
    """A batch of consecutive spectra, flattened for vectorised processing.

    Attributes
    ----------
    indices : ndarray of int64, shape (k,)
        Spectrum indices contained in this chunk.
    mz : ndarray, shape (m,)
        Concatenated m/z values of all spectra in the chunk.
    intensity : ndarray, shape (m,)
        Concatenated intensities, aligned with ``mz``.
    starts : ndarray of int64, shape (k,)
        Start of each spectrum within ``mz`` / ``intensity``.
    """

    indices: np.ndarray
    mz: np.ndarray
    intensity: np.ndarray
    starts: np.ndarray

    @cached_property
    def rows(self) -> np.ndarray:
        """Chunk-local row number of every element, shape ``(m,)``."""
        lengths = np.diff(np.append(self.starts, self.mz.size))
        return np.repeat(np.arange(self.indices.size), lengths)


class IbdReader:
    """Read spectra from an ``.ibd`` file through a read-only memory map.

    Nothing is loaded eagerly; the operating system pages data in on demand,
    so files far larger than memory can be read.

    Parameters
    ----------
    path : path-like
        Path to the ``.ibd`` file.
    index : ImzMLIndex
        Index parsed from the matching imzML file.

    Raises
    ------
    ImzMLError
        If an array referenced by the index lies beyond the end of the file.
    """

    def __init__(self, path: str | os.PathLike, index: ImzMLIndex) -> None:
        self.path = os.fspath(path)
        self.index = index
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        self._mz_dtype = np.dtype(index.mz_dtype)
        self._int_dtype = np.dtype(index.int_dtype)
        size = self._mm.size
        mz_end = index.mz_offset + index.mz_length * self._mz_dtype.itemsize
        int_end = index.int_offset + index.int_length * self._int_dtype.itemsize
        if index.n_spectra and max(int(mz_end.max()), int(int_end.max())) > size:
            raise ImzMLError(f"{os.path.basename(self.path)} is shorter than the index requires")
        self._shared_mz: np.ndarray | None = None

    def __len__(self) -> int:
        return self.index.n_spectra

    def _view(self, offset: int, length: int, dtype: np.dtype) -> np.ndarray:
        nbytes = int(length) * dtype.itemsize
        return self._mm[int(offset) : int(offset) + nbytes].view(dtype)

    def mz(self, i: int) -> np.ndarray:
        """Return the m/z array of spectrum ``i`` as a read-only view.

        Parameters
        ----------
        i : int
            Spectrum index.

        Returns
        -------
        ndarray
        """
        ix = self.index
        return self._view(ix.mz_offset[i], ix.mz_length[i], self._mz_dtype)

    def intensities(self, i: int) -> np.ndarray:
        """Return the intensity array of spectrum ``i`` as a read-only view.

        Parameters
        ----------
        i : int
            Spectrum index.

        Returns
        -------
        ndarray
        """
        ix = self.index
        return self._view(ix.int_offset[i], ix.int_length[i], self._int_dtype)

    @property
    def shared_mz(self) -> np.ndarray | None:
        """The common m/z axis in continuous mode, otherwise ``None``."""
        if self.index.mode != "continuous":
            return None
        if self._shared_mz is None:
            self._shared_mz = np.array(self.mz(0))
        return self._shared_mz

    def intensity_matrix(self) -> np.ndarray | None:
        """Return all intensities as a zero-copy ``(n, k)`` view, if possible.

        This works for continuous-mode files whose intensity arrays have equal
        length and are laid out at a constant stride, which is how virtually
        every writer stores them.

        Returns
        -------
        ndarray of shape (n_spectra, n_channels) or None
            ``None`` when the layout does not allow a strided view.
        """
        ix = self.index
        if ix.mode != "continuous" or ix.n_spectra == 0:
            return None
        k = int(ix.int_length[0])
        if (ix.int_length != k).any():
            return None
        item = self._int_dtype.itemsize
        offsets = ix.int_offset
        if ix.n_spectra == 1:
            stride = k * item
        else:
            steps = np.diff(offsets)
            stride = int(steps[0])
            if (steps != stride).any() or stride < k * item:
                return None
        return np.ndarray(
            shape=(ix.n_spectra, k),
            dtype=self._int_dtype,
            buffer=self._mm,
            offset=int(offsets[0]),
            strides=(stride, item),
        )

    def iter_chunks(
        self,
        indices: np.ndarray | None = None,
        *,
        max_bytes: int = 256 << 20,
    ) -> Iterator[SpectrumChunk]:
        """Iterate over spectra in batches, in on-disk order.

        Reading in file order keeps access sequential, which matters on
        spinning disks and network file systems.

        Parameters
        ----------
        indices : array-like of int, optional
            Spectra to read. Defaults to all spectra.
        max_bytes : int, default=256 MiB
            Upper bound on the raw bytes read per chunk (at least one spectrum
            is always returned).

        Yields
        ------
        SpectrumChunk
        """
        ix = self.index
        if indices is None:
            indices = np.arange(ix.n_spectra)
        indices = np.asarray(indices, dtype=np.int64)
        order = indices[np.argsort(ix.int_offset[indices], kind="stable")]
        cost = ix.mz_length[order] * self._mz_dtype.itemsize
        cost = cost + ix.int_length[order] * self._int_dtype.itemsize
        if ix.mode == "continuous":
            cost = ix.int_length[order] * self._int_dtype.itemsize
        bounds = [0]
        acc = 0
        for j, c in enumerate(cost.tolist()):
            if acc and acc + c > max_bytes:
                bounds.append(j)
                acc = 0
            acc += c
        bounds.append(order.size)
        shared = self.shared_mz
        for a, b in itertools.pairwise(bounds):
            sel = order[a:b]
            if sel.size == 0:
                continue
            lengths = ix.int_length[sel]
            starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
            intensity = np.concatenate([self.intensities(int(i)) for i in sel])
            if shared is not None:
                mz = np.tile(shared, sel.size)
            else:
                mz = np.concatenate([self.mz(int(i)) for i in sel])
            yield SpectrumChunk(indices=sel, mz=mz, intensity=intensity, starts=starts)

    def close(self) -> None:
        """Release the memory map."""
        mm = self._mm
        self._mm = np.empty(0, dtype=np.uint8)
        del mm
