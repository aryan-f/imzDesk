"""Streaming imzML metadata parser.

The parser walks the XML once with :mod:`xml.parsers.expat` and collects every
per-spectrum quantity into flat numpy arrays (:class:`ImzMLIndex`). It never
builds a DOM, so memory stays proportional to the number of spectra rather than
to the size of the XML.
"""

from __future__ import annotations

import os
import warnings
import xml.parsers.expat
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal

import numpy as np

__all__ = ["ImzMLError", "ImzMLIndex", "parse_imzml"]

# Accessions of interest -------------------------------------------------------
_CONTINUOUS = "IMS:1000030"
_PROCESSED = "IMS:1000031"
_UUID = "IMS:1000080"
_PROFILE = "MS:1000128"
_CENTROID = "MS:1000127"
_MZ_ARRAY = "MS:1000514"
_INT_ARRAY = "MS:1000515"
_NO_COMPRESSION = "MS:1000576"
_COMPRESSIONS = {"MS:1000574", "MS:1000575", "MS:1002312", "MS:1002313", "MS:1002314"}
_DTYPES = {
    "MS:1000521": "<f4",
    "MS:1000523": "<f8",
    "IMS:1000141": "<i4",
    "IMS:1000142": "<i8",
    "MS:1000519": "<i4",
    "MS:1000522": "<i8",
}
_POS_X, _POS_Y = "IMS:1000050", "IMS:1000051"
_ARR_LEN, _ENC_LEN, _OFFSET = "IMS:1000103", "IMS:1000104", "IMS:1000102"
_TIC, _MZ_LO, _MZ_HI = "MS:1000285", "MS:1000528", "MS:1000527"
_MAX_PX_X, _MAX_PX_Y = "IMS:1000042", "IMS:1000043"
_PIXEL_X, _PIXEL_Y = "IMS:1000046", "IMS:1000047"


class ImzMLError(ValueError):
    """Raised when an imzML file is malformed or uses an unsupported feature."""


@dataclass(frozen=True, eq=False)
class ImzMLIndex:
    """Flat, array-based description of every spectrum in an imzML file.

    Attributes
    ----------
    mode : {"continuous", "processed"}
        Storage mode. In continuous mode every spectrum shares one m/z array.
    spectrum_type : {"profile", "centroid", "unknown"}
        Whether spectra are profile or centroided.
    shape : tuple of int
        Raster shape ``(height, width)``.
    mpp : tuple of float or None
        Pixel size in microns, ``(y_mpp, x_mpp)``, if the file declares it.
    uuid : str
        The UUID that pairs the imzML with its ``.ibd``.
    coords : ndarray of int32, shape (n, 2)
        Zero-based ``(y, x)`` raster position of each spectrum.
    mz_offset, mz_length, int_offset, int_length : ndarray of int64, shape (n,)
        Byte offset into the ``.ibd`` and element count of each m/z and
        intensity array.
    mz_dtype, int_dtype : str
        Little-endian numpy dtype strings of the binary arrays.
    tic : ndarray of float64, shape (n,), or None
        Per-spectrum total ion current, when every spectrum declares one.
    mz_min, mz_max : ndarray of float64, shape (n,), or None
        Per-spectrum lowest/highest observed m/z, when declared.
    """

    mode: Literal["continuous", "processed"]
    spectrum_type: Literal["profile", "centroid", "unknown"]
    shape: tuple[int, int]
    mpp: tuple[float, float] | None
    uuid: str
    coords: np.ndarray
    mz_offset: np.ndarray
    mz_length: np.ndarray
    int_offset: np.ndarray
    int_length: np.ndarray
    mz_dtype: str
    int_dtype: str
    tic: np.ndarray | None = None
    mz_min: np.ndarray | None = None
    mz_max: np.ndarray | None = None
    _version: int = field(default=1, repr=False)

    @property
    def n_spectra(self) -> int:
        """Number of spectra."""
        return int(self.coords.shape[0])

    def save(self, path: str | os.PathLike) -> None:
        """Write the index to ``path`` as an uncompressed ``.npz`` archive.

        Parameters
        ----------
        path : path-like
            Destination file. Use a name ending in ``.npz``.
        """
        arrays: dict[str, np.ndarray] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if value is None:
                continue
            if f.name == "shape" or f.name == "mpp":
                value = np.asarray(value)
            elif not isinstance(value, np.ndarray):
                value = np.asarray(str(value) if isinstance(value, str) else value)
            arrays[f.name] = value
        with open(path, "wb") as fh:
            np.savez(fh, **arrays)

    @classmethod
    def load(cls, path: str | os.PathLike) -> ImzMLIndex:
        """Read an index written by :meth:`save`.

        Parameters
        ----------
        path : path-like
            The ``.npz`` archive.

        Returns
        -------
        ImzMLIndex
        """
        with np.load(path, allow_pickle=False) as z:
            kw = {k: z[k] for k in z.files}
        for key in ("mode", "spectrum_type", "uuid", "mz_dtype", "int_dtype"):
            kw[key] = str(kw[key])
        kw["shape"] = tuple(int(v) for v in kw["shape"])
        kw["mpp"] = tuple(float(v) for v in kw["mpp"]) if "mpp" in kw else None
        kw["_version"] = int(kw["_version"])
        return cls(**kw)


class _Handler:
    """Expat callbacks; accumulate per-spectrum values into Python lists."""

    def __init__(self) -> None:
        self.groups: dict[str, set[str]] = {}
        self.group_values: dict[str, dict[str, str]] = {}
        self.file_params: dict[str, str] = {}
        self.scan_settings: dict[str, str] = {}
        self.stack: list[str] = []
        self.group: str | None = None
        self.in_spectrum = False
        self.array: dict[str, str] | None = None
        self.array_accs: set[str] = set()
        self.spec: dict[str, str] = {}
        self.arrays: list[tuple[set[str], dict[str, str]]] = []
        self.declared_count = -1
        # Output columns
        self.x: list[int] = []
        self.y: list[int] = []
        self.mz_off: list[int] = []
        self.mz_len: list[int] = []
        self.int_off: list[int] = []
        self.int_len: list[int] = []
        self.tic: list[float] = []
        self.mz_lo: list[float] = []
        self.mz_hi: list[float] = []
        self.mz_dtype: str | None = None
        self.int_dtype: str | None = None

    # The hot path: called for every element in the document.
    def start(self, name: str, attrs: dict[str, str]) -> None:
        local = name.rpartition(":")[2]
        if local == "cvParam":
            acc = attrs.get("accession", "")
            if self.array is not None:
                self.array_accs.add(acc)
                value = attrs.get("value")
                if value is not None:
                    self.array[acc] = value
            elif self.in_spectrum:
                value = attrs.get("value")
                if value is not None:
                    self.spec[acc] = value
            elif self.group is not None:
                self.groups[self.group].add(acc)
                if "value" in attrs:
                    self.group_values[self.group][acc] = attrs["value"]
            else:
                parent = self.stack[-1] if self.stack else ""
                target = self.scan_settings if parent == "scanSettings" else self.file_params
                target[acc] = attrs.get("value", "")
        elif local == "referenceableParamGroupRef":
            ref = attrs.get("ref", "")
            accs = self.groups.get(ref, set())
            values = self.group_values.get(ref, {})
            if self.array is not None:
                self.array_accs |= accs
                for k, v in values.items():
                    self.array.setdefault(k, v)
            elif self.in_spectrum:
                for k, v in values.items():
                    self.spec.setdefault(k, v)
        elif local == "binaryDataArray":
            self.array = {}
            self.array_accs = set()
        elif local == "spectrum":
            self.in_spectrum = True
            self.spec = {}
            self.arrays = []
        elif local == "referenceableParamGroup":
            self.group = attrs.get("id", "")
            self.groups[self.group] = set()
            self.group_values[self.group] = {}
        elif local == "spectrumList":
            self.declared_count = int(attrs.get("count", -1))
        self.stack.append(local)

    def end(self, name: str) -> None:
        local = self.stack.pop()
        if local == "binaryDataArray":
            assert self.array is not None
            self.arrays.append((self.array_accs, self.array))
            self.array = None
        elif local == "spectrum":
            self._finish_spectrum()
            self.in_spectrum = False
        elif local == "referenceableParamGroup":
            self.group = None

    def _finish_spectrum(self) -> None:
        spec = self.spec
        try:
            self.x.append(int(spec[_POS_X]))
            self.y.append(int(spec[_POS_Y]))
        except KeyError as exc:
            raise ImzMLError(f"spectrum #{len(self.x)} has no position {exc}") from None
        mz = intensity = None
        for accs, values in self.arrays:
            if _MZ_ARRAY in accs:
                mz = (accs, values)
            elif _INT_ARRAY in accs:
                intensity = (accs, values)
        if mz is None or intensity is None:
            raise ImzMLError(f"spectrum #{len(self.x)} lacks an m/z or intensity array")
        self.mz_dtype = self._check_array(mz[0], self.mz_dtype, "m/z")
        self.int_dtype = self._check_array(intensity[0], self.int_dtype, "intensity")
        try:
            self.mz_off.append(int(mz[1][_OFFSET]))
            self.mz_len.append(int(mz[1][_ARR_LEN]))
            self.int_off.append(int(intensity[1][_OFFSET]))
            self.int_len.append(int(intensity[1][_ARR_LEN]))
        except KeyError as exc:
            raise ImzMLError(f"spectrum #{len(self.x)} lacks external array param {exc}") from None
        self.tic.append(float(spec.get(_TIC, "nan")))
        self.mz_lo.append(float(spec.get(_MZ_LO, "nan")))
        self.mz_hi.append(float(spec.get(_MZ_HI, "nan")))

    @staticmethod
    def _check_array(accs: set[str], known: str | None, what: str) -> str:
        if accs & _COMPRESSIONS:
            raise ImzMLError(f"compressed {what} arrays are not supported")
        dtype = next((_DTYPES[a] for a in accs if a in _DTYPES), None)
        if dtype is None:
            raise ImzMLError(f"could not determine the {what} data type")
        if known is not None and known != dtype:
            raise ImzMLError(f"{what} data type changes between spectra")
        return dtype


def _optional(values: list[float]) -> np.ndarray | None:
    arr = np.asarray(values, dtype=np.float64)
    return None if arr.size == 0 or np.isnan(arr).any() else arr


def parse_imzml(path: str | os.PathLike, *, chunk_size: int = 1 << 22) -> ImzMLIndex:
    """Parse an imzML file into an :class:`ImzMLIndex`.

    Parameters
    ----------
    path : path-like
        Path to the ``.imzML`` file.
    chunk_size : int, default=4 MiB
        Number of bytes fed to the parser per read.

    Returns
    -------
    ImzMLIndex
        The parsed index. Coordinates are zero-based ``(y, x)``.

    Raises
    ------
    ImzMLError
        If the file is malformed, compressed, or lacks required parameters.

    Notes
    -----
    imzML positions are one-based; they are converted by subtracting one.
    The raster shape is the larger of the declared ``max count of pixels`` and
    the extent of the coordinates actually present. Pixel size is read from
    ``pixel size (x)`` / ``pixel size y``; when only one is present the pixels
    are assumed square.
    """
    handler = _Handler()
    parser = xml.parsers.expat.ParserCreate()
    parser.buffer_text = True
    parser.StartElementHandler = handler.start
    parser.EndElementHandler = handler.end
    try:
        with open(path, "rb") as fh:
            while chunk := fh.read(chunk_size):
                parser.Parse(chunk, False)
            parser.Parse(b"", True)
    except xml.parsers.expat.ExpatError as exc:
        raise ImzMLError(f"{Path(path).name}: invalid XML ({exc})") from None

    n = len(handler.x)
    if n == 0:
        raise ImzMLError(f"{Path(path).name}: no spectra found")
    if handler.declared_count >= 0 and handler.declared_count != n:
        warnings.warn(
            f"{Path(path).name}: spectrumList declares {handler.declared_count} spectra, found {n}",
            stacklevel=2,
        )

    params = handler.file_params | handler.scan_settings
    group_accs = set().union(*handler.groups.values()) if handler.groups else set()
    if _CONTINUOUS in params:
        mode: Literal["continuous", "processed"] = "continuous"
    elif _PROCESSED in params:
        mode = "processed"
    else:
        raise ImzMLError("file declares neither continuous nor processed mode")
    if _CENTROID in params or _CENTROID in group_accs:
        spectrum_type: Literal["profile", "centroid", "unknown"] = "centroid"
    elif _PROFILE in params or _PROFILE in group_accs:
        spectrum_type = "profile"
    else:
        spectrum_type = "unknown"

    coords = np.empty((n, 2), dtype=np.int32)
    coords[:, 0] = np.asarray(handler.y, dtype=np.int32) - 1
    coords[:, 1] = np.asarray(handler.x, dtype=np.int32) - 1
    if (coords < 0).any():
        raise ImzMLError("spectrum positions must be one-based and positive")
    h = max(int(params.get(_MAX_PX_Y, 0) or 0), int(coords[:, 0].max()) + 1)
    w = max(int(params.get(_MAX_PX_X, 0) or 0), int(coords[:, 1].max()) + 1)

    px, py = params.get(_PIXEL_X), params.get(_PIXEL_Y)
    if px or py:
        mpp: tuple[float, float] | None = (float(py or px), float(px or py))  # type: ignore[arg-type]
    else:
        mpp = None

    assert handler.mz_dtype is not None and handler.int_dtype is not None
    return ImzMLIndex(
        mode=mode,
        spectrum_type=spectrum_type,
        shape=(h, w),
        mpp=mpp,
        uuid=params.get(_UUID, "").strip("{}").lower(),
        coords=coords,
        mz_offset=np.asarray(handler.mz_off, dtype=np.int64),
        mz_length=np.asarray(handler.mz_len, dtype=np.int64),
        int_offset=np.asarray(handler.int_off, dtype=np.int64),
        int_length=np.asarray(handler.int_len, dtype=np.int64),
        mz_dtype=handler.mz_dtype,
        int_dtype=handler.int_dtype,
        tic=_optional(handler.tic),
        mz_min=_optional(handler.mz_lo),
        mz_max=_optional(handler.mz_hi),
    )
