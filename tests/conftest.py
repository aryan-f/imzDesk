"""Shared fixtures: small synthetic imzML files written with pyimzML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from pyimzml.ImzMLWriter import ImzMLWriter

from imzdesk import UNLABELED


@dataclass
class Synthetic:
    """A written imzML file and the ground truth used to write it."""

    path: Path
    shape: tuple[int, int]
    coords: np.ndarray  # (n, 2) zero-based (y, x), in write order
    mzs: list[np.ndarray]
    ints: list[np.ndarray]
    mode: str


def write_imzml(
    path: Path,
    *,
    shape=(6, 7),
    mode="processed",
    mz_dtype=np.float64,
    int_dtype=np.float32,
    missing=((0, 0), (3, 4)),
    pixel_size=(25.0, 50.0),
    seed=0,
    spec_type="profile",
) -> Synthetic:
    """Write a small imzML file and return what was written."""
    rng = np.random.default_rng(seed)
    h, w = shape
    coords, mzs, ints = [], [], []
    shared = np.sort(rng.uniform(100, 400, 60)).astype(mz_dtype)
    with ImzMLWriter(
        str(path), mz_dtype=mz_dtype, intensity_dtype=int_dtype, mode=mode, spec_type=spec_type
    ) as wr:
        for y in range(h):
            for x in range(w):
                if (y, x) in missing:
                    continue
                if mode == "continuous":
                    mz = shared
                else:
                    k = int(rng.integers(5, 40))
                    mz = np.sort(rng.uniform(100, 400, k)).astype(mz_dtype)
                inten = rng.uniform(0, 100, mz.size).astype(int_dtype)
                # a recognisable peak whose height encodes the position
                if mode != "continuous":
                    mz = np.sort(np.append(mz, mz_dtype(250.0))).astype(mz_dtype)
                    inten = np.insert(inten, np.searchsorted(mz, 250.0), int_dtype(y * 10 + x))
                wr.addSpectrum(mz, inten, (x + 1, y + 1))
                coords.append((y, x))
                mzs.append(np.asarray(mz))
                ints.append(np.asarray(inten))
    if pixel_size is not None:
        text = path.read_text()
        py, px = pixel_size
        extra = (
            f'<cvParam cvRef="IMS" accession="IMS:1000046" name="pixel size (x)" value="{px}"/>'
            f'<cvParam cvRef="IMS" accession="IMS:1000047" name="pixel size y" value="{py}"/>'
        )
        text = text.replace("</scanSettings>", extra + "</scanSettings>", 1)
        path.write_text(text)
    return Synthetic(path, shape, np.array(coords), mzs, ints, mode)


@pytest.fixture
def processed(tmp_path) -> Synthetic:
    return write_imzml(tmp_path / "proc.imzML")


@pytest.fixture
def continuous(tmp_path) -> Synthetic:
    return write_imzml(tmp_path / "cont.imzML", mode="continuous", mz_dtype=np.float32)


def write_two_class(path: Path, *, seed: int = 0, shape=(8, 10)) -> Path:
    """Continuous image: left half has a peak at m/z 150 (class 1), right half at 300 (class 2).

    Labels are saved for every pixel of the left and right thirds.
    """
    from imzdesk import Image

    rng = np.random.default_rng(seed)
    mz = np.linspace(100, 400, 301)
    h, w = shape
    with ImzMLWriter(
        str(path), mz_dtype=np.float64, intensity_dtype=np.float32, mode="continuous"
    ) as wr:
        for y in range(h):
            for x in range(w):
                inten = rng.uniform(0, 1, mz.size).astype(np.float32)
                peak = 150 if x < w // 2 else 300
                inten[np.abs(mz - peak) < 2] += 50
                wr.addSpectrum(mz, inten, (x + 1, y + 1))
    img = Image(path)
    labels = np.full(shape, UNLABELED, np.uint8)
    labels[:, : w // 3] = 1
    labels[:, w - w // 3 :] = 2
    img.save_labels(labels)
    return path


@pytest.fixture
def centroid(tmp_path) -> Synthetic:
    return write_imzml(tmp_path / "cent.imzML", spec_type="centroid")


def write_sparse(path: Path, spectra: list[tuple[list[float], list[float]]]) -> Path:
    """Write a one-row processed image; empty spectra are allowed.

    pyimzML cannot write empty arrays, so they are written with one peak and
    their array lengths patched to zero. Non-empty spectra need >= 2 peaks.
    """
    with ImzMLWriter(str(path), mode="processed") as wr:
        for x, (mz, inten) in enumerate(spectra):
            if not mz:
                mz, inten = [1.0], [0.0]
            else:
                assert len(mz) >= 2
            wr.addSpectrum(np.array(mz), np.array(inten), (x + 1, 1))
    text = path.read_text()
    text = text.replace(
        'name="external array length" value="1"', 'name="external array length" value="0"'
    )
    path.write_text(text)
    return path
