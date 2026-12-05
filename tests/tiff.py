"""Write small tiled, pyramidal RGB TIFFs that OpenSlide reads as ``generic-tiff``."""

from __future__ import annotations

import itertools
import struct
from pathlib import Path

import numpy as np

TILE = 64

# tag ids
_NEW_SUBFILE, _WIDTH, _LENGTH, _BITS, _COMPRESSION, _PHOTOMETRIC = 254, 256, 257, 258, 259, 262
_SAMPLES, _XRES, _YRES, _PLANAR, _RES_UNIT = 277, 282, 283, 284, 296
_TILE_W, _TILE_L, _TILE_OFFSETS, _TILE_COUNTS = 322, 323, 324, 325
_SHORT, _LONG, _RATIONAL = 3, 4, 5


def write_pyramid(path: Path, levels: list[np.ndarray], mpp: float | None = None) -> None:
    """Write ``levels`` (uint8 ``(h, w, 3)``, largest first) as a tiled pyramid TIFF."""
    body = bytearray(b"II" + struct.pack("<HI", 42, 0))
    ifd_offsets = []
    for i, level in enumerate(levels):
        h, w = level.shape[:2]
        ty, tx = -(-h // TILE), -(-w // TILE)
        padded = np.zeros((ty * TILE, tx * TILE, 3), np.uint8)
        padded[:h, :w] = level
        offsets = []
        for r in range(ty):
            for c in range(tx):
                offsets.append(len(body))
                body += padded[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE].tobytes()
        bits_at = len(body)
        body += struct.pack("<HHH", 8, 8, 8)
        offsets_at = len(body)
        body += struct.pack(f"<{len(offsets)}I", *offsets)
        counts_at = len(body)
        body += struct.pack(f"<{len(offsets)}I", *([TILE * TILE * 3] * len(offsets)))
        res_at = len(body)
        # pixels per centimetre, so OpenSlide derives microns per pixel
        ppcm = round(1e4 / (mpp * (w and levels[0].shape[1] / w))) if mpp else 1
        body += struct.pack("<IIII", ppcm, 1, ppcm, 1)
        if len(body) % 2:
            body += b"\0"
        tags = [
            (_NEW_SUBFILE, _LONG, 1, 1 if i else 0),
            (_WIDTH, _LONG, 1, w),
            (_LENGTH, _LONG, 1, h),
            (_BITS, _SHORT, 3, bits_at),
            (_COMPRESSION, _SHORT, 1, 1),
            (_PHOTOMETRIC, _SHORT, 1, 2),
            (_SAMPLES, _SHORT, 1, 3),
            (_XRES, _RATIONAL, 1, res_at),
            (_YRES, _RATIONAL, 1, res_at + 8),
            (_PLANAR, _SHORT, 1, 1),
            (_RES_UNIT, _SHORT, 1, 3 if mpp else 1),
            (_TILE_W, _SHORT, 1, TILE),
            (_TILE_L, _SHORT, 1, TILE),
            (_TILE_OFFSETS, _LONG, len(offsets), offsets_at if len(offsets) > 1 else offsets[0]),
            (_TILE_COUNTS, _LONG, len(offsets), counts_at if len(offsets) > 1 else TILE**2 * 3),
        ]
        ifd_offsets.append(len(body))
        body += struct.pack("<H", len(tags))
        for tag, typ, count, value in tags:
            if typ == _SHORT and count == 1:
                body += struct.pack("<HHIHH", tag, typ, count, value, 0)
            else:
                body += struct.pack("<HHII", tag, typ, count, value)
        body += struct.pack("<I", 0)  # next IFD, patched below
    struct.pack_into("<I", body, 4, ifd_offsets[0])
    for a, b in itertools.pairwise(ifd_offsets):
        n = struct.unpack_from("<H", body, a)[0]
        struct.pack_into("<I", body, a + 2 + 12 * n, b)
    Path(path).write_bytes(bytes(body))
