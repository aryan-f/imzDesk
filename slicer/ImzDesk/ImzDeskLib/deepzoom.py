"""Deep zoom of optical images: which pyramid tiles a view needs.

The optical image is shown from an overview level (see
:func:`ImzDeskLib.geometry.pick_level`). When a view zooms in past what that
level can show, the visible part is read from a finer level, tile by tile,
and drawn over the overview. These helpers are pure so they can be tested
without Slicer.

Coordinates are level-0 optical pixels ``(y, x)`` unless stated otherwise;
tiles are ``tile × tile`` pixels of their level, indexed ``(ty, tx)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TILE = 512


@dataclass(frozen=True)
class TilePlan:
    """Tiles of one level covering the visible part of the image.

    Attributes
    ----------
    level : int
        Pyramid level.
    ty0, tx0, ty1, tx1 : int
        Tile index range, end exclusive.
    """

    level: int
    ty0: int
    tx0: int
    ty1: int
    tx1: int

    @property
    def tiles(self) -> list[tuple[int, int, int]]:
        """``(level, ty, tx)`` of every tile, row by row."""
        return [
            (self.level, ty, tx)
            for ty in range(self.ty0, self.ty1)
            for tx in range(self.tx0, self.tx1)
        ]


def level_downsample(level0_shape, level_shape) -> tuple[float, float]:
    """``(dy, dx)`` of a level relative to level 0, from the shapes."""
    return level0_shape[0] / level_shape[0], level0_shape[1] / level_shape[1]


def plan_tiles(
    bounds: tuple[float, float, float, float],
    scale: float,
    level_shapes: list[tuple[int, int]],
    overview_downsample: float,
    tile: int = TILE,
    max_tiles: int = 48,
    margin: int = 1,
) -> TilePlan | None:
    """Tiles needed to show the visible part of an image at screen resolution.

    Parameters
    ----------
    bounds : tuple of float
        Visible level-0 region ``(y0, x0, y1, x1)``; may extend past the image.
    scale : float
        Level-0 pixels per screen pixel.
    level_shapes : list of tuple of int
        ``(h, w)`` of every pyramid level, level 0 first.
    overview_downsample : float
        Downsample of the level already shown; no plan is made while it is
        detailed enough.
    tile : int
        Tile side in pixels.
    max_tiles : int
        At most this many tiles; coarser levels are used to stay below it.
    margin : int
        Extra tiles around the visible ones, so small pans need no reading.

    Returns
    -------
    TilePlan or None
        ``None`` when the overview suffices or nothing of the image is visible.
    """
    h0, w0 = level_shapes[0]
    y0, x0, y1, x1 = bounds
    y0, x0 = max(y0, 0.0), max(x0, 0.0)
    y1, x1 = min(y1, float(h0)), min(x1, float(w0))
    if y1 <= y0 or x1 <= x0 or scale >= overview_downsample * 0.9:
        return None
    downsamples = [level_downsample(level_shapes[0], s) for s in level_shapes]
    # coarsest level with at least one of its pixels per screen pixel
    level = 0
    for i, (dy, dx) in enumerate(downsamples):
        if max(dy, dx) <= max(scale, 1.0) * 1.001:
            level = i
    while True:
        dy, dx = downsamples[level]
        lh, lw = level_shapes[level]
        ty0 = max(int(y0 / dy) // tile - margin, 0)
        tx0 = max(int(x0 / dx) // tile - margin, 0)
        ty1 = min(int(np.ceil(y1 / dy / tile)) + margin, -(-lh // tile))
        tx1 = min(int(np.ceil(x1 / dx / tile)) + margin, -(-lw // tile))
        if (ty1 - ty0) * (tx1 - tx0) <= max_tiles or level == len(level_shapes) - 1:
            break
        level += 1
    if max(downsamples[level]) >= overview_downsample * 0.999:
        return None  # no finer than the overview
    return TilePlan(level, ty0, tx0, ty1, tx1)


def tile_box(level_shape, ty: int, tx: int, tile: int = TILE) -> tuple[int, int, int, int]:
    """``(y, x, h, w)`` of a tile in its level's pixels, clipped to the level."""
    lh, lw = level_shape
    y, x = ty * tile, tx * tile
    return y, x, min(tile, lh - y), min(tile, lw - x)


def assemble(plan: TilePlan, tiles: dict, level_shape, tile: int = TILE) -> np.ndarray:
    """One ``(h, w, 3)`` mosaic of the plan's tiles (``tiles[(level, ty, tx)]``)."""
    y_end = tile_box(level_shape, plan.ty1 - 1, plan.tx0, tile)
    x_end = tile_box(level_shape, plan.ty0, plan.tx1 - 1, tile)
    h = y_end[0] + y_end[2] - plan.ty0 * tile
    w = x_end[1] + x_end[3] - plan.tx0 * tile
    out = np.empty((h, w, 3), np.uint8)
    for key in plan.tiles:
        _level, ty, tx = key
        y, x, th, tw = tile_box(level_shape, ty, tx, tile)
        oy, ox = y - plan.ty0 * tile, x - plan.tx0 * tile
        out[oy : oy + th, ox : ox + tw] = tiles[key][:th, :tw]
    return out


def mosaic_geometry(
    level0_spacing: tuple[float, float],
    downsample: tuple[float, float],
    plan: TilePlan,
    tile: int = TILE,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Spacing and origin (``(R, A)`` of its first pixel) of a mosaic in level-0 RAS.

    A level pixel ``i`` covers level-0 pixels ``[i·d, (i+1)·d)``; its centre is
    at level-0 coordinate ``(i + 0.5)·d − 0.5`` (as in
    :func:`ImzDeskLib.geometry.level_geometry`).
    """
    sx, sy = level0_spacing
    dy, dx = downsample
    cy = (plan.ty0 * tile + 0.5) * dy - 0.5
    cx = (plan.tx0 * tile + 0.5) * dx - 0.5
    return (sx * dx, sy * dy), (-sx * cx, -sy * cy)
