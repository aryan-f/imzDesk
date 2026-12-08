"""Selection shapes on the MSI raster, like Photoshop's marquee and lasso tools.

Coordinates are ``(y, x)`` in MSI pixels, with pixel centres at integers, so
pixel ``(r, c)`` covers ``[r - 0.5, r + 0.5] × [c - 0.5, c + 0.5]``. Every
shape becomes an exact set of pixels: a pixel is selected when its centre is
inside the shape.

The magnetic lasso follows edges of the displayed image with a live wire: the
cheapest 8-connected path between two pixels, where crossing a pixel costs
less the stronger the edge it lies on.
"""

from __future__ import annotations

import numpy as np

AUTO_ANCHOR = 32
"""Length (pixels) of the live wire beyond which the magnetic lasso fixes part of it."""

WIRE_MARGIN = 24
"""Pixels around the anchor and the cursor searched for the live wire."""


def clamp(p: tuple[float, float], shape: tuple[int, int]) -> tuple[int, int]:
    """The pixel containing ``p``, clamped to the raster."""
    h, w = shape
    return (
        int(min(max(np.floor(p[0] + 0.5), 0), h - 1)),
        int(min(max(np.floor(p[1] + 0.5), 0), w - 1)),
    )


def box(
    p0: tuple[float, float], p1: tuple[float, float], shape: tuple[int, int], square: bool = False
) -> tuple[int, int, int, int]:
    """Pixels spanned by a drag from ``p0`` to ``p1``: ``(y0, x0, y1, x1)``, inclusive.

    Both end pixels are included, so a click without dragging spans one pixel.
    With ``square``, the shorter side grows to the longer one, away from ``p0``.
    """
    (ya, xa), (yb, xb) = clamp(p0, shape), clamp(p1, shape)
    if square:
        side = max(abs(yb - ya), abs(xb - xa))
        yb = ya + side * (1 if yb >= ya else -1)
        xb = xa + side * (1 if xb >= xa else -1)
        yb, xb = clamp((yb, xb), shape)
    return min(ya, yb), min(xa, xb), max(ya, yb), max(xa, xb)


def rectangle_mask(shape: tuple[int, int], span: tuple[int, int, int, int]) -> np.ndarray:
    """Pixels of the inclusive box ``(y0, x0, y1, x1)``."""
    y0, x0, y1, x1 = span
    mask = np.zeros(shape, bool)
    mask[y0 : y1 + 1, x0 : x1 + 1] = True
    return mask


def ellipse_mask(shape: tuple[int, int], span: tuple[int, int, int, int]) -> np.ndarray:
    """Pixels whose centres fall in the ellipse inscribed in the box ``(y0, x0, y1, x1)``.

    The ellipse touches the outer edges of the box's pixels, so a one-pixel
    box selects its pixel and the box's middle row and column are always full.
    """
    y0, x0, y1, x1 = span
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    ry, rx = (y1 - y0 + 1) / 2, (x1 - x0 + 1) / 2
    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    mask = np.zeros(shape, bool)
    mask[y0 : y1 + 1, x0 : x1 + 1] = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
    return mask


def polygon_mask(shape: tuple[int, int], vertices) -> np.ndarray:
    """Pixels whose centres are inside the closed polygon ``vertices`` (``(n, 2)``, ``(y, x)``).

    Self-intersecting outlines are filled with the even-odd rule, as a lasso
    loop that crosses itself is in Photoshop.
    """
    h, w = shape
    mask = np.zeros(shape, bool)
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    if len(v) < 3:
        return mask
    a, b = v, np.roll(v, -1, axis=0)
    r0 = max(int(np.ceil(v[:, 0].min())), 0)
    r1 = min(int(np.floor(v[:, 0].max())), h - 1)
    if r1 < r0:
        return mask
    rows = np.arange(r0, r1 + 1, dtype=np.float64)[:, None]
    ya, yb = a[:, 0][None, :], b[:, 0][None, :]
    # an edge crosses row y when y lies in [min, max) of its ends (half-open: no double counts)
    crosses = (ya <= rows) != (yb <= rows)
    with np.errstate(divide="ignore", invalid="ignore"):  # horizontal edges never cross
        t = (rows - ya) / (yb - ya)
        xs = np.where(crosses, a[:, 1][None, :] + t * (b[:, 1] - a[:, 1])[None, :], np.inf)
    xs.sort(axis=1)
    cols = np.arange(w, dtype=np.float64)
    for i, row in enumerate(xs):
        row = row[np.isfinite(row)]
        if len(row) < 2:
            continue
        # columns inside: an odd number of crossings to their left
        inside = (np.searchsorted(row, cols, side="right") % 2) == 1
        mask[r0 + i] = inside
    return mask


def path_mask(shape: tuple[int, int], path) -> np.ndarray:
    """The pixels of an integer path (``(n, 2)``, ``(y, x)``) inside the raster."""
    mask = np.zeros(shape, bool)
    p = np.asarray(path, dtype=np.int64).reshape(-1, 2)
    ok = (p[:, 0] >= 0) & (p[:, 0] < shape[0]) & (p[:, 1] >= 0) & (p[:, 1] < shape[1])
    mask[p[ok, 0], p[ok, 1]] = True
    return mask


def lasso_mask(shape: tuple[int, int], path, include_path: bool = False) -> np.ndarray:
    """Pixels inside the closed ``path``; with ``include_path``, the pixels it runs
    through too (the magnetic lasso runs along the edge pixels it found)."""
    mask = polygon_mask(shape, path)
    if include_path:
        mask |= path_mask(shape, np.round(np.asarray(path, dtype=np.float64)))
    return mask


def runs(mask: np.ndarray) -> np.ndarray:
    """Horizontal runs of ``mask``: ``(n, 3)`` rows of ``(y, x0, x1)``, inclusive."""
    m = np.asarray(mask, bool)
    padded = np.zeros((m.shape[0], m.shape[1] + 2), np.int8)
    padded[:, 1:-1] = m
    d = np.diff(padded, axis=1)
    ys, starts = np.nonzero(d == 1)
    _ye, ends = np.nonzero(d == -1)
    return np.stack([ys, starts, ends - 1], axis=1) if len(ys) else np.zeros((0, 3), np.int64)


# -- magnetic lasso ---------------------------------------------------------------------------


def edge_cost(values: np.ndarray) -> np.ndarray:
    """Cost of a live wire through each pixel: low on strong edges of ``values``.

    ``values`` is what the view shows, ``(h, w)`` or ``(h, w, channels)``, with
    ``nan`` where there is no spectrum (which then counts as below the lowest
    value, so the border of the measured area is an edge too).
    """
    from scipy import ndimage

    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 2:
        v = v[..., None]
    grad = np.zeros(v.shape[:2])
    for c in range(v.shape[-1]):
        ch = v[..., c]
        finite = np.isfinite(ch)
        if not finite.any():
            continue
        lo, hi = ch[finite].min(), ch[finite].max()
        scaled = (ch - lo) / (hi - lo) if hi > lo else np.ones_like(ch)
        ch = np.where(finite, 0.2 + 0.8 * scaled, 0.0)
        grad += np.hypot(ndimage.sobel(ch, 0), ndimage.sobel(ch, 1))
    top = np.percentile(grad, 99) if grad.any() else 0.0
    strength = np.clip(grad / top, 0, 1) if top > 0 else grad
    return 1.0 - strength + 0.02


class LiveWire:
    """Cheapest paths from an anchor pixel over an :func:`edge_cost` map.

    Paths are searched in a window around the anchor that grows to reach the
    target, so moving the cursor near the anchor stays fast.
    """

    def __init__(self, cost: np.ndarray) -> None:
        self.cost = np.asarray(cost, dtype=np.float64)
        self.anchor: tuple[int, int] | None = None
        self._window: tuple[int, int, int, int] | None = None
        self._pred: np.ndarray | None = None

    def set_anchor(self, anchor: tuple[int, int]) -> None:
        self.anchor = (int(anchor[0]), int(anchor[1]))
        self._window = None
        self._pred = None

    def path_to(self, target: tuple[int, int]) -> np.ndarray:
        """Pixels from the anchor to ``target``, both included: ``(n, 2)`` of ``(y, x)``."""
        if self.anchor is None:
            raise ValueError("no anchor")
        target = (int(target[0]), int(target[1]))
        if not self._covers(target):
            self._search(target)
        y0, x0, _y1, x1 = self._window
        w = x1 - x0
        start = (self.anchor[0] - y0) * w + (self.anchor[1] - x0)
        node = (target[0] - y0) * w + (target[1] - x0)
        out = [node]
        while node != start:
            node = int(self._pred[node])
            if node < 0:  # unreachable (cannot happen on a connected grid)
                return np.array([self.anchor, target])
            out.append(node)
        out.reverse()
        idx = np.array(out)
        return np.stack([idx // w + y0, idx % w + x0], axis=1)

    def _covers(self, p: tuple[int, int]) -> bool:
        if self._window is None:
            return False
        y0, x0, y1, x1 = self._window
        return y0 <= p[0] < y1 and x0 <= p[1] < x1

    def _search(self, target: tuple[int, int]) -> None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        h, w = self.cost.shape
        ay, ax = self.anchor
        y0 = max(min(ay, target[0]) - WIRE_MARGIN, 0)
        x0 = max(min(ax, target[1]) - WIRE_MARGIN, 0)
        y1 = min(max(ay, target[0]) + WIRE_MARGIN + 1, h)
        x1 = min(max(ax, target[1]) + WIRE_MARGIN + 1, w)
        cost = self.cost[y0:y1, x0:x1]
        wh, ww = cost.shape
        ids = np.arange(wh * ww).reshape(wh, ww)
        rows, cols, weights = [], [], []
        # stepping into a pixel costs its cost, times the step length
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            # pixel pairs (a, b) with b = a + (dy, dx)
            sl_a = (slice(0, wh - dy), slice(max(0, -dx), ww - max(0, dx)))
            sl_b = (slice(dy, wh), slice(max(0, dx), ww - max(0, -dx)))
            a, b = ids[sl_a].ravel(), ids[sl_b].ravel()
            length = np.hypot(dy, dx)
            rows += [a, b]
            cols += [b, a]
            weights += [cost[sl_b].ravel() * length, cost[sl_a].ravel() * length]
        graph = coo_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(wh * ww, wh * ww),
        ).tocsr()
        start = (ay - y0) * ww + (ax - x0)
        _dist, pred = dijkstra(graph, indices=start, return_predecessors=True)
        self._window = (y0, x0, y1, x1)
        self._pred = pred


def cool(path: np.ndarray, limit: int = AUTO_ANCHOR) -> int:
    """Index along a live wire where the magnetic lasso fixes a new anchor, or 0.

    Once the wire is longer than ``limit`` pixels, its first two thirds are
    unlikely to change any more, as with Photoshop's automatic fastening points.
    """
    return (len(path) * 2) // 3 if len(path) > limit else 0
