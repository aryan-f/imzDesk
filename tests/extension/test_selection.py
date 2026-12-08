import numpy as np
import pytest
from ImzDeskLib.selection import (
    LiveWire,
    box,
    clamp,
    cool,
    edge_cost,
    ellipse_mask,
    lasso_mask,
    path_mask,
    polygon_mask,
    rectangle_mask,
    runs,
)

SHAPE = (20, 30)


def test_clamp_and_box():
    assert clamp((2.4, 3.6), SHAPE) == (2, 4)
    assert clamp((-3, 40), SHAPE) == (0, 29)
    # both end pixels are included, whichever way the drag goes
    assert box((5.2, 8.9), (2.0, 3.1), SHAPE) == (2, 3, 5, 9)
    assert box((4, 4), (4.3, 3.8), SHAPE) == (4, 4, 4, 4)  # a click: one pixel
    # square: the shorter side grows to the longer one, away from the start
    assert box((10, 10), (12, 4), SHAPE, square=True) == (10, 4, 16, 10)
    assert box((10, 10), (12, 4), SHAPE, square=False) == (10, 4, 12, 10)
    assert box((1, 1), (-5, 3), SHAPE, square=True) == (0, 1, 1, 3)  # clamped to the raster


def test_rectangle_mask():
    m = rectangle_mask(SHAPE, (2, 3, 5, 9))
    assert m.sum() == 4 * 7 and m[2, 3] and m[5, 9] and not m[6, 9] and not m[5, 10]


def test_ellipse_mask():
    assert ellipse_mask(SHAPE, (4, 4, 4, 4)).sum() == 1  # one pixel
    m = ellipse_mask(SHAPE, (0, 0, 10, 10))
    assert m[5, :11].all() and m[:11, 5].all()  # the middle row and column are full
    assert not m[0, 0] and not m[10, 10]  # corners are outside
    assert not m[:, 11:].any() and not m[11:].any()
    e = m[:11, :11]
    np.testing.assert_array_equal(e, e[::-1])  # symmetric
    np.testing.assert_array_equal(e, e[:, ::-1])
    np.testing.assert_array_equal(e, e.T)
    assert abs(m.sum() - np.pi * 5.5**2) < 12  # close to the area


def test_polygon_mask_pixel_centres():
    # a box through pixel edges selects exactly the pixels inside
    m = polygon_mask(SHAPE, [(1.5, 1.5), (1.5, 4.5), (3.5, 4.5), (3.5, 1.5)])
    np.testing.assert_array_equal(m, rectangle_mask(SHAPE, (2, 2, 3, 4)))
    # a triangle: centres strictly left of the diagonal
    tri = polygon_mask(SHAPE, [(-0.5, -0.5), (9.5, -0.5), (9.5, 9.5)])
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    expected = (xx < yy + 0.0) & (yy <= 9)
    assert (tri ^ expected).sum() <= 10  # only centres exactly on the diagonal may differ
    assert tri[9, 0] and not tri[0, 9]


def test_polygon_mask_even_odd_and_degenerate():
    # a bow tie crossing itself: both lobes are in, the crossing is not doubled
    m = polygon_mask((10, 10), [(0.2, 0.2), (8.8, 8.8), (8.8, 0.2), (0.2, 8.8)])
    assert m[1, 4] and m[7, 4] and not m[4, 1]
    assert not polygon_mask(SHAPE, [(1, 1), (5, 5)]).any()  # two points: nothing
    assert not polygon_mask(SHAPE, [(25, 1), (26, 5), (27, 1)]).any()  # below the raster
    clipped = polygon_mask((10, 10), [(-5, -5), (-5, 20), (20, 20), (20, -5)])
    assert clipped.all()


def test_lasso_mask_includes_the_path():
    # through pixel centres, one pixel at a time, as the live wire gives it
    loop = [(2, x) for x in range(2, 6)] + [(y, 6) for y in range(2, 6)]
    loop += [(6, x) for x in range(6, 2, -1)] + [(y, 2) for y in range(6, 2, -1)]
    inner = lasso_mask(SHAPE, loop)
    full = lasso_mask(SHAPE, loop, include_path=True)
    # centres on the outline: the top and left edges are in, the bottom and right out
    assert inner[4, 4] and inner[2, 4] and not inner[6, 4] and not inner[4, 6]
    assert full[6, 4] and full[4, 6] and full[6, 6]
    assert path_mask(SHAPE, [(0, 0), (-1, 3), (19, 29), (25, 0)]).sum() == 2


def test_runs():
    m = np.zeros((3, 8), bool)
    m[0, 1:4] = True
    m[0, 6] = True
    m[2, :] = True
    np.testing.assert_array_equal(runs(m), [[0, 1, 3], [0, 6, 6], [2, 0, 7]])
    assert runs(np.zeros((2, 2), bool)).shape == (0, 3)


def _step_image(h=40, w=60, edge=30):
    v = np.zeros((h, w))
    v[:, edge:] = 1.0
    return v


def test_edge_cost():
    cost = edge_cost(_step_image())
    assert cost[:, 29:31].max() < 0.1  # on the edge
    assert cost[:, :25].min() > 0.9 and cost[:, 35:].min() > 0.9
    rgb = np.stack([_step_image(), np.zeros((40, 60)), np.full((40, 60), np.nan)], axis=-1)
    assert edge_cost(rgb)[:, 29:31].max() < 0.1
    flat = edge_cost(np.ones((5, 5)))
    assert np.allclose(flat, 1.02)
    # no spectrum counts as below the lowest value: its border is an edge
    holes = np.ones((20, 20))
    holes[:, :10] = np.nan
    assert edge_cost(holes)[:, 9:11].max() < 0.1


def test_live_wire_follows_the_edge():
    wire = LiveWire(edge_cost(_step_image()))
    with pytest.raises(ValueError):
        wire.path_to((1, 1))
    wire.set_anchor((2, 30))
    path = wire.path_to((37, 30))
    assert tuple(path[0]) == (2, 30) and tuple(path[-1]) == (37, 30)
    assert set(path[:, 1]) <= {29, 30}  # along the edge
    steps = np.abs(np.diff(path, axis=0))
    assert steps.max() == 1  # 8-connected
    # a target off the edge: the wire still uses the edge most of the way
    path = wire.path_to((37, 34))
    assert (np.isin(path[:, 1], [29, 30])).mean() > 0.7


def test_live_wire_grows_its_window():
    cost = edge_cost(_step_image(h=200, w=60))
    wire = LiveWire(cost)
    wire.set_anchor((0, 30))
    near = wire.path_to((10, 30))
    assert wire._window[2] < 200  # only around the anchor
    far = wire.path_to((199, 30))
    assert tuple(far[-1]) == (199, 30) and wire._window[2] == 200
    assert len(near) == 11 and len(far) == 200
    wire.set_anchor((5, 5))
    assert tuple(wire.path_to((5, 5))[0]) == (5, 5)


def test_cool():
    assert cool(np.zeros((10, 2))) == 0
    assert cool(np.zeros((33, 2))) == 22
    assert cool(np.zeros((12, 2)), limit=10) == 8
