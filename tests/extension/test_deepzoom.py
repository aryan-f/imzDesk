import numpy as np
from ImzDeskLib.deepzoom import (
    TilePlan,
    assemble,
    level_downsample,
    mosaic_geometry,
    plan_tiles,
    tile_box,
)
from ImzDeskLib.geometry import level_geometry

# a 3-level pyramid: 20000 × 30000, 5000 × 7500, 1250 × 1875
SHAPES = [(20000, 30000), (5000, 7500), (1250, 1875)]


def test_overview_suffices_when_zoomed_out():
    # the whole image in a 1000 px view: 30 level-0 pixels per screen pixel
    assert plan_tiles((0, 0, 20000, 30000), 30.0, SHAPES, overview_downsample=16) is None


def test_nothing_visible():
    assert plan_tiles((-500, -500, -10, -10), 1.0, SHAPES, overview_downsample=16) is None


def test_zoomed_in_uses_level_0():
    plan = plan_tiles((1000, 2000, 1600, 2800), 0.8, SHAPES, overview_downsample=16)
    assert plan.level == 0
    # visible tiles 1..3 (rows) and 3..5 (columns), plus one tile of margin
    assert (plan.ty0, plan.tx0, plan.ty1, plan.tx1) == (0, 2, 5, 7)
    assert len(plan.tiles) == 25
    assert plan.tiles[0] == (0, 0, 2)


def test_intermediate_zoom_uses_coarser_level():
    plan = plan_tiles((0, 0, 4000, 6000), 5.0, SHAPES, overview_downsample=16)
    assert plan.level == 1


def test_tile_budget_moves_to_coarser_levels():
    plan = plan_tiles((0, 0, 20000, 30000), 1.0, SHAPES, overview_downsample=64, max_tiles=48)
    assert plan.level == 2
    assert len(plan.tiles) <= 48


def test_no_plan_when_only_the_overview_level_fits():
    # the budget forces the overview's own level
    plan = plan_tiles((0, 0, 20000, 30000), 1.0, SHAPES, overview_downsample=16, max_tiles=4)
    assert plan is None


def test_bounds_clipped_to_the_last_tile():
    plan = plan_tiles((19500, 29500, 21000, 31000), 0.5, SHAPES, overview_downsample=16)
    assert plan.ty1 == -(-20000 // 512) and plan.tx1 == -(-30000 // 512)


def test_tile_box_clips_edges():
    assert tile_box((1000, 700), 0, 0) == (0, 0, 512, 512)
    assert tile_box((1000, 700), 1, 1) == (512, 512, 488, 188)


def test_assemble_places_tiles():
    shape = (1000, 700)
    plan = TilePlan(level=0, ty0=0, tx0=0, ty1=2, tx1=2)
    tiles = {}
    for key in plan.tiles:
        _l, ty, tx = key
        _y, _x, h, w = tile_box(shape, ty, tx)
        tiles[key] = np.full((h, w, 3), ty * 10 + tx, np.uint8)
    out = assemble(plan, tiles, shape)
    assert out.shape == (1000, 700, 3)
    assert out[0, 0, 0] == 0 and out[0, 600, 0] == 1 and out[900, 0, 0] == 10
    assert out[999, 699, 0] == 11


def test_assemble_offset_plan():
    shape = (2000, 2000)
    plan = TilePlan(level=0, ty0=1, tx0=2, ty1=2, tx1=4)
    tiles = {k: np.full((512, 512, 3), k[2], np.uint8) for k in plan.tiles}
    out = assemble(plan, tiles, shape)
    assert out.shape == (512, 2000 - 1024, 3)  # the last tile is clipped
    assert out[0, 0, 0] == 2 and out[0, 600, 0] == 3


def test_level_downsample():
    assert level_downsample(SHAPES[0], SHAPES[1]) == (4.0, 4.0)


def test_mosaic_geometry_matches_level_geometry():
    spacing0 = (0.0005, 0.0004)
    plan = TilePlan(level=1, ty0=0, tx0=0, ty1=1, tx1=1)
    assert mosaic_geometry(spacing0, (4.0, 4.0), plan) == level_geometry(spacing0, (4.0, 4.0))


def test_mosaic_geometry_offset():
    spacing0 = (0.001, 0.002)
    plan = TilePlan(level=0, ty0=2, tx0=3, ty1=3, tx1=4)
    spacing, origin = mosaic_geometry(spacing0, (1.0, 1.0), plan)
    assert spacing == spacing0
    # first voxel is level-0 pixel (1024, 1536): R = -sx·x, A = -sy·y
    np.testing.assert_allclose(origin, (-0.001 * 1536, -0.002 * 1024))
