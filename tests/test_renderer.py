from __future__ import annotations

from vivarium.renderer import _base_tile_color, _smoothed_resource_level, _tile_resource_target
from vivarium.world import TERRAIN_GRASS, TERRAIN_WATER, Tile


def test_water_color_brightens_with_fill_level() -> None:
    empty = Tile(TERRAIN_WATER, water=0, water_capacity=10)
    full = Tile(TERRAIN_WATER, water=10, water_capacity=10)

    empty_color = _base_tile_color(empty)
    full_color = _base_tile_color(full)

    assert sum(full_color) > sum(empty_color)
    assert _tile_resource_target(empty) == 0.0
    assert _tile_resource_target(full) == 1.0


def test_empty_water_is_grey_not_black() -> None:
    empty = Tile(TERRAIN_WATER, water=0, water_capacity=10)

    color = _base_tile_color(empty)

    assert min(color) >= 40
    assert max(color) - min(color) <= 10


def test_food_color_brightens_with_growth_level() -> None:
    bare = Tile(TERRAIN_GRASS, food=0)
    grown = Tile(TERRAIN_GRASS, food=3)

    bare_color = _base_tile_color(bare)
    grown_color = _base_tile_color(grown, max_food_per_tile=3)

    assert grown_color[1] > bare_color[1]
    assert _tile_resource_target(grown, max_food_per_tile=3) == 1.0


def test_resource_color_has_no_fixed_brightness_jump() -> None:
    tile = Tile(TERRAIN_GRASS, food=1)

    bare_color = _base_tile_color(tile, resource_level=0.0)
    faint_color = _base_tile_color(tile, resource_level=0.05)
    full_color = _base_tile_color(tile, resource_level=1.0)

    faint_delta = sum(faint_color) - sum(bare_color)
    full_delta = sum(full_color) - sum(bare_color)

    assert 0 < faint_delta < full_delta * 0.05


def test_resource_level_smooths_toward_target() -> None:
    levels: dict[tuple[int, int], float] = {(1, 2): 1.0}

    first = _smoothed_resource_level((1, 2), 0.0, levels, frame_ms=16.0, speed=1)
    second = _smoothed_resource_level((1, 2), 0.0, levels, frame_ms=160.0, speed=1)

    assert 0.0 < first < 1.0
    assert 0.0 < second < first


def test_empty_resource_tiles_fade_back_in() -> None:
    levels: dict[tuple[int, int], float] = {(1, 2): 0.001}

    empty = _smoothed_resource_level((1, 2), 0.0, levels, frame_ms=5000.0, speed=1)
    appearing = _smoothed_resource_level((1, 2), 1.0, levels, frame_ms=16.0, speed=1)

    assert empty == 0.0
    assert 0.0 < appearing < 1.0


def test_food_depletion_can_fade_faster_than_growth() -> None:
    rising_levels: dict[tuple[int, int], float] = {(1, 2): 0.0}
    falling_levels: dict[tuple[int, int], float] = {(1, 2): 1.0}

    rising = _smoothed_resource_level((1, 2), 1.0, rising_levels, frame_ms=90.0, speed=1)
    falling = _smoothed_resource_level((1, 2), 0.0, falling_levels, frame_ms=90.0, speed=1, fall_half_life_ms=90.0)

    assert rising < 0.1
    assert falling == 0.5
