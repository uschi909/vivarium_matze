from __future__ import annotations

from random import Random

from vivarium.actions import ActionProposal, ActionType
from vivarium.config import SimulationConfig, policy_by_name
from vivarium.entity import Entity
from vivarium.genome import Instruction, clone_genome
from vivarium.markers import MARKER_SETTLEMENT
from vivarium.vm import GenomeVM
from vivarium.weights import DEFAULT_WEIGHTS
from vivarium.world import TERRAIN_FARM, TERRAIN_GRASS, TERRAIN_WATER, World


def make_entity(world: World) -> Entity:
    x, y = world.spawn_position()
    return Entity(1, x, y, clone_genome(), dict(DEFAULT_WEIGHTS), energy=20.0, hydration=20.0)


def set_water_source(world: World, pos: tuple[int, int], capacity: int = 3, water: int | None = None) -> None:
    tile = world.tile(pos)
    tile.terrain = TERRAIN_WATER
    tile.water_capacity = capacity
    tile.water = capacity if water is None else water
    world._index_water_sources()


def adjacent_pos(world: World, pos: tuple[int, int]) -> tuple[int, int]:
    x, y = pos
    water_pos = (min(x + 1, world.width - 1), y)
    if water_pos == pos:
        water_pos = (x - 1, y)
    return water_pos


def test_gather_moves_food_from_tile_to_inventory() -> None:
    world = World(SimulationConfig(width=12, height=12, seed=1), Random(1))
    entity = make_entity(world)
    world.tile(entity.pos).food = 2

    result = world.apply_action(entity, ActionProposal(ActionType.GATHER))

    assert result.success
    assert entity.food == 1
    assert world.tile(entity.pos).food == 1
    assert entity.stats.gathered == 1


def test_drop_works_at_storage() -> None:
    world = World(SimulationConfig(width=12, height=12, seed=1), Random(1))
    entity = make_entity(world)
    world.create_settlement(entity.pos)
    entity.set_food(2)

    result = world.apply_action(entity, ActionProposal(ActionType.DROP))

    assert result.success
    assert entity.food == 0
    assert world.stored_food == 2


def test_drop_works_within_storage_radius() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, storage_radius=2, seed=1)
    world = World(config, Random(1))
    settlement = world.create_settlement((5, 5))
    entity = Entity(1, 6, 5, clone_genome(), dict(DEFAULT_WEIGHTS), energy=20.0, hydration=20.0)
    world.tile(entity.pos).terrain = TERRAIN_GRASS
    entity.set_food(1)

    result = world.apply_action(entity, ActionProposal(ActionType.DROP))

    assert result.success
    assert entity.food == 0
    assert settlement.stored_food == 1
    assert world.stored_food == 1


def test_drop_fails_outside_storage_radius() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, storage_radius=1, seed=1)
    world = World(config, Random(1))
    world.create_settlement((5, 5))
    entity = Entity(1, 7, 5, clone_genome(), dict(DEFAULT_WEIGHTS), energy=20.0, hydration=20.0)
    world.tile(entity.pos).terrain = TERRAIN_GRASS
    entity.set_food(1)

    result = world.apply_action(entity, ActionProposal(ActionType.DROP))

    assert not result.success
    assert result.reason == "not_at_settlement"
    assert entity.food == 1
    assert world.stored_food == 0


def test_water_deposit_overflows_at_settlement_capacity() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, settlement_water_capacity=5, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos)
    settlement.stored_water = 4
    world.stored_water = 4
    entity.set_water(3)

    result = world.apply_action(entity, ActionProposal(ActionType.DROP))

    assert result.success
    assert result.stored_water_delta == 1
    assert entity.water == 0
    assert settlement.stored_water == 5
    assert world.stored_water == 5
    assert entity.stats.deposited_water == 1


def test_gather_water_depletes_finite_source() -> None:
    world = World(SimulationConfig(width=12, height=12, water_chance=0.0, water_source_count=0, water_regen_chance=0.0, seed=1), Random(1))
    entity = make_entity(world)
    water_pos = adjacent_pos(world, entity.pos)
    set_water_source(world, water_pos, capacity=1)

    first = world.apply_action(entity, ActionProposal(ActionType.GATHER_WATER))
    second = world.apply_action(entity, ActionProposal(ActionType.GATHER_WATER))

    assert first.success
    assert entity.water == 1
    assert entity.stats.gathered_water == 1
    assert not second.success
    assert second.reason == "no_water_source"
    assert world.tile(water_pos).water == 0
    assert not world._near_water(entity.pos)


def test_shallow_water_pits_do_not_regenerate_by_default() -> None:
    config = SimulationConfig(
        width=12,
        height=12,
        water_chance=0.0,
        water_source_count=0,
        water_regen_chance=1.0,
        shallow_water_capacity=5,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    water_pos = adjacent_pos(world, entity.pos)
    set_water_source(world, water_pos, capacity=config.shallow_water_capacity, water=0)

    world._regenerate_water()

    assert world.tile(water_pos).water == 0


def test_connected_shallow_water_regenerates_by_default() -> None:
    config = SimulationConfig(
        width=12,
        height=12,
        water_chance=0.0,
        water_source_count=0,
        water_regen_chance=1.0,
        shallow_water_capacity=5,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    first_pos = adjacent_pos(world, entity.pos)
    second_pos = (first_pos[0] + 1, first_pos[1]) if first_pos[0] + 1 < world.width else (first_pos[0] - 1, first_pos[1])
    set_water_source(world, first_pos, capacity=config.shallow_water_capacity, water=0)
    set_water_source(world, second_pos, capacity=config.shallow_water_capacity, water=0)

    world._regenerate_water()

    assert world.tile(first_pos).water > 1
    assert world.tile(second_pos).water > 1


def test_isolated_deep_water_regen_is_configurable() -> None:
    config = SimulationConfig(
        width=12,
        height=12,
        water_chance=0.0,
        water_source_count=0,
        water_regen_chance=1.0,
        shallow_water_capacity=5,
        water_source_capacity=12,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    water_pos = adjacent_pos(world, entity.pos)
    set_water_source(world, water_pos, capacity=config.water_source_capacity, water=0)

    world._regenerate_water()

    assert world.tile(water_pos).water == 0

    enabled = World(
        SimulationConfig(
            width=12,
            height=12,
            water_chance=0.0,
            water_source_count=0,
            water_regen_chance=1.0,
            shallow_water_capacity=5,
            water_source_capacity=12,
            isolated_water_regen_multiplier=1.0,
            seed=1,
        ),
        Random(1),
    )
    enabled_entity = make_entity(enabled)
    enabled_pos = adjacent_pos(enabled, enabled_entity.pos)
    set_water_source(enabled, enabled_pos, capacity=enabled.config.water_source_capacity, water=0)

    enabled._regenerate_water()

    assert enabled.tile(enabled_pos).water == 1


def test_connected_water_border_has_higher_regen_multiplier() -> None:
    config = SimulationConfig(width=12, height=12, water_chance=0.0, water_source_count=0, seed=1)
    world = World(config, Random(1))
    isolated_pos = (2, 2)
    center_pos = (5, 5)
    border_pos = (4, 5)
    set_water_source(world, isolated_pos, capacity=10, water=0)
    for y in range(4, 7):
        for x in range(4, 7):
            set_water_source(world, (x, y), capacity=10, water=0)

    isolated = world._water_regen_multiplier(isolated_pos, world.tile(isolated_pos))
    center = world._water_regen_multiplier(center_pos, world.tile(center_pos))
    border = world._water_regen_multiplier(border_pos, world.tile(border_pos))

    assert isolated == config.isolated_water_regen_multiplier
    assert border > isolated
    assert border > center


def test_connected_water_reports_shared_reservoir_fill() -> None:
    world = World(SimulationConfig(width=12, height=12, water_chance=0.0, water_source_count=0, seed=1), Random(1))
    first_pos = (5, 5)
    second_pos = (6, 5)
    set_water_source(world, first_pos, capacity=10, water=10)
    set_water_source(world, second_pos, capacity=10, water=0)

    reservoirs = world.water_reservoirs()

    assert reservoirs[first_pos][0] == reservoirs[second_pos][0]
    assert reservoirs[first_pos][1] == 0.5
    assert reservoirs[second_pos][1] == 0.5


def test_settlement_site_requires_active_water_source() -> None:
    world = World(SimulationConfig(width=12, height=12, initial_settlements=0, water_chance=0.0, water_source_count=0, seed=1), Random(1))
    entity = make_entity(world)
    water_pos = adjacent_pos(world, entity.pos)
    set_water_source(world, water_pos, capacity=1, water=0)

    assert not world._valid_settlement_site(entity.pos)

    world.tile(water_pos).water = 1
    world._index_water_sources()

    assert world._valid_settlement_site(entity.pos)


def test_initial_food_is_clustered() -> None:
    config = SimulationConfig(
        width=24,
        height=18,
        initial_settlements=0,
        initial_food_chance=0.0,
        food_cluster_count=2,
        food_cluster_radius=3,
        food_cluster_chance=1.0,
        water_chance=0.0,
        water_source_count=0,
        seed=2,
    )
    world = World(config, Random(2))
    food_positions = [
        (x, y)
        for y, row in enumerate(world.grid)
        for x, tile in enumerate(row)
        if tile.food > 0
    ]
    clustered = sum(
        1
        for x, y in food_positions
        if any(abs(x - ox) + abs(y - oy) <= 2 for ox, oy in food_positions if (ox, oy) != (x, y))
    )

    assert food_positions
    assert clustered >= int(len(food_positions) * 0.8)


def test_drink_consumes_inventory_water() -> None:
    world = World(SimulationConfig(width=12, height=12, seed=1), Random(1))
    entity = make_entity(world)
    entity.hydration = 5.0
    entity.set_water(1)

    result = world.apply_action(entity, ActionProposal(ActionType.DRINK))

    assert result.success
    assert entity.water == 0
    assert entity.hydration > 5.0
    assert entity.stats.consumed_water == 1


def test_rest_consumes_inventory_food() -> None:
    world = World(SimulationConfig(width=12, height=12, seed=1), Random(1))
    entity = make_entity(world)
    world.create_settlement(entity.pos)
    entity.energy = 5.0
    entity.set_food(1)

    result = world.apply_action(entity, ActionProposal(ActionType.REST))

    assert result.success
    assert entity.food == 0
    assert entity.energy > 5.0
    assert entity.stats.consumed == 1


def test_rest_does_not_consume_food_at_energy_cap() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.energy = config.max_energy
    entity.set_food(1)

    result = world.apply_action(entity, ActionProposal(ActionType.REST))

    assert not result.success
    assert result.reason == "rest_not_needed"
    assert entity.food == 1
    assert entity.stats.consumed == 0


def test_settlement_food_stock_is_reserved_until_emergency() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, settlement_food_reserve=4, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.energy = config.max_energy * (config.settlement_food_emergency_energy_ratio + 0.1)
    settlement = world.create_settlement(entity.pos)
    settlement.stored_food = config.settlement_food_reserve + 10
    world.stored_food = settlement.stored_food

    result = world.apply_action(entity, ActionProposal(ActionType.REST))

    assert not result.success
    assert result.reason == "settlement_food_reserved"
    assert settlement.stored_food == config.settlement_food_reserve + 10
    assert world.stored_food == config.settlement_food_reserve + 10


def test_settlement_food_reserve_allows_emergency_eating() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, settlement_food_reserve=4, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.energy = config.max_energy * config.settlement_food_emergency_energy_ratio
    settlement = world.create_settlement(entity.pos)
    settlement.stored_food = config.settlement_food_reserve
    world.stored_food = config.settlement_food_reserve

    result = world.apply_action(entity, ActionProposal(ActionType.REST))

    assert result.success
    assert settlement.stored_food == config.settlement_food_reserve - 1
    assert world.stored_food == config.settlement_food_reserve - 1
    assert entity.stats.consumed == 1


def test_settlement_water_stock_is_reserved_until_emergency() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.hydration = config.max_hydration * (config.settlement_water_emergency_hydration_ratio + 0.1)
    settlement = world.create_settlement(entity.pos)
    settlement.stored_water = 5
    world.stored_water = 5

    result = world.apply_action(entity, ActionProposal(ActionType.DRINK))

    assert not result.success
    assert result.reason == "settlement_water_reserved"
    assert settlement.stored_water == 5
    assert world.stored_water == 5


def test_settlement_water_stock_allows_emergency_drinking() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.hydration = config.max_hydration * config.settlement_water_emergency_hydration_ratio
    settlement = world.create_settlement(entity.pos)
    settlement.stored_water = 5
    world.stored_water = 5

    result = world.apply_action(entity, ActionProposal(ActionType.DRINK))

    assert result.success
    assert result.reason == "drank_settlement"
    assert settlement.stored_water == 4
    assert world.stored_water == 4


def test_exposure_applies_outside_shelter_after_grace() -> None:
    config = SimulationConfig(
        width=12,
        height=12,
        initial_settlements=0,
        shelter_grace_ticks=0,
        exposure_energy_cost=1.0,
        exposure_thirst_cost=1.0,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.genome = [Instruction("NOOP")]
    vm = GenomeVM(config, policy_by_name("balanced"))
    start_energy = entity.energy
    start_hydration = entity.hydration

    world.step([entity], vm)

    assert entity.stats.exposed_ticks == 1
    assert entity.stats.sheltered_ticks == 0
    assert entity.energy <= start_energy - config.metabolism_cost - config.exposure_energy_cost
    assert entity.hydration <= start_hydration - config.thirst_cost - config.exposure_thirst_cost


def test_stocked_shelter_prevents_exposure() -> None:
    config = SimulationConfig(
        width=12,
        height=12,
        initial_settlements=0,
        shelter_grace_ticks=0,
        exposure_energy_cost=1.0,
        exposure_thirst_cost=1.0,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.genome = [Instruction("NOOP")]
    settlement = world.create_settlement(entity.pos)
    settlement.stored_food = config.shelter_stock_target // 2
    settlement.stored_water = config.shelter_stock_target - settlement.stored_food
    vm = GenomeVM(config, policy_by_name("balanced"))
    start_energy = entity.energy

    world.step([entity], vm)

    assert entity.stats.sheltered_ticks == 1
    assert entity.stats.exposed_ticks == 0
    assert abs(entity.energy - (start_energy - config.metabolism_cost)) < 1e-9


def test_low_stock_shelter_only_partially_protects() -> None:
    config = SimulationConfig(
        width=12,
        height=12,
        initial_settlements=0,
        shelter_grace_ticks=0,
        shelter_min_quality=0.25,
        shelter_exposure_multiplier=0.25,
        exposure_energy_cost=1.0,
        exposure_thirst_cost=1.0,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.genome = [Instruction("NOOP")]
    world.create_settlement(entity.pos)
    vm = GenomeVM(config, policy_by_name("balanced"))
    start_energy = entity.energy

    world.step([entity], vm)

    assert entity.stats.sheltered_ticks == 1
    assert entity.stats.exposed_ticks == 1
    expected_energy = start_energy - config.metabolism_cost - config.exposure_energy_cost * 0.75 * config.shelter_exposure_multiplier
    assert abs(entity.energy - expected_energy) < 1e-9


def test_stocked_shelter_quality_fades_without_visits() -> None:
    config = SimulationConfig(
        width=12,
        height=12,
        initial_settlements=0,
        settlement_visit_grace_ticks=10,
        shelter_min_quality=0.10,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos)
    settlement.stored_food = config.shelter_stock_target // 2
    settlement.stored_water = config.shelter_stock_target - settlement.stored_food

    world.tick = 0
    fresh_quality = world.average_shelter_quality()
    world.tick = 5
    fading_quality = world.average_shelter_quality()
    world.tick = 10
    stale_quality = world.average_shelter_quality()

    assert fresh_quality == 1.0
    assert config.shelter_min_quality < fading_quality < fresh_quality
    assert stale_quality == config.shelter_min_quality


def test_settlement_stay_pressure_costs_energy_after_grace() -> None:
    config = SimulationConfig(
        width=12,
        height=12,
        initial_settlements=0,
        metabolism_cost=0.0,
        thirst_cost=0.0,
        settlement_stay_grace_ticks=1,
        settlement_stay_energy_cost=1.0,
        settlement_stay_max_multiplier=1.0,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.genome = [Instruction("NOOP")]
    world.create_settlement(entity.pos)
    vm = GenomeVM(config, policy_by_name("balanced"))

    world.step([entity], vm)
    after_first = entity.energy
    world.step([entity], vm)

    assert after_first == 20.0
    assert entity.energy == 19.0


def test_settlement_camping_does_not_refresh_visit_timer() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, settlement_upkeep_ticks=100, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.genome = [Instruction("NOOP")]
    settlement = world.create_settlement(entity.pos, level=1)
    vm = GenomeVM(config, policy_by_name("balanced"))

    world.step([entity], vm)
    first_visit = settlement.last_visit_tick
    world.step([entity], vm)

    assert first_visit == 1
    assert settlement.last_visit_tick == first_visit
    assert settlement.visits == 1


def test_drop_refreshes_settlement_visit_timer() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=1)
    settlement.last_visit_tick = 0
    world.tick = 20
    entity.set_food(1)

    result = world.apply_action(entity, ActionProposal(ActionType.DROP))

    assert result.success
    assert settlement.last_visit_tick == world.tick


def test_deposit_of_missing_water_is_credited() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=1)
    settlement.stored_food = config.settlement_level2_food_cost + config.reproduction_food_cost
    settlement.stored_water = 0
    entity.set_water(1)

    result = world.apply_action(entity, ActionProposal(ActionType.DROP))

    assert result.success
    assert entity.stats.needed_deposits > 0.0
    assert entity.stats.water_need_deposits > 0.0
    assert entity.stats.mismatched_deposits == 0.0


def test_deposit_of_wrong_stock_is_penalized_when_water_is_missing() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=1)
    settlement.stored_food = config.settlement_level2_food_cost + config.reproduction_food_cost
    settlement.stored_water = 0
    entity.set_food(1)

    result = world.apply_action(entity, ActionProposal(ActionType.DROP))

    assert result.success
    assert entity.stats.mismatched_deposits > 0.0


def test_settlement_visit_records_missing_stock_need() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.genome = [Instruction("NOOP")]
    settlement = world.create_settlement(entity.pos, level=1)
    settlement.stored_food = 0
    settlement.stored_water = config.settlement_level2_water_cost + config.reproduction_water_cost
    vm = GenomeVM(config, policy_by_name("balanced"))

    world.step([entity], vm)

    need = entity.memory["settlement_need"]
    assert need["food"] > need["water"]
    assert entity.memory["settlement_need_ttl"] == config.settlement_need_memory_ticks


def test_signals_are_visible_beyond_marker_vision() -> None:
    config = SimulationConfig(width=12, height=12, initial_settlements=0, vision_radius=2, signal_radius_bonus=3, seed=1)
    world = World(config, Random(1))
    observer = make_entity(world)
    observer.pos = (2, 2)
    signaler = Entity(2, 6, 2, clone_genome(), dict(DEFAULT_WEIGHTS), energy=20.0, hydration=20.0)

    world.apply_action(signaler, ActionProposal(ActionType.SIGNAL, signal_channel=1))
    observation = world.observe(observer, [observer, signaler])

    assert observation.nearest_signals[1] == signaler.pos
    assert signaler.pos not in observation.nearest_markers.values()


def test_followed_signal_to_water_credits_water_discovery() -> None:
    world = World(SimulationConfig(width=12, height=12, initial_settlements=0, water_chance=0.0, water_source_count=0, seed=1), Random(1))
    sender = make_entity(world)
    sender.entity_id = 1
    sender.pos, follower_pos, water_pos = next(
        ((x, y), (x - 1, y), (x + 1, y))
        for y, row in enumerate(world.grid)
        for x, tile in enumerate(row)
        if tile.walkable
        and world.in_bounds((x - 1, y))
        and world.in_bounds((x + 1, y))
        and world.tile((x - 1, y)).walkable
        and world.tile((x + 1, y)).walkable
    )
    set_water_source(world, water_pos, capacity=3)
    follower = Entity(2, follower_pos[0], follower_pos[1], clone_genome(), dict(DEFAULT_WEIGHTS), energy=20.0, hydration=20.0)
    world._active_entities = {sender.entity_id: sender, follower.entity_id: follower}

    world.apply_action(sender, ActionProposal(ActionType.SIGNAL, signal_channel=2))
    followed = world.apply_action(follower, ActionProposal(ActionType.MOVE_TOWARD_SIGNAL, target=sender.pos, signal_channel=2))

    assert followed.success
    assert follower.stats.signal_successes == 1
    assert follower.stats.water_signal_successes == 1
    assert sender.stats.signal_teaches == 1
    assert sender.stats.water_signal_teaches == 1
    assert follower.memory["signal_model"][2]["hydration"] > 0.0


def test_found_settlement_requires_food_and_water() -> None:
    world = World(SimulationConfig(width=12, height=12, initial_settlements=0, water_chance=0.0, water_source_count=0, seed=1), Random(1))
    entity = make_entity(world)
    entity.age = world.config.found_settlement_min_age
    set_water_source(world, adjacent_pos(world, entity.pos))

    missing = world.apply_action(entity, ActionProposal(ActionType.FOUND_SETTLEMENT))
    entity.set_food(world.config.found_settlement_food_cost)
    entity.set_water(world.config.found_settlement_water_cost)
    founded = world.apply_action(entity, ActionProposal(ActionType.FOUND_SETTLEMENT))

    assert not missing.success
    assert founded.success
    assert len(world.settlements) == 1
    assert entity.food == 0
    assert entity.water == 0
    assert world.settlements[0].stored_food == world.config.found_settlement_food_cost
    assert world.settlements[0].stored_water == world.config.found_settlement_water_cost


def test_moving_into_storage_radius_records_settlement_entry() -> None:
    config = SimulationConfig(width=14, height=14, initial_settlements=0, seed=1)
    world = World(config, Random(1))
    settlement = world.create_settlement((5, 5), level=1)
    entity = Entity(1, 8, 5, clone_genome(), dict(DEFAULT_WEIGHTS), energy=20.0, hydration=20.0)
    world.tile(entity.pos).terrain = TERRAIN_GRASS
    world.tile((7, 5)).terrain = TERRAIN_GRASS
    world.tick = 7

    result = world.apply_action(entity, ActionProposal(ActionType.MOVE_TOWARD_MARKER, target=settlement.pos, marker_id=MARKER_SETTLEMENT))

    assert result.success
    assert entity.pos == (7, 5)
    assert settlement.last_entry_tick == 7
    assert settlement.last_visit_tick == 7


def test_settlement_upgrades_and_creates_farm_from_stock() -> None:
    config = SimulationConfig(
        width=14,
        height=14,
        initial_settlements=0,
        settlement_level1_food_cost=2,
        settlement_level1_water_cost=2,
        farm_food_cost=1,
        farm_water_cost=1,
        reproduction_food_cost=0,
        reproduction_water_cost=0,
        settlement_water_reserve=0,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos)
    settlement.stored_food = 3
    settlement.stored_water = 3
    world.stored_food = 3
    world.stored_water = 3

    world._develop_settlements()

    assert settlement.level == 1
    assert world.farm_count(settlement) == 1
    assert any(tile.terrain == TERRAIN_FARM for row in world.grid for tile in row)
    assert settlement.stored_food == 0
    assert settlement.stored_water == 0


def test_farm_creation_preserves_reproduction_reserve() -> None:
    config = SimulationConfig(
        width=14,
        height=14,
        initial_settlements=0,
        farm_food_cost=1,
        farm_water_cost=1,
        reproduction_food_cost=2,
        reproduction_water_cost=2,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=1)
    settlement.stored_food = 2
    settlement.stored_water = 2
    world.stored_food = 2
    world.stored_water = 2

    world._maybe_create_farm(settlement)

    assert world.farm_count(settlement) == 0
    assert settlement.stored_food == 2
    assert settlement.stored_water == 2


def test_farm_creation_preserves_water_reserve() -> None:
    config = SimulationConfig(
        width=14,
        height=14,
        initial_settlements=0,
        farm_food_cost=1,
        farm_water_cost=1,
        reproduction_food_cost=0,
        reproduction_water_cost=0,
        settlement_water_reserve=4,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=1)
    settlement.stored_food = 5
    settlement.stored_water = 4
    world.stored_food = settlement.stored_food
    world.stored_water = settlement.stored_water

    world._maybe_create_farm(settlement)

    assert world.farm_count(settlement) == 0
    assert settlement.stored_water == 4
    assert world.stored_water == 4


def test_storage_visit_records_settlement_marker_memory() -> None:
    config = SimulationConfig(width=14, height=14, initial_settlements=0, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    world.create_settlement(entity.pos, level=1)
    entity.genome = [Instruction("NOOP")]
    vm = GenomeVM(config, policy_by_name("balanced"))

    world.step([entity], vm)

    assert entity.memory[f"marker:{MARKER_SETTLEMENT}"] == {"pos": entity.pos, "age": entity.age}


def test_settlement_upgrades_to_level3_after_many_births_and_stock() -> None:
    config = SimulationConfig(
        width=14,
        height=14,
        initial_settlements=0,
        settlement_level3_food_cost=30,
        settlement_level3_water_cost=25,
        settlement_level3_births=30,
        settlement_water_reserve=0,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=2)
    settlement.births = config.settlement_level3_births
    settlement.stored_food = config.settlement_level3_food_cost
    settlement.stored_water = config.settlement_level3_water_cost
    world.stored_food = settlement.stored_food
    world.stored_water = settlement.stored_water

    world._maybe_upgrade_settlement(settlement)

    assert settlement.level == 3
    assert settlement.stored_food == 0
    assert settlement.stored_water == 0
    assert world.stored_food == 0
    assert world.stored_water == 0


def test_farms_regenerate_food_without_spending_reserved_water() -> None:
    config = SimulationConfig(
        width=14,
        height=14,
        initial_settlements=0,
        food_regen_chance=1.0,
        food_regen_rows_per_tick=14,
        settlement_water_reserve=4,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=1)
    settlement.stored_water = config.settlement_water_reserve
    world.stored_water = settlement.stored_water
    farm_pos = next(
        (x, y)
        for y, row in enumerate(world.grid)
        for x, tile in enumerate(row)
        if tile.walkable and not tile.storage and tile.terrain != TERRAIN_WATER
    )
    farm = world.tile(farm_pos)
    farm.terrain = TERRAIN_FARM
    farm.farm_owner_id = settlement.settlement_id
    farm.food = 0

    world._regenerate_food()

    assert farm.food > 0
    assert settlement.stored_water == config.settlement_water_reserve
    assert world.stored_water == config.settlement_water_reserve


def test_farm_maintenance_preserves_water_reserve() -> None:
    config = SimulationConfig(width=14, height=14, initial_settlements=0, farm_maintenance_ticks=1, settlement_water_reserve=4, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=1)
    settlement.stored_water = 5
    world.stored_water = 5
    farm_positions = [
        (x, y)
        for y, row in enumerate(world.grid)
        for x, tile in enumerate(row)
        if tile.walkable and not tile.storage and tile.terrain != TERRAIN_WATER
    ][:3]
    for pos in farm_positions:
        farm = world.tile(pos)
        farm.terrain = TERRAIN_FARM
        farm.farm_owner_id = settlement.settlement_id
    world.tick = 1

    world._maintain_farms(settlement)

    assert settlement.stored_water == config.settlement_water_reserve
    assert world.stored_water == config.settlement_water_reserve


def test_settlement_degrades_without_upkeep_stock() -> None:
    config = SimulationConfig(width=14, height=14, initial_settlements=0, settlement_upkeep_ticks=1, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=1)
    world.tick = 2
    settlement.last_visit_tick = world.tick

    world._develop_settlements()

    assert settlement.level == 0
    assert world.settlement_degrades == 1
    assert len(world.settlements) == 1


def test_recent_resource_deposits_prevent_stock_short_degrade() -> None:
    config = SimulationConfig(width=14, height=14, initial_settlements=0, settlement_upkeep_ticks=10, seed=1)
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=2)
    settlement.stored_food = 0
    settlement.stored_water = 0
    settlement.last_visit_tick = 10
    settlement.last_upkeep_tick = 0
    settlement.last_food_deposit_tick = 5
    settlement.last_water_deposit_tick = 5
    world.tick = 10

    world._apply_settlement_upkeep(settlement)

    assert settlement.level == 2
    assert world.settlement_degrades == 0


def test_upkeep_uses_same_tick_visits_and_deposits() -> None:
    config = SimulationConfig(
        width=14,
        height=14,
        initial_settlements=0,
        settlement_upkeep_ticks=1,
        settlement_visit_grace_ticks=0,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    entity.genome = [Instruction("DROP")]
    entity.set_food(config.settlement_upkeep_food + config.settlement_upkeep_food_per_level)
    entity.set_water(config.settlement_upkeep_water + config.settlement_upkeep_water_per_level)
    settlement = world.create_settlement(entity.pos, level=1)
    settlement.last_visit_tick = -10
    settlement.last_upkeep_tick = 0
    vm = GenomeVM(config, policy_by_name("balanced"))

    world.step([entity], vm)

    assert settlement in world.settlements
    assert settlement.level == 1
    assert settlement.last_visit_tick == world.tick
    assert world.settlement_degrades == 0
    assert world.settlements_abandoned == 0
    assert settlement.stored_food == 0
    assert settlement.stored_water == 0


def test_abandoned_camp_disappears() -> None:
    config = SimulationConfig(
        width=14,
        height=14,
        initial_settlements=0,
        settlement_upkeep_ticks=1,
        settlement_visit_grace_ticks=0,
        seed=1,
    )
    world = World(config, Random(1))
    entity = make_entity(world)
    settlement = world.create_settlement(entity.pos, level=0)
    world.tick = 2

    world._develop_settlements()

    assert settlement not in world.settlements
    assert len(world.settlements) == 0
    assert world.settlements_abandoned == 1
    assert not world.tile(entity.pos).storage
