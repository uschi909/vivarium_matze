from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from vivarium.config import SimulationConfig, policy_by_name
from vivarium.genome import Instruction
from vivarium.persistence import GenomeArchive
from vivarium.simulation import Simulation


def test_live_fitness_updates_before_round_end() -> None:
    simulation = Simulation(
        SimulationConfig(width=20, height=20, population_size=8, round_ticks=100, seed=1),
        policy_by_name("balanced"),
    )

    simulation.run_ticks(5)

    assert simulation.best_current_fitness() > 0.0


def test_simulation_resumes_after_latest_archived_round() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "agents.jsonl"
        path.write_text(
            json.dumps(
                {
                    "type": "agent",
                    "round": 9,
                    "entity_id": 1,
                    "fitness": 1.0,
                    "genome": [{"op": "NOOP", "args": []}],
                    "weights": {"hunger": 1.0},
                    "stats": {},
                }
            )
            + "\n",
            encoding="utf-8",
        )

        simulation = Simulation(
            SimulationConfig(width=20, height=20, population_size=4, seed=1),
            policy_by_name("balanced"),
            archive=GenomeArchive(path),
        )

        assert simulation.round_index == 10


def test_simulation_resume_starts_mostly_from_archive() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "agents.jsonl"
        record = {
            "type": "agent",
            "round": 1,
            "entity_id": 1,
            "fitness": 1.0,
            "genome": [{"op": "SIGNAL", "args": [3]}],
            "weights": {"hunger": 1.0},
            "stats": {},
        }
        path.write_text("".join(json.dumps(record | {"entity_id": index}) + "\n" for index in range(10)), encoding="utf-8")

        simulation = Simulation(
            SimulationConfig(width=20, height=20, population_size=10, resume_seed_agent_fraction=0.60, seed=1),
            policy_by_name("balanced"),
            archive=GenomeArchive(path),
        )

        assert sum(len(entity.genome) == 1 and entity.genome[0].op == "SIGNAL" for entity in simulation.entities) == 6


def test_discard_round_skips_metrics_archive_and_current_population() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "agents.jsonl"
        record = {
            "type": "agent",
            "round": 1,
            "entity_id": 1,
            "fitness": 1.0,
            "genome": [{"op": "NOOP", "args": []}],
            "weights": {"hunger": 1.0},
            "stats": {},
        }
        path.write_text("".join(json.dumps(record | {"entity_id": index}) + "\n" for index in range(4)), encoding="utf-8")

        simulation = Simulation(
            SimulationConfig(
                width=20,
                height=20,
                population_size=4,
                resume_seed_agent_fraction=1.0,
                elite_carryover_fraction=0.5,
                archive_replay_fraction=0.0,
                random_injection_fraction=0.0,
                seed=1,
            ),
            policy_by_name("balanced"),
            archive=GenomeArchive(path),
        )
        original_round = simulation.round_index
        original_archive = path.read_text(encoding="utf-8")
        simulation.run_ticks(3)
        simulation.entities[0].genome = [Instruction("FOUND_SETTLEMENT")]
        simulation.entities[0].stats.deposited = 1000
        simulation.entities[0].stats.deposited_water = 1000

        simulation.discard_round()

        assert simulation.round_index == original_round + 1
        assert simulation.history == []
        assert simulation.pending_metrics is None
        assert path.read_text(encoding="utf-8") == original_archive
        assert all([instruction.op for instruction in entity.genome] == ["NOOP"] for entity in simulation.entities)
        assert all(entity.age == 0 and entity.alive for entity in simulation.entities)


def test_settlement_reproduction_consumes_stock_and_adds_child() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=1,
        population_cap=2,
        initial_settlements=0,
        reproduction_food_cost=3,
        reproduction_water_cost=2,
        reproduction_energy_cost=4.0,
        reproduction_min_age=0,
        reproduction_cooldown_ticks=0,
        reproduction_min_settlement_agents=1,
        reproduction_chance=1.0,
        settlement_food_reserve=0,
        settlement_water_reserve=0,
        shelter_stock_target=0,
        shelter_stock_target_per_level=0,
        seed=1,
    )
    simulation = Simulation(config, policy_by_name("balanced"))
    parent = simulation.entities[0]
    parent.age = 10
    parent.energy = 20.0
    settlement = simulation.world.create_settlement(parent.pos)
    settlement.level = 1
    settlement.last_entry_tick = simulation.world.tick
    settlement.stored_food = config.reproduction_food_cost
    settlement.stored_water = config.reproduction_water_cost
    simulation.world.stored_food = config.reproduction_food_cost
    simulation.world.stored_water = config.reproduction_water_cost

    simulation.reproduce_at_settlements()

    assert len(simulation.entities) == 2
    child = simulation.entities[1]
    assert child.parent_id == parent.entity_id
    assert child.pos == settlement.pos
    assert settlement.stored_food == 0
    assert settlement.stored_water == config.reproduction_water_cost
    assert simulation.world.stored_food == 0
    assert simulation.world.stored_water == config.reproduction_water_cost
    assert simulation.world.births == 1
    assert settlement.births == 1
    assert parent.stats.offspring == 1
    assert parent.energy == 16.0
    assert simulation.finalize_round().births == 1


def test_reproduction_respects_population_cap() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=1,
        population_cap=1,
        initial_settlements=0,
        reproduction_min_age=0,
        reproduction_cooldown_ticks=0,
        reproduction_chance=1.0,
        seed=1,
    )
    simulation = Simulation(config, policy_by_name("balanced"))
    parent = simulation.entities[0]
    parent.age = 10
    parent.energy = 20.0
    settlement = simulation.world.create_settlement(parent.pos)
    settlement.level = 1
    settlement.last_entry_tick = simulation.world.tick
    settlement.stored_food = config.reproduction_food_cost
    settlement.stored_water = config.reproduction_water_cost
    simulation.world.stored_food = config.reproduction_food_cost
    simulation.world.stored_water = config.reproduction_water_cost

    simulation.reproduce_at_settlements()

    assert len(simulation.entities) == 1
    assert simulation.world.births == 0
    assert settlement.stored_food == config.reproduction_food_cost
    assert settlement.stored_water == config.reproduction_water_cost


def test_reproduction_requires_two_agents_in_settlement_radius() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=2,
        population_cap=3,
        initial_settlements=0,
        reproduction_min_age=0,
        reproduction_cooldown_ticks=0,
        settlement_birth_cooldown_ticks=0,
        reproduction_min_settlement_agents=2,
        reproduction_chance=1.0,
        settlement_food_reserve=0,
        settlement_water_reserve=0,
        shelter_stock_target=0,
        shelter_stock_target_per_level=0,
        seed=1,
    )
    simulation = Simulation(config, policy_by_name("balanced"))
    parent, neighbor = simulation.entities
    settlement = simulation.world.create_settlement(parent.pos, level=1)
    settlement.last_entry_tick = simulation.world.tick
    radius = config.shelter_radius + settlement.level * config.shelter_radius_per_level
    far_pos = next(
        (x, y)
        for y, row in enumerate(simulation.world.grid)
        for x, tile in enumerate(row)
        if tile.walkable and abs(x - settlement.x) + abs(y - settlement.y) > radius
    )
    near_pos = next(
        (x, y)
        for y, row in enumerate(simulation.world.grid)
        for x, tile in enumerate(row)
        if tile.walkable and (x, y) != settlement.pos and abs(x - settlement.x) + abs(y - settlement.y) <= radius
    )
    for entity in simulation.entities:
        entity.age = 10
        entity.energy = 20.0
    parent.pos = settlement.pos
    neighbor.pos = far_pos
    settlement.stored_food = config.reproduction_food_cost
    settlement.stored_water = config.reproduction_water_cost
    simulation.world.stored_food = settlement.stored_food
    simulation.world.stored_water = settlement.stored_water

    simulation.reproduce_at_settlements()

    assert simulation.world.births == 0
    assert len(simulation.entities) == 2

    neighbor.pos = near_pos
    simulation.reproduce_at_settlements()

    assert simulation.world.births == 1
    assert len(simulation.entities) == 3


def test_parent_can_reproduce_from_settlement_shelter_radius() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=2,
        population_cap=3,
        initial_settlements=0,
        reproduction_min_age=0,
        reproduction_cooldown_ticks=0,
        settlement_birth_cooldown_ticks=0,
        reproduction_min_settlement_agents=2,
        reproduction_chance=1.0,
        settlement_food_reserve=0,
        settlement_water_reserve=0,
        shelter_stock_target=0,
        shelter_stock_target_per_level=0,
        seed=1,
    )
    simulation = Simulation(config, policy_by_name("balanced"))
    settlement = simulation.world.create_settlement(simulation.entities[0].pos, level=1)
    settlement.last_entry_tick = simulation.world.tick
    radius = config.shelter_radius + settlement.level * config.shelter_radius_per_level
    near_pos = next(
        (x, y)
        for y, row in enumerate(simulation.world.grid)
        for x, tile in enumerate(row)
        if tile.walkable and (x, y) != settlement.pos and abs(x - settlement.x) + abs(y - settlement.y) <= radius
    )
    for entity in simulation.entities:
        entity.pos = near_pos
        entity.age = 10
        entity.energy = 20.0
    settlement.stored_food = config.reproduction_food_cost
    settlement.stored_water = config.reproduction_water_cost
    simulation.world.stored_food = settlement.stored_food
    simulation.world.stored_water = settlement.stored_water

    simulation.reproduce_at_settlements()

    assert simulation.world.births == 1
    assert len(simulation.entities) == 3
    assert simulation.entities[-1].pos == settlement.pos


def test_settlement_birth_cooldown_limits_birth_rate() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=2,
        population_cap=4,
        initial_settlements=0,
        reproduction_food_cost=2,
        reproduction_water_cost=2,
        reproduction_min_age=0,
        reproduction_cooldown_ticks=0,
        settlement_birth_cooldown_ticks=100,
        reproduction_chance=1.0,
        settlement_food_reserve=0,
        settlement_water_reserve=0,
        shelter_stock_target=0,
        shelter_stock_target_per_level=0,
        seed=1,
    )
    simulation = Simulation(config, policy_by_name("balanced"))
    settlement = simulation.world.create_settlement(simulation.entities[0].pos, level=1)
    settlement.last_entry_tick = simulation.world.tick
    for parent in simulation.entities:
        parent.pos = settlement.pos
        parent.age = 10
        parent.energy = 20.0
    settlement.stored_food = config.reproduction_food_cost * 3
    settlement.stored_water = config.reproduction_water_cost * 3
    simulation.world.stored_food = settlement.stored_food
    simulation.world.stored_water = settlement.stored_water

    simulation.reproduce_at_settlements()
    simulation.reproduce_at_settlements()

    assert simulation.world.births == 1
    assert len(simulation.entities) == 3
    assert settlement.last_birth_tick == simulation.world.tick
    assert settlement.stored_food == config.reproduction_food_cost * 2
    assert settlement.stored_water == config.reproduction_water_cost * 3

    simulation.world.tick = config.settlement_birth_cooldown_ticks
    simulation.reproduce_at_settlements()

    assert simulation.world.births == 2
    assert len(simulation.entities) == 4


def test_level_one_birth_cooldown_ignores_extra_residents() -> None:
    config = SimulationConfig(width=20, height=20, population_size=4, settlement_birth_cooldown_ticks=100, seed=1)
    simulation = Simulation(config, policy_by_name("balanced"))
    settlement = simulation.world.create_settlement(simulation.entities[0].pos, level=1)

    cooldown = simulation._settlement_birth_cooldown(settlement, resident_count=8)

    assert cooldown == config.settlement_birth_cooldown_ticks


def test_higher_level_city_residents_shorten_birth_cooldown() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=4,
        population_cap=5,
        initial_settlements=0,
        reproduction_min_age=0,
        reproduction_cooldown_ticks=0,
        settlement_birth_cooldown_ticks=100,
        settlement_birth_min_cooldown_ticks=40,
        reproduction_chance=1.0,
        settlement_food_reserve=0,
        settlement_water_reserve=0,
        shelter_stock_target=0,
        shelter_stock_target_per_level=0,
        seed=1,
    )
    simulation = Simulation(config, policy_by_name("balanced"))
    settlement = simulation.world.create_settlement(simulation.entities[0].pos, level=3)
    settlement.last_birth_tick = 0
    simulation.world.tick = 50
    settlement.last_entry_tick = simulation.world.tick
    radius = config.shelter_radius + settlement.level * config.shelter_radius_per_level
    near_pos = next(
        (x, y)
        for y, row in enumerate(simulation.world.grid)
        for x, tile in enumerate(row)
        if tile.walkable and abs(x - settlement.x) + abs(y - settlement.y) <= radius
    )
    for entity in simulation.entities:
        entity.pos = near_pos
        entity.age = 10
        entity.energy = 20.0
    settlement.stored_food = config.reproduction_food_cost
    settlement.stored_water = config.reproduction_water_cost
    simulation.world.stored_food = settlement.stored_food
    simulation.world.stored_water = settlement.stored_water

    simulation.reproduce_at_settlements()

    assert simulation.world.births == 1
    assert len(simulation.entities) == 5


def test_reproduction_requires_recent_settlement_entry() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=1,
        population_cap=2,
        initial_settlements=0,
        reproduction_min_age=0,
        reproduction_cooldown_ticks=0,
        reproduction_min_settlement_agents=1,
        reproduction_chance=1.0,
        settlement_food_reserve=0,
        settlement_water_reserve=0,
        shelter_stock_target=0,
        shelter_stock_target_per_level=0,
        seed=1,
    )
    simulation = Simulation(config, policy_by_name("balanced"))
    parent = simulation.entities[0]
    parent.age = 10
    parent.energy = 20.0
    settlement = simulation.world.create_settlement(parent.pos, level=1)
    settlement.stored_food = config.reproduction_food_cost
    settlement.stored_water = config.reproduction_water_cost
    simulation.world.stored_food = settlement.stored_food
    simulation.world.stored_water = settlement.stored_water

    simulation.reproduce_at_settlements()

    assert simulation.world.births == 0
    settlement.last_entry_tick = simulation.world.tick
    simulation.reproduce_at_settlements()

    assert simulation.world.births == 1


def test_reproduction_preserves_settlement_stock_floor() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=1,
        population_cap=2,
        initial_settlements=0,
        reproduction_min_age=0,
        reproduction_cooldown_ticks=0,
        reproduction_min_settlement_agents=1,
        reproduction_chance=1.0,
        seed=1,
    )
    simulation = Simulation(config, policy_by_name("balanced"))
    parent = simulation.entities[0]
    parent.age = 10
    parent.energy = 20.0
    settlement = simulation.world.create_settlement(parent.pos, level=1)
    settlement.last_entry_tick = simulation.world.tick
    settlement.stored_food = config.reproduction_food_cost
    settlement.stored_water = config.reproduction_water_cost
    simulation.world.stored_food = settlement.stored_food
    simulation.world.stored_water = settlement.stored_water

    simulation.reproduce_at_settlements()

    assert simulation.world.births == 0
    assert len(simulation.entities) == 1
    assert settlement.stored_food == config.reproduction_food_cost
    assert settlement.stored_water == config.reproduction_water_cost
