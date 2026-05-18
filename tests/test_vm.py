from __future__ import annotations

from vivarium.actions import ActionType
from vivarium.config import SimulationConfig, policy_by_name
from vivarium.entity import Entity
from vivarium.genome import BASE_GENOME, Instruction
from vivarium.markers import MARKER_SETTLEMENT
from vivarium.observation import Observation
from vivarium.vm import GenomeVM
from vivarium.weights import DEFAULT_WEIGHTS


def make_observation(**overrides: object) -> Observation:
    values = {
        "position": (5, 5),
        "energy_ratio": 0.8,
        "food_on_tile": 0,
        "nearest_food": None,
        "nearest_storage": None,
        "at_storage": False,
        "nearby_entities": 0,
        "signal_strength": 0,
        "hydration_ratio": 0.8,
        "nearest_water": None,
        "near_water": False,
        "nearest_settlement": None,
        "at_settlement": False,
    }
    values.update(overrides)
    return Observation(**values)  # type: ignore[arg-type]


def make_entity(genome: list[Instruction]) -> Entity:
    return Entity(1, 5, 5, genome, dict(DEFAULT_WEIGHTS), energy=24.0, hydration=34.0)


def test_vm_avoids_found_settlement_before_requirements() -> None:
    config = SimulationConfig(seed=1)
    entity = make_entity([Instruction("FOUND_SETTLEMENT"), Instruction("MOVE_RANDOM")])
    entity.age = config.found_settlement_min_age - 1
    entity.set_food(config.found_settlement_food_cost)
    entity.set_water(config.found_settlement_water_cost)
    observation = make_observation(nearest_food=(6, 5), nearest_water=(4, 5), near_water=True)
    vm = GenomeVM(config, policy_by_name("balanced"))

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.MOVE_RANDOM


def test_vm_only_prefers_drop_at_settlement_with_inventory() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))

    entity = make_entity([Instruction("DROP"), Instruction("MOVE_RANDOM")])
    entity.set_food(1)
    entity.set_water(1)

    away = vm.decide(entity, make_observation())
    assert away.action_type == ActionType.MOVE_RANDOM

    entity.pc = 0
    at_settlement = vm.decide(entity, make_observation(at_storage=True, at_settlement=True, nearest_storage=(5, 5)))
    assert at_settlement.action_type == ActionType.DROP


def test_vm_carries_food_toward_known_marker_before_eating() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("REST"), Instruction("MOVE_TOWARD_MARKER", (MARKER_SETTLEMENT,))])
    entity.set_food(1)
    observation = make_observation(
        energy_ratio=0.8,
        nearest_markers={MARKER_SETTLEMENT: (6, 5)},
    )

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.MOVE_TOWARD_MARKER


def test_vm_carries_water_toward_known_marker_before_drinking_when_stable() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("DRINK"), Instruction("MOVE_TOWARD_MARKER", (MARKER_SETTLEMENT,))])
    entity.set_water(2)
    observation = make_observation(
        hydration_ratio=0.7,
        nearest_markers={MARKER_SETTLEMENT: (6, 5)},
    )

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.MOVE_TOWARD_MARKER


def test_vm_drinks_carried_water_when_hydration_is_risky() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("DRINK"), Instruction("MOVE_TOWARD_MARKER", (MARKER_SETTLEMENT,))])
    entity.set_water(2)
    observation = make_observation(
        hydration_ratio=0.25,
        nearest_markers={MARKER_SETTLEMENT: (6, 5)},
    )

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.DRINK


def test_vm_missing_food_memory_pushes_food_gathering() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("GATHER"), Instruction("GATHER_WATER")])
    entity.memory["settlement_need"] = {"food": 1.0, "water": 0.0}
    entity.memory["settlement_need_ttl"] = 10
    observation = make_observation(
        energy_ratio=0.9,
        hydration_ratio=0.4,
        food_on_tile=1,
        nearest_water=(5, 4),
        near_water=True,
    )

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.GATHER


def test_vm_missing_water_memory_pushes_water_gathering() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("GATHER"), Instruction("GATHER_WATER")])
    entity.memory["settlement_need"] = {"food": 0.0, "water": 1.0}
    entity.memory["settlement_need_ttl"] = 10
    observation = make_observation(
        energy_ratio=0.4,
        hydration_ratio=0.9,
        food_on_tile=1,
        nearest_water=(5, 4),
        near_water=True,
    )

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.GATHER_WATER


def test_vm_marker_memory_expires_before_signal_memory() -> None:
    config = SimulationConfig(seed=1, marker_memory_ticks=2, signal_memory_ticks=10)
    vm = GenomeVM(config, policy_by_name("balanced"))

    marker_entity = make_entity([Instruction("MOVE_TOWARD_MARKER", (MARKER_SETTLEMENT,)), Instruction("MOVE_RANDOM")])
    marker_entity.age = 5
    marker_entity.memory[f"marker:{MARKER_SETTLEMENT}"] = {"pos": (6, 5), "age": 0}
    marker_proposal = vm.decide(marker_entity, make_observation())

    signal_entity = make_entity([Instruction("MOVE_TOWARD_SIGNAL", (0,)), Instruction("MOVE_RANDOM")])
    signal_entity.age = 5
    signal_entity.memory["signal:0"] = {"pos": (6, 5), "age": 0}
    signal_proposal = vm.decide(signal_entity, make_observation())

    assert marker_proposal.action_type == ActionType.MOVE_RANDOM
    assert signal_proposal.action_type == ActionType.MOVE_TOWARD_SIGNAL


def test_vm_uses_home_memory_for_settlement_marker_return() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("MOVE_TOWARD_MARKER", (MARKER_SETTLEMENT,)), Instruction("MOVE_RANDOM")])
    entity.memory["storage"] = (6, 5)
    entity.set_food(1)

    proposal = vm.decide(entity, make_observation())

    assert proposal.action_type == ActionType.MOVE_TOWARD_MARKER
    assert proposal.target == (6, 5)


def test_vm_avoids_signal_spam_in_crowded_low_need_settlement() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("SIGNAL", (0,)), Instruction("MOVE_RANDOM")])
    entity.weights["action:SIGNAL"] = 2.0
    entity.weights["signal"] = 2.0
    observation = make_observation(
        at_storage=True,
        at_settlement=True,
        nearest_storage=(5, 5),
        nearby_entities=12,
        settlement_food=20,
        settlement_water=20,
    )

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.MOVE_RANDOM


def test_vm_signals_sparse_resource_context() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("SIGNAL", (0,)), Instruction("MOVE_RANDOM")])
    observation = make_observation(food_on_tile=1, nearest_food=(5, 5), nearby_entities=0)

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.SIGNAL


def test_vm_avoids_resource_signal_without_need_after_settlement_known() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("SIGNAL", (0,)), Instruction("MOVE_RANDOM")])
    entity.memory["storage"] = (4, 5)
    observation = make_observation(food_on_tile=1, nearest_food=(5, 5), nearby_entities=0)

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.MOVE_RANDOM


def test_vm_signals_water_when_settlement_needs_water() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("SIGNAL", (0,)), Instruction("MOVE_RANDOM")])
    entity.memory["storage"] = (4, 5)
    entity.memory["settlement_need"] = {"food": 0.0, "water": 1.0}
    entity.memory["settlement_need_ttl"] = 10
    observation = make_observation(nearest_water=(5, 4), near_water=True, nearby_entities=0)

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.SIGNAL


def test_vm_avoids_crowded_unknown_signal_pileup() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("MOVE_TOWARD_SIGNAL", (0,)), Instruction("MOVE_RANDOM")])
    observation = make_observation(
        nearest_signals={0: (6, 5)},
        signal_strengths={0: config.signal_ttl},
        nearby_entities=12,
    )

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.MOVE_RANDOM


def test_vm_sense_marker_stores_age_limited_memory() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("SENSE_MARKER", (MARKER_SETTLEMENT,)), Instruction("MOVE_TOWARD_MARKER", (MARKER_SETTLEMENT,))])
    entity.age = 7
    observation = make_observation(nearest_markers={MARKER_SETTLEMENT: (6, 5)})

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.MOVE_TOWARD_MARKER
    assert entity.memory[f"marker:{MARKER_SETTLEMENT}"] == {"pos": (6, 5), "age": 7}


def test_vm_preserves_settlement_food_when_not_hungry() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("REST"), Instruction("MOVE_RANDOM")])
    observation = make_observation(
        energy_ratio=0.8,
        at_storage=True,
        at_settlement=True,
        settlement_food=4,
        nearest_storage=(5, 5),
    )

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.MOVE_RANDOM


def test_vm_avoids_water_only_drop_when_storage_is_full() -> None:
    config = SimulationConfig(seed=1, settlement_water_capacity=5)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("DROP"), Instruction("MOVE_RANDOM")])
    entity.set_water(2)
    observation = make_observation(
        at_storage=True,
        at_settlement=True,
        nearest_storage=(5, 5),
        settlement_water=5,
    )

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.MOVE_RANDOM


def test_vm_prefers_known_settlement_over_founding_new_camp() -> None:
    config = SimulationConfig(seed=1)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("FOUND_SETTLEMENT"), Instruction("MOVE_TOWARD_MARKER", (MARKER_SETTLEMENT,))])
    entity.age = config.found_settlement_min_age
    entity.energy = config.found_settlement_min_energy + 5.0
    entity.set_food(config.found_settlement_food_cost)
    entity.set_water(config.found_settlement_water_cost)
    entity.memory[f"marker:{MARKER_SETTLEMENT}"] = (4, 5)
    observation = make_observation(nearest_water=(5, 4), near_water=True)

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.MOVE_TOWARD_MARKER


def test_vm_founding_ready_agent_scouts_instead_of_returning_home() -> None:
    config = SimulationConfig(seed=1, settlement_min_distance=12)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("MOVE_TOWARD_MARKER", (MARKER_SETTLEMENT,)), Instruction("MOVE_RANDOM")])
    entity.age = config.found_settlement_min_age
    entity.energy = config.found_settlement_min_energy + 5.0
    entity.set_food(config.found_settlement_food_cost)
    entity.set_water(config.found_settlement_water_cost)
    entity.memory["storage"] = (4, 5)

    proposal = vm.decide(entity, make_observation(position=(5, 5)))

    assert proposal.action_type == ActionType.MOVE_RANDOM


def test_vm_can_found_expansion_camp_far_from_known_storage() -> None:
    config = SimulationConfig(seed=1, settlement_min_distance=12)
    vm = GenomeVM(config, policy_by_name("balanced"))
    entity = make_entity([Instruction("FOUND_SETTLEMENT"), Instruction("MOVE_TOWARD_MARKER", (MARKER_SETTLEMENT,))])
    entity.age = config.found_settlement_min_age
    entity.energy = config.found_settlement_min_energy + 5.0
    entity.set_food(config.found_settlement_food_cost)
    entity.set_water(config.found_settlement_water_cost)
    entity.memory["storage"] = (0, 0)
    observation = make_observation(position=(20, 20), nearest_water=(20, 19), near_water=True)

    proposal = vm.decide(entity, observation)

    assert proposal.action_type == ActionType.FOUND_SETTLEMENT


def test_base_genome_is_minimal_fallback_only() -> None:
    ops = {instruction.op for instruction in BASE_GENOME}

    assert ops == {"MOVE_RANDOM", "NOOP"}
    assert "MOVE_TOWARD_SETTLEMENT" not in ops
    assert "MOVE_TOWARD_WATER" not in ops
    assert "MOVE_TOWARD_RESOURCE" not in ops
