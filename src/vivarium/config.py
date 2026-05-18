from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SimulationConfig:
    width: int = 80
    height: int = 50
    seed: int | None = None
    population_size: int = 40
    round_ticks: int = 2400

    vision_radius: int = 8
    storage_radius: int = 2
    signal_ttl: int = 140
    signal_radius_bonus: int = 12
    signal_channel_count: int = 6
    marker_count: int = 6
    learning_credit_ticks: int = 80
    marker_memory_ticks: int = 360
    signal_memory_ticks: int = 360
    settlement_need_memory_ticks: int = 900
    association_learning_rate: float = 0.25

    max_energy: float = 40.0
    start_energy: float = 34.0
    max_hydration: float = 45.0
    start_hydration: float = 34.0
    metabolism_cost: float = 0.03
    thirst_cost: float = 0.022
    dehydration_energy_cost: float = 0.12
    move_cost: float = 0.10
    gather_cost: float = 0.15
    gather_water_cost: float = 0.12
    drop_cost: float = 0.08
    drink_cost: float = 0.03
    signal_cost: float = 0.10
    rest_cost: float = 0.02
    food_energy: float = 14.0
    dehydrated_food_energy_multiplier: float = 0.0
    sheltered_rest_multiplier: float = 1.15
    unsheltered_rest_multiplier: float = 0.50
    unsheltered_rest_energy_cap_ratio: float = 0.55
    exposed_rest_min_multiplier: float = 0.015
    water_hydration: float = 18.0
    inventory_capacity: int = 3
    water_capacity: int = 4

    max_food_per_tile: int = 3
    food_regen_chance: float = 0.0016
    food_regen_rows_per_tick: int = 4
    food_cluster_count: int = 9
    food_cluster_radius: int = 5
    food_cluster_chance: float = 0.45
    water_chance: float = 0.015
    water_source_count: int = 6
    water_source_radius: int = 4
    shallow_water_capacity: int = 5
    water_source_capacity: int = 64
    water_regen_chance: float = 0.0025
    shallow_water_regen: bool = False
    isolated_water_regen_multiplier: float = 0.0
    connected_water_regen_neighbor_bonus: float = 0.75
    forest_chance: float = 0.18
    initial_food_chance: float = 0.075

    initial_settlements: int = 1
    max_settlements: int = 4
    settlement_min_distance: int = 12
    settlement_water_radius: int = 5
    found_settlement_cost: float = 1.8
    found_settlement_food_cost: int = 1
    found_settlement_water_cost: int = 1
    found_settlement_min_age: int = 220
    found_settlement_min_energy: float = 10.0
    settlement_food_radius: int = 5
    settlement_food_regen_multiplier: float = 2.6
    shelter_radius: int = 2
    shelter_radius_per_level: int = 1
    settlement_level_rest_bonus: float = 0.12
    shelter_min_quality: float = 0.10
    shelter_exposure_multiplier: float = 0.25
    shelter_stock_target: int = 8
    shelter_stock_target_per_level: int = 6
    shelter_grace_ticks: int = 120
    settlement_stay_grace_ticks: int = 180
    settlement_stay_energy_cost: float = 0.018
    settlement_stay_max_multiplier: float = 3.0
    exposure_energy_cost: float = 0.03
    exposure_thirst_cost: float = 0.02
    exposure_ramp_ticks: int = 480
    exposure_max_multiplier: float = 4.0

    settlement_level1_food_cost: int = 4
    settlement_level1_water_cost: int = 3
    settlement_level2_food_cost: int = 24
    settlement_level2_water_cost: int = 18
    settlement_level2_births: int = 8
    settlement_level3_food_cost: int = 48
    settlement_level3_water_cost: int = 48
    settlement_level3_births: int = 30
    settlement_upkeep_ticks: int = 600
    settlement_visit_grace_ticks: int = 420
    settlement_upkeep_food: int = 1
    settlement_upkeep_water: int = 1
    settlement_upkeep_food_per_level: int = 0
    settlement_upkeep_water_per_level: int = 1
    settlement_food_reserve: int = 4
    settlement_water_reserve: int = 8
    settlement_food_emergency_energy_ratio: float = 0.35
    settlement_water_emergency_hydration_ratio: float = 0.45
    settlement_water_capacity: int = 48
    settlement_water_capacity_per_level: int = 24
    farms_per_level: int = 3
    farm_food_cost: int = 1
    farm_water_cost: int = 1
    farm_irrigation_water_cost: int = 1
    farm_food_regen_multiplier: float = 7.0
    farm_maintenance_ticks: int = 240
    wild_food_min_multiplier: float = 0.25

    population_cap: int = 120
    reproduction_food_cost: int = 2
    reproduction_water_cost: int = 2
    reproduction_energy_cost: float = 4.0
    reproduction_min_age: int = 180
    reproduction_cooldown_ticks: int = 300
    settlement_birth_cooldown_ticks: int = 120
    settlement_birth_min_cooldown_ticks: int = 60
    settlement_birth_level_cooldown_bonus: float = 0.35
    settlement_birth_resident_cooldown_bonus: float = 0.10
    settlement_birth_resident_bonus_cap: float = 0.80
    settlement_birth_entry_window_ticks: int = 120
    reproduction_min_settlement_agents: int = 2
    reproduction_chance: float = 0.06

    max_instructions_per_tick: int = 16
    max_genome_length: int = 48
    mutation_sigma: float = 0.35
    instruction_mutation_chance: float = 0.14
    elite_fraction: float = 0.25
    elite_carryover_fraction: float = 0.10
    seed_agent_fraction: float = 0.20
    resume_seed_agent_fraction: float = 0.75
    archive_replay_fraction: float = 0.10
    behavior_elite_fraction: float = 0.45
    archive_elite_count: int = 8
    initial_genome_min_length: int = 4
    initial_genome_max_length: int = 14
    initial_weight_sigma: float = 1.0
    random_injection_fraction: float = 0.05
    bootstrap_fitness: bool = True
    bootstrap_fitness_cap: float = 6.0
    survival_chain_chance: float = 0.14
    settlement_chain_chance: float = 0.12
    signal_chain_chance: float = 0.05
    farm_chain_chance: float = 0.04
    founding_chain_chance: float = 0.07


@dataclass(frozen=True)
class PlayerPolicy:
    name: str
    reward_weights: dict[str, float] = field(default_factory=dict)
    action_bias: dict[str, float] = field(default_factory=dict)


POLICIES: dict[str, PlayerPolicy] = {
    "balanced": PlayerPolicy(
        name="balanced",
        reward_weights={
            "survival": 1.0,
            "resource": 1.0,
            "storage": 1.0,
            "water": 1.0,
            "settlement": 1.0,
            "cooperation": 0.50,
            "exploration": 0.45,
        },
        action_bias={},
    ),
    "survival": PlayerPolicy(
        name="survival",
        reward_weights={
            "survival": 1.7,
            "resource": 1.2,
            "storage": 0.8,
            "water": 1.3,
            "settlement": 0.8,
            "cooperation": 0.2,
            "exploration": 0.2,
        },
        action_bias={"GATHER": 0.3, "REST": 0.4, "DRINK": 0.35, "MOVE_TOWARD_MARKER": 0.25},
    ),
    "storage": PlayerPolicy(
        name="storage",
        reward_weights={
            "survival": 0.8,
            "resource": 1.0,
            "storage": 1.9,
            "water": 1.0,
            "settlement": 1.6,
            "cooperation": 0.4,
            "exploration": 0.2,
        },
        action_bias={"DROP": 0.45, "FOUND_SETTLEMENT": 0.25, "MOVE_TOWARD_MARKER": 0.35},
    ),
    "cooperation": PlayerPolicy(
        name="cooperation",
        reward_weights={
            "survival": 0.9,
            "resource": 0.8,
            "storage": 1.1,
            "water": 0.9,
            "settlement": 1.2,
            "cooperation": 1.8,
            "exploration": 0.25,
        },
        action_bias={"SIGNAL": 0.75, "MOVE_TOWARD_SIGNAL": 0.45, "DROP": 0.2, "MOVE_TOWARD_MARKER": 0.2},
    ),
    "exploration": PlayerPolicy(
        name="exploration",
        reward_weights={
            "survival": 0.8,
            "resource": 0.8,
            "storage": 0.6,
            "water": 0.8,
            "settlement": 0.5,
            "cooperation": 0.2,
            "exploration": 1.8,
        },
        action_bias={"MOVE_RANDOM": 0.45, "MOVE_TOWARD_MARKER": 0.15},
    ),
}


def policy_by_name(name: str) -> PlayerPolicy:
    try:
        return POLICIES[name]
    except KeyError as exc:
        known = ", ".join(sorted(POLICIES))
        raise ValueError(f"Unknown policy '{name}'. Known policies: {known}") from exc
