from __future__ import annotations

from random import Random

from vivarium.config import SimulationConfig, policy_by_name
from vivarium.evolution import EvolutionEngine
from vivarium.genome import Instruction
from vivarium.markers import MARKER_FARM, MARKER_FOOD, MARKER_SETTLEMENT, MARKER_WATER_ACCESS
from vivarium.world import World


def test_storage_policy_rewards_deposits() -> None:
    config = SimulationConfig(width=20, height=20, population_size=4, seed=1)
    rng = Random(1)
    policy = policy_by_name("storage")
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy, rng)
    population = evolution.initial_population(world)
    population[0].stats.deposited = 3

    assert evolution.fitness(population[0]) > evolution.fitness(population[1])


def test_exposed_survival_is_not_high_fitness() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    exposed = population[0]
    sheltered = population[1]
    exposed.age = 1000
    exposed.stats.exposed_ticks = 1000
    exposed.stats.consumed = 20
    exposed.stats.gathered = 20
    sheltered.age = 500
    sheltered.stats.sheltered_ticks = 500
    sheltered.stats.deposited = 3

    assert evolution.fitness(sheltered) > evolution.fitness(exposed)


def test_fresh_population_starts_with_random_short_genomes() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=8,
        seed=1,
        survival_chain_chance=1.0,
        settlement_chain_chance=0.0,
        signal_chain_chance=0.0,
        farm_chain_chance=0.0,
    )
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)

    population = evolution.initial_population(world)
    genomes = [tuple((instruction.op, instruction.args) for instruction in entity.genome) for entity in population]

    assert all(4 <= len(entity.genome) <= 14 for entity in population)
    assert all(any(instruction.op == "GATHER" for instruction in entity.genome) for entity in population)
    assert all(any(instruction.op == "REST" for instruction in entity.genome) for entity in population)
    assert all(any(instruction.op == "GATHER_WATER" for instruction in entity.genome) for entity in population)
    assert all(any(instruction.op == "DRINK" for instruction in entity.genome) for entity in population)
    assert all(any(instruction.op == "MOVE_TOWARD_MARKER" and instruction.args == (MARKER_FOOD,) for instruction in entity.genome) for entity in population)
    assert all(any(instruction.op == "MOVE_TOWARD_MARKER" and instruction.args == (MARKER_WATER_ACCESS,) for instruction in entity.genome) for entity in population)
    assert all("MOVE_TOWARD_SETTLEMENT" not in {instruction.op for instruction in entity.genome} for entity in population)
    assert all("MOVE_TOWARD_WATER" not in {instruction.op for instruction in entity.genome} for entity in population)
    assert all("MOVE_TOWARD_RESOURCE" not in {instruction.op for instruction in entity.genome} for entity in population)
    assert len(set(genomes)) > 1


def test_next_population_carries_behavior_elite_without_mutation() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=6,
        seed=1,
        elite_carryover_fraction=0.2,
        archive_replay_fraction=0.0,
        random_injection_fraction=0.0,
        instruction_mutation_chance=1.0,
        survival_chain_chance=0.0,
        settlement_chain_chance=0.0,
        signal_chain_chance=0.0,
        farm_chain_chance=0.0,
        founding_chain_chance=0.0,
    )
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    elite = population[0]
    elite.genome = [Instruction("SIGNAL", (4,)), Instruction("DROP")]
    elite.age = 1000
    elite.stats.deposited_water = 5

    next_world = World(config, rng)
    next_population = evolution.next_population(population, next_world)

    assert any(entity.parent_id == elite.entity_id and entity.genome == elite.genome for entity in next_population)


def test_initial_population_uses_resume_seed_fraction_exactly() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=10,
        seed=1,
        seed_agent_fraction=0.10,
        resume_seed_agent_fraction=0.60,
        survival_chain_chance=1.0,
    )
    rng = Random(1)
    world = World(config, rng)
    seed_genome = [Instruction("SIGNAL", (3,))]
    seed_agents = [(seed_genome, {"hunger": 1.0}) for _ in range(10)]
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng, seed_agents=seed_agents)

    population = evolution.initial_population(world)

    assert sum(entity.genome == seed_genome for entity in population) == 6


def test_next_population_replays_archived_seed_agents() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=6,
        seed=1,
        elite_carryover_fraction=0.0,
        seed_agent_fraction=0.0,
        archive_replay_fraction=0.2,
        random_injection_fraction=0.0,
        survival_chain_chance=0.0,
        settlement_chain_chance=0.0,
        signal_chain_chance=0.0,
        farm_chain_chance=0.0,
        founding_chain_chance=0.0,
    )
    rng = Random(1)
    world = World(config, rng)
    seed_genome = [Instruction("SIGNAL", (5,)), Instruction("MOVE_TOWARD_SIGNAL", (5,))]
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng, seed_agents=[(seed_genome, {"hunger": 1.0})])
    population = evolution.initial_population(world)

    next_world = World(config, rng)
    next_population = evolution.next_population(population, next_world)

    assert any(entity.parent_id is None and entity.genome == seed_genome for entity in next_population)


def test_can_merge_survival_chain_into_mutated_population() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=6,
        seed=1,
        instruction_mutation_chance=0.0,
        survival_chain_chance=1.0,
        elite_carryover_fraction=0.0,
        random_injection_fraction=0.0,
    )
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    for entity in population:
        entity.genome = [instruction for instruction in entity.genome if instruction.op not in {"GATHER_WATER", "DRINK"}]

    next_world = World(config, rng)
    next_population = evolution.next_population(population, next_world)

    assert all(any(instruction.op == "GATHER_WATER" for instruction in entity.genome) for entity in next_population)
    assert all(any(instruction.op == "DRINK" for instruction in entity.genome) for entity in next_population)
    assert all(any(instruction.op == "MOVE_TOWARD_MARKER" and instruction.args == (MARKER_WATER_ACCESS,) for instruction in entity.genome) for entity in next_population)


def test_can_merge_signal_chain_into_mutated_population() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=6,
        seed=1,
        instruction_mutation_chance=0.0,
        signal_chain_chance=1.0,
        elite_carryover_fraction=0.0,
        random_injection_fraction=0.0,
    )
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    for entity in population:
        entity.genome = [instruction for instruction in entity.genome if instruction.op not in {"SIGNAL", "SENSE_SIGNAL", "MOVE_TOWARD_SIGNAL"}]

    next_world = World(config, rng)
    next_population = evolution.next_population(population, next_world)

    assert all(any(instruction.op == "SIGNAL" for instruction in entity.genome) for entity in next_population)
    assert all(any(instruction.op == "SENSE_SIGNAL" for instruction in entity.genome) for entity in next_population)
    assert all(any(instruction.op == "MOVE_TOWARD_SIGNAL" for instruction in entity.genome) for entity in next_population)


def test_can_merge_settlement_chain_into_mutated_population() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=6,
        seed=1,
        instruction_mutation_chance=0.0,
        settlement_chain_chance=1.0,
        elite_carryover_fraction=0.0,
        random_injection_fraction=0.0,
    )
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    for entity in population:
        entity.genome = [
            instruction
            for instruction in entity.genome
            if instruction.op not in {"DROP", "SENSE_MARKER", "MOVE_TOWARD_MARKER", "FOUND_SETTLEMENT"}
        ]

    next_world = World(config, rng)
    next_population = evolution.next_population(population, next_world)

    assert all(any(instruction.op == "DROP" for instruction in entity.genome) for entity in next_population)
    assert all(any(instruction.op == "SENSE_MARKER" and instruction.args == (MARKER_SETTLEMENT,) for instruction in entity.genome) for entity in next_population)
    assert all(any(instruction.op == "MOVE_TOWARD_MARKER" and instruction.args == (MARKER_SETTLEMENT,) for instruction in entity.genome) for entity in next_population)
    assert all(not any(instruction.op == "FOUND_SETTLEMENT" for instruction in entity.genome) for entity in next_population)


def test_can_merge_farm_chain_into_mutated_population() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=6,
        seed=1,
        instruction_mutation_chance=0.0,
        farm_chain_chance=1.0,
        elite_carryover_fraction=0.0,
        random_injection_fraction=0.0,
    )
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    for entity in population:
        entity.genome = [instruction for instruction in entity.genome if instruction.args != (MARKER_FARM,)]

    next_world = World(config, rng)
    next_population = evolution.next_population(population, next_world)

    assert all(any(instruction.op == "SENSE_MARKER" and instruction.args == (MARKER_FARM,) for instruction in entity.genome) for entity in next_population)
    assert all(any(instruction.op == "MOVE_TOWARD_MARKER" and instruction.args == (MARKER_FARM,) for instruction in entity.genome) for entity in next_population)


def test_can_merge_founding_action_into_mutated_population() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=6,
        seed=1,
        instruction_mutation_chance=0.0,
        founding_chain_chance=1.0,
        elite_carryover_fraction=0.0,
        random_injection_fraction=0.0,
    )
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    for entity in population:
        entity.genome = [instruction for instruction in entity.genome if instruction.op != "FOUND_SETTLEMENT"]

    next_world = World(config, rng)
    next_population = evolution.next_population(population, next_world)

    assert all(any(instruction.op == "FOUND_SETTLEMENT" for instruction in entity.genome) for entity in next_population)


def test_does_not_repair_every_broken_lineage() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=6,
        seed=1,
        instruction_mutation_chance=0.0,
        survival_chain_chance=0.0,
        random_injection_fraction=0.0,
    )
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    for entity in population:
        entity.genome = [instruction for instruction in entity.genome if instruction.op not in {"GATHER_WATER", "DRINK"}]

    next_world = World(config, rng)
    next_population = evolution.next_population(population, next_world)

    assert all(not any(instruction.op == "GATHER_WATER" for instruction in entity.genome) for entity in next_population)
    assert all(not any(instruction.op == "DRINK" for instruction in entity.genome) for entity in next_population)


def test_goal_fitness_rewards_balanced_survival_over_food_loop() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    food_loop, balanced = evolution.initial_population(world)
    for entity in (food_loop, balanced):
        entity.age = 300
        entity.stats.gathered = 40
        entity.stats.consumed = 40
    balanced.stats.gathered_water = 20
    balanced.stats.consumed_water = 20

    assert evolution.fitness(balanced) > evolution.fitness(food_loop)


def test_fitness_caps_dead_consumption_loops_below_live_depositors() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    food_loop, depositor = evolution.initial_population(world)
    food_loop.age = 1200
    food_loop.stats.gathered = 500
    food_loop.stats.consumed = 500
    depositor.age = 1200
    depositor.alive = True
    depositor.stats.gathered = 80
    depositor.stats.consumed = 40
    depositor.stats.consumed_water = 20
    depositor.stats.deposited = 3
    depositor.stats.deposited_water = 3

    assert evolution.fitness(depositor) > evolution.fitness(food_loop)


def test_goal_fitness_rewards_deposit_and_signal_progress() -> None:
    config = SimulationConfig(width=20, height=20, population_size=3, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    food_loop, depositor, signaler = evolution.initial_population(world)[:3]
    for entity in (food_loop, depositor, signaler):
        entity.age = 300
        entity.stats.gathered = 40
        entity.stats.consumed = 40
    depositor.stats.deposited = 2
    depositor.stats.deposited_water = 2
    depositor.stats.storage_visits = 20
    signaler.stats.signals = 12
    signaler.stats.signal_follows = 8
    signaler.stats.signal_successes = 8
    signaler.stats.signal_teaches = 8

    assert evolution.fitness(depositor) > evolution.fitness(food_loop)
    assert evolution.fitness(signaler) > evolution.fitness(food_loop)


def test_deposit_progress_can_beat_signal_volume() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    depositor, signaler = evolution.initial_population(world)
    depositor.stats.deposited = 4
    depositor.stats.deposited_water = 4
    depositor.stats.storage_visits = 12
    signaler.stats.signals = 80
    signaler.stats.signal_follows = 200
    signaler.stats.signal_successes = 200
    signaler.stats.signal_teaches = 200

    assert evolution.fitness(depositor) > evolution.fitness(signaler)


def test_reproduction_is_rewarded_over_raw_resource_loops() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    parent, gatherer = evolution.initial_population(world)
    parent.age = 300
    parent.stats.consumed = 8
    parent.stats.consumed_water = 8
    parent.stats.offspring = 1
    gatherer.age = 800
    gatherer.stats.gathered = 120
    gatherer.stats.gathered_water = 80
    gatherer.stats.deposited = 3

    assert evolution.fitness(parent) > evolution.fitness(gatherer)


def test_balanced_deposits_are_rewarded_over_one_sided_stock() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    balanced, one_sided = evolution.initial_population(world)
    balanced.stats.deposited = 2
    balanced.stats.deposited_water = 2
    one_sided.stats.deposited = 5

    assert evolution.fitness(balanced) > evolution.fitness(one_sided)


def test_signal_spam_without_success_is_penalized() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    quiet, spammer = evolution.initial_population(world)
    for entity in (quiet, spammer):
        entity.age = 400
        entity.stats.consumed = 5
        entity.stats.consumed_water = 5
    spammer.stats.signals = 30

    assert evolution.fitness(quiet) > evolution.fitness(spammer)


def test_water_signal_progress_is_rewarded_over_generic_signaling() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    generic, water_signaler = evolution.initial_population(world)
    generic.stats.signal_successes = 4
    generic.stats.signal_teaches = 4
    water_signaler.stats.water_signal_successes = 2
    water_signaler.stats.water_signal_teaches = 2

    assert evolution.fitness(water_signaler) > evolution.fitness(generic)


def test_water_need_deposits_are_rewarded_over_wrong_stock() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    water_carrier, wrong_carrier = evolution.initial_population(world)
    water_carrier.stats.deposited_water = 1
    water_carrier.stats.needed_deposits = 1.0
    water_carrier.stats.water_need_deposits = 1.0
    wrong_carrier.stats.deposited = 1
    wrong_carrier.stats.mismatched_deposits = 1.0

    assert evolution.fitness(water_carrier) > evolution.fitness(wrong_carrier)


def test_goal_fitness_rewards_founder_followthrough() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    founder, steward = evolution.initial_population(world)
    for entity in (founder, steward):
        entity.age = 300
        entity.stats.settlements_founded = 1
    steward.stats.deposited = 2
    steward.stats.deposited_water = 2
    steward.stats.sheltered_ticks = 100

    assert evolution.fitness(steward) > evolution.fitness(founder)


def test_settlement_behavior_niche_prefers_founder_over_shelter_only() -> None:
    config = SimulationConfig(width=20, height=20, population_size=2, seed=1, behavior_elite_fraction=0.5)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    founder, shelter_user = evolution.initial_population(world)
    founder.stats.settlements_founded = 1
    shelter_user.stats.sheltered_ticks = 2000

    assert evolution._behavior_score(founder, "settlement") > evolution._behavior_score(shelter_user, "settlement")


def test_founding_niche_preserves_building_genomes() -> None:
    config = SimulationConfig(width=20, height=20, population_size=12, seed=1, behavior_elite_fraction=0.5)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    builder = population[-1]
    builder.genome = [Instruction("FOUND_SETTLEMENT")]
    for index, entity in enumerate(population[:-1]):
        entity.genome = [instruction for instruction in entity.genome if instruction.op != "FOUND_SETTLEMENT"]
        entity.age = 1000 + index

    candidates = evolution.parent_candidates(population)

    assert evolution._behavior_score(builder, "founding") > 0.0
    assert builder in candidates


def test_behavior_elites_keep_communal_traits_in_parent_pool() -> None:
    config = SimulationConfig(width=20, height=20, population_size=8, seed=1, behavior_elite_fraction=0.5)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    food_loop = population[0]
    depositor = population[1]
    founder = population[2]
    social = population[3]
    farmer = population[4]
    food_loop.age = 10000
    depositor.stats.deposited = 2
    depositor.stats.deposited_water = 2
    founder.stats.settlements_founded = 1
    social.stats.signal_successes = 2
    farmer.stats.gathered_farm = 2

    candidates = evolution.parent_candidates(population)

    assert depositor in candidates
    assert founder in candidates
    assert social in candidates
    assert farmer in candidates


def test_archive_candidates_include_behavior_elites() -> None:
    config = SimulationConfig(width=20, height=20, population_size=8, seed=1, behavior_elite_fraction=0.5)
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    top = population[0]
    depositor = population[1]
    farmer = population[2]
    top.age = 10000
    depositor.stats.deposited = 3
    farmer.stats.gathered_farm = 3

    candidates = evolution.archive_candidates(population, limit=4)

    assert top in candidates
    assert depositor in candidates
    assert farmer in candidates


def test_next_population_injects_random_agents() -> None:
    config = SimulationConfig(
        width=20,
        height=20,
        population_size=10,
        seed=1,
        random_injection_fraction=0.2,
    )
    rng = Random(1)
    world = World(config, rng)
    evolution = EvolutionEngine(config, policy_by_name("balanced"), rng)
    population = evolution.initial_population(world)
    for index, entity in enumerate(population):
        entity.age = index + 1

    next_world = World(config, rng)
    next_population = evolution.next_population(population, next_world)

    assert len(next_population) == config.population_size
    assert sum(entity.parent_id is None for entity in next_population) == 2
