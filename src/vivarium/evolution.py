from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from random import Random

from .actions import Position
from .config import PlayerPolicy, SimulationConfig
from .entity import Entity
from .genome import (
    FARM_CHAIN_INSTRUCTIONS,
    FOOD_CHAIN_INSTRUCTIONS,
    FOUNDING_CHAIN_INSTRUCTIONS,
    SETTLEMENT_CHAIN_INSTRUCTIONS,
    SIGNAL_CHAIN_INSTRUCTIONS,
    WATER_CHAIN_INSTRUCTIONS,
    Instruction,
    clone_genome,
    ensure_instructions,
    mutate_genome,
    random_genome,
)
from .weights import initial_weights, mutate_weights
from .world import World


_BEHAVIOR_NICHES = (
    "balanced_survival",
    "storage",
    "settlement",
    "social",
    "farm",
    "water",
    "shelter",
)


@dataclass
class EvolutionEngine:
    config: SimulationConfig
    policy: PlayerPolicy
    rng: Random
    seed_agents: list[tuple[list[Instruction], dict[str, float]]] = field(default_factory=list)
    next_entity_id: int = 0

    def initial_population(self, world: World) -> list[Entity]:
        population: list[Entity] = []
        seed_fraction = self.config.resume_seed_agent_fraction if self.seed_agents else self.config.seed_agent_fraction
        seed_count = min(len(self.seed_agents), int(self.config.population_size * seed_fraction))
        for genome, weights in self.seed_agents[:seed_count]:
            population.append(self._new_entity(world, clone_genome(genome), dict(weights)))

        for _ in range(self.config.population_size):
            if len(population) >= self.config.population_size:
                break
            population.append(self._new_random_entity(world))
        return population

    def population_from_agents(self, world: World, agents: list[tuple[list[Instruction], dict[str, float]]]) -> list[Entity]:
        population: list[Entity] = []
        for genome, weights in agents[: self.config.population_size]:
            population.append(self._new_entity(world, clone_genome(genome), dict(weights)))

        for _ in range(self.config.population_size):
            if len(population) >= self.config.population_size:
                break
            population.append(self._new_random_entity(world))
        return population

    def next_population(self, previous: list[Entity], world: World) -> list[Entity]:
        parents = self.parent_candidates(previous)

        if not parents:
            return self.initial_population(world)

        population: list[Entity] = []
        for elite in self.archive_candidates(previous, self._elite_carryover_count()):
            population.append(
                self._new_entity(
                    world,
                    clone_genome(elite.genome),
                    dict(elite.weights),
                    parent_id=elite.entity_id,
                )
            )
            if len(population) >= self.config.population_size:
                return population

        for genome, weights in self.seed_agents[: self._archive_replay_count()]:
            population.append(
                self._new_entity(world, clone_genome(genome), dict(weights))
            )
            if len(population) >= self.config.population_size:
                return population

        for _ in range(self._random_injection_count()):
            if len(population) >= self.config.population_size:
                break
            population.append(self._new_random_entity(world))

        for _ in range(self.config.population_size):
            parent = self.rng.choice(parents)
            genome = mutate_genome(
                parent.genome,
                self.rng,
                self.config.instruction_mutation_chance,
                self.config.max_genome_length,
            )
            genome = self._maybe_merge_instruction_chains(genome)
            weights = mutate_weights(parent.weights, self.rng, self.config.mutation_sigma)
            population.append(self._new_entity(world, genome, weights, parent_id=parent.entity_id))
            if len(population) >= self.config.population_size:
                break
        return population

    def parent_candidates(self, previous: list[Entity]) -> list[Entity]:
        ranked = sorted(previous, key=self.fitness, reverse=True)
        if not ranked:
            return []

        elite_count = max(2, int(self.config.population_size * self.config.elite_fraction))
        behavior_count = int(ceil(self.config.population_size * max(0.0, self.config.behavior_elite_fraction)))
        selected = self._unique_entities(ranked[:elite_count])
        selected = self._unique_entities(selected + self._behavior_elites(ranked, behavior_count))
        selected = self._unique_entities(selected + self._founding_elites(ranked, 1))
        return selected or ranked[:elite_count]

    def archive_candidates(self, entities: list[Entity], limit: int) -> list[Entity]:
        if limit <= 0:
            return []
        ranked = sorted(entities, key=self.fitness, reverse=True)
        if not ranked:
            return []
        behavior_count = int(ceil(limit * max(0.0, self.config.behavior_elite_fraction)))
        fitness_count = max(1, limit - behavior_count)
        selected = self._unique_entities(ranked[:fitness_count])
        selected = self._unique_entities(selected + self._behavior_elites(ranked, behavior_count))
        selected = self._unique_entities(selected + self._founding_elites(ranked, 1))
        selected = self._unique_entities(selected + ranked)
        return selected[:limit]

    def spawn_child(self, parent: Entity, world: World, pos: Position) -> Entity:
        genome = mutate_genome(
            parent.genome,
            self.rng,
            self.config.instruction_mutation_chance,
            self.config.max_genome_length,
        )
        genome = self._maybe_merge_instruction_chains(genome)
        weights = mutate_weights(parent.weights, self.rng, self.config.mutation_sigma)
        return self._new_entity(world, genome, weights, parent_id=parent.entity_id, pos=pos)

    def fitness(self, entity: Entity) -> float:
        reward = self.policy.reward_weights
        survival = reward.get("survival", 1.0)
        resource = reward.get("resource", 1.0)
        storage = reward.get("storage", 1.0)
        water = reward.get("water", 1.0)
        settlement = reward.get("settlement", 1.0)
        cooperation = reward.get("cooperation", 0.0)
        exploration = reward.get("exploration", 0.0)
        consumed_food = min(entity.stats.consumed, 80)
        gathered_food = min(entity.stats.gathered, 120)
        consumed_water = min(entity.stats.consumed_water, 80)

        score = 0.0
        score += entity.age * 0.055 * survival
        score += consumed_food * 0.8 * survival
        score += gathered_food * 0.35 * resource
        score += entity.stats.deposited * 5.0 * storage
        score += entity.stats.gathered_farm * 1.4 * resource
        score += entity.stats.gathered_water * 0.45 * water
        score += entity.stats.deposited_water * 6.0 * water
        score += min(entity.stats.deposited, entity.stats.deposited_water) * 7.0 * storage
        score += entity.stats.needed_deposits * 9.0 * storage
        score += entity.stats.water_need_deposits * 12.0 * max(water, storage)
        score += consumed_water * 1.2 * survival
        score += entity.stats.storage_visits * 0.12 * storage
        score += entity.stats.settlements_founded * 30.0 * settlement
        score += entity.stats.offspring * 80.0 * settlement
        score += entity.stats.sheltered_ticks * 0.022 * settlement
        score -= entity.stats.exposed_ticks * 0.018
        score += min(entity.stats.signal_successes, 60) * 0.25 * cooperation
        score += min(entity.stats.signal_teaches, 60) * 0.30 * cooperation
        score += min(entity.stats.water_signal_successes, 60) * 2.0 * max(0.5, water)
        score += min(entity.stats.water_signal_teaches, 60) * 2.5 * max(0.5, water)
        score += entity.stats.marker_follows * 0.08 * exploration
        score += entity.stats.marker_successes * 0.04 * survival
        score += len(entity.stats.visited) * 0.08 * exploration
        score -= entity.stats.failed_actions * 0.04
        score -= entity.stats.mismatched_deposits * 4.5
        score -= max(0, entity.stats.signals - entity.stats.signal_successes - entity.stats.signal_teaches) * 0.35
        if self.config.bootstrap_fitness:
            score += self._bootstrap_fitness(entity)
        score += self._goal_fitness(entity)
        if entity.alive:
            score += 75.0 * survival

        entity.fitness = max(score, 0.0)
        return entity.fitness

    def _bootstrap_fitness(self, entity: Entity) -> float:
        score = 0.0
        score += min(entity.stats.moves, 40) * 0.025
        score += min(len(entity.stats.visited), 50) * 0.030
        score += min(entity.stats.marker_follows, 10) * 0.080
        score += min(entity.stats.marker_successes, 8) * 0.120
        score += min(entity.stats.gathered, 3) * 0.900
        score += min(entity.stats.gathered_farm, 3) * 1.200
        score += min(entity.stats.gathered_water, 2) * 0.450
        score += min(entity.stats.consumed, 3) * 0.800
        score += min(entity.stats.consumed_water, 2) * 0.350
        score += min(entity.stats.signal_successes + entity.stats.signal_teaches, 4) * 0.180
        score += min(entity.stats.deposited + entity.stats.deposited_water, 2) * 0.900
        return min(score, self.config.bootstrap_fitness_cap)

    def _goal_fitness(self, entity: Entity) -> float:
        balanced_survival = min(entity.stats.consumed, entity.stats.consumed_water, 80)
        deposits = entity.stats.deposited + entity.stats.deposited_water
        balanced_deposits = min(entity.stats.deposited, entity.stats.deposited_water)
        score = 0.0
        score += balanced_survival * 2.0
        score += 30.0 if entity.stats.consumed > 0 and entity.stats.consumed_water > 0 else 0.0
        score += entity.stats.deposited * 22.0
        score += entity.stats.deposited_water * 26.0
        score += entity.stats.needed_deposits * 24.0
        score += entity.stats.water_need_deposits * 34.0
        score -= entity.stats.mismatched_deposits * 14.0
        score += balanced_deposits * 44.0
        score += entity.stats.gathered_farm * 10.0
        score += 45.0 if deposits > 0 else 0.0
        score += min(entity.stats.storage_visits, 300) * 0.25
        score += entity.stats.settlements_founded * 140.0
        if entity.stats.settlements_founded > 0:
            followthrough = deposits + entity.stats.offspring * 2
            score += min(followthrough, 12) * 18.0
            score += min(entity.stats.sheltered_ticks, 400) * 0.04
        score += entity.stats.offspring * 340.0
        score += min(entity.stats.sheltered_ticks, 1200) * 0.055
        score -= min(entity.stats.exposed_ticks, 1200) * 0.025
        score += min(entity.stats.signal_successes, 60) * 1.2
        score += min(entity.stats.signal_teaches, 60) * 1.5
        score += min(entity.stats.water_signal_successes, 60) * 7.0
        score += min(entity.stats.water_signal_teaches, 60) * 8.5
        score -= max(0, entity.stats.signals - entity.stats.signal_successes - entity.stats.signal_teaches) * 1.8
        return score

    def _behavior_elites(self, entities: list[Entity], limit: int) -> list[Entity]:
        if limit <= 0:
            return []
        selected: list[Entity] = []
        for niche in _BEHAVIOR_NICHES:
            ranked = sorted(entities, key=lambda entity: self._behavior_score(entity, niche), reverse=True)
            for entity in ranked:
                if self._behavior_score(entity, niche) <= 0.0:
                    break
                before = len(selected)
                selected = self._unique_entities(selected + [entity])
                if len(selected) == before:
                    continue
                if len(selected) >= limit:
                    return selected
                break
        for niche in _BEHAVIOR_NICHES:
            ranked = sorted(entities, key=lambda entity: self._behavior_score(entity, niche), reverse=True)
            for entity in ranked:
                if self._behavior_score(entity, niche) <= 0.0:
                    break
                before = len(selected)
                selected = self._unique_entities(selected + [entity])
                if len(selected) == before:
                    continue
                if len(selected) >= limit:
                    return selected
        return selected

    def _founding_elites(self, entities: list[Entity], limit: int) -> list[Entity]:
        if limit <= 0:
            return []
        ranked = sorted(entities, key=lambda entity: self._behavior_score(entity, "founding"), reverse=True)
        return [entity for entity in ranked[:limit] if self._behavior_score(entity, "founding") > 0.0]

    def _behavior_score(self, entity: Entity, niche: str) -> float:
        if niche == "balanced_survival":
            return min(entity.stats.consumed, entity.stats.consumed_water) * 5.0
        if niche == "storage":
            return (
                (entity.stats.deposited + entity.stats.deposited_water) * 18.0
                + min(entity.stats.deposited, entity.stats.deposited_water) * 12.0
                + entity.stats.needed_deposits * 12.0
                + entity.stats.storage_visits * 0.12
                - entity.stats.mismatched_deposits * 8.0
            )
        if niche == "settlement":
            return entity.stats.settlements_founded * 500.0 + entity.stats.offspring * 220.0
        if niche == "founding":
            carries_foundation = any(instruction.op == "FOUND_SETTLEMENT" for instruction in entity.genome)
            return entity.stats.settlements_founded * 650.0 + (75.0 if carries_foundation else 0.0)
        if niche == "social":
            return (
                min(entity.stats.signal_successes, 60) * 3.0
                + min(entity.stats.signal_teaches, 60) * 3.5
                + min(entity.stats.water_signal_successes, 60) * 6.0
                + min(entity.stats.water_signal_teaches, 60) * 7.0
                + min(entity.stats.signal_follows, 80) * 0.45
                + min(entity.stats.signals, 40) * 0.2
            )
        if niche == "farm":
            return entity.stats.gathered_farm * 25.0
        if niche == "water":
            return (
                entity.stats.consumed_water * 2.0
                + entity.stats.deposited_water * 10.0
                + entity.stats.water_need_deposits * 18.0
                + entity.stats.gathered_water * 0.4
                + entity.stats.water_signal_successes * 8.0
                + entity.stats.water_signal_teaches * 10.0
            )
        if niche == "shelter":
            return entity.stats.sheltered_ticks * 0.08 - entity.stats.exposed_ticks * 0.02
        return 0.0

    def _unique_entities(self, entities: list[Entity]) -> list[Entity]:
        selected: list[Entity] = []
        seen: set[int] = set()
        for entity in entities:
            if entity.entity_id in seen:
                continue
            selected.append(entity)
            seen.add(entity.entity_id)
        return selected

    def _random_injection_count(self) -> int:
        fraction = max(0.0, self.config.random_injection_fraction)
        if fraction <= 0.0:
            return 0
        return min(self.config.population_size, max(1, ceil(self.config.population_size * fraction)))

    def _elite_carryover_count(self) -> int:
        fraction = max(0.0, self.config.elite_carryover_fraction)
        if fraction <= 0.0:
            return 0
        return min(self.config.population_size, max(1, ceil(self.config.population_size * fraction)))

    def _archive_replay_count(self) -> int:
        fraction = max(0.0, self.config.archive_replay_fraction)
        if fraction <= 0.0:
            return 0
        return min(len(self.seed_agents), self.config.population_size, max(1, ceil(self.config.population_size * fraction)))

    def _new_random_entity(self, world: World) -> Entity:
        max_len = min(self.config.max_genome_length, self.config.initial_genome_max_length)
        min_len = min(self.config.initial_genome_min_length, max_len)
        genome = random_genome(self.rng, min_len, max_len)
        genome = self._maybe_merge_instruction_chains(genome, max_len=max_len)
        weights = initial_weights(self.rng, self.config.initial_weight_sigma)
        return self._new_entity(world, genome, weights)

    def _maybe_merge_instruction_chains(self, genome: list[Instruction], max_len: int | None = None) -> list[Instruction]:
        max_len = max_len or self.config.max_genome_length
        if not self._should_merge_survival_chain():
            repaired = genome
        else:
            repaired = ensure_instructions(
                genome,
                self.rng,
                FOOD_CHAIN_INSTRUCTIONS + WATER_CHAIN_INSTRUCTIONS,
                max_len,
            )
        if self._should_merge_settlement_chain():
            repaired = ensure_instructions(repaired, self.rng, SETTLEMENT_CHAIN_INSTRUCTIONS, max_len)
        if self._should_merge_signal_chain():
            repaired = ensure_instructions(repaired, self.rng, SIGNAL_CHAIN_INSTRUCTIONS, max_len)
        if self._should_merge_farm_chain():
            repaired = ensure_instructions(repaired, self.rng, FARM_CHAIN_INSTRUCTIONS, max_len)
        if self._should_merge_founding_chain():
            repaired = ensure_instructions(repaired, self.rng, FOUNDING_CHAIN_INSTRUCTIONS, max_len)
        return repaired

    def _should_merge_survival_chain(self) -> bool:
        chance = min(max(self.config.survival_chain_chance, 0.0), 1.0)
        return self.rng.random() < chance

    def _should_merge_settlement_chain(self) -> bool:
        chance = min(max(self.config.settlement_chain_chance, 0.0), 1.0)
        return self.rng.random() < chance

    def _should_merge_signal_chain(self) -> bool:
        chance = min(max(self.config.signal_chain_chance, 0.0), 1.0)
        return self.rng.random() < chance

    def _should_merge_farm_chain(self) -> bool:
        chance = min(max(self.config.farm_chain_chance, 0.0), 1.0)
        return self.rng.random() < chance

    def _should_merge_founding_chain(self) -> bool:
        chance = min(max(self.config.founding_chain_chance, 0.0), 1.0)
        return self.rng.random() < chance

    def _new_entity(
        self,
        world: World,
        genome: list,
        weights: dict[str, float],
        parent_id: int | None = None,
        pos: Position | None = None,
    ) -> Entity:
        x, y = pos if pos is not None else world.spawn_position()
        entity = Entity(
            entity_id=self.next_entity_id,
            x=x,
            y=y,
            genome=genome,
            weights=weights,
            energy=self.config.start_energy,
            hydration=self.config.start_hydration,
            parent_id=parent_id,
        )
        self.next_entity_id += 1
        return entity
