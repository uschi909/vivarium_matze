from __future__ import annotations

from dataclasses import dataclass, field
from random import Random

from .config import PlayerPolicy, SimulationConfig
from .entity import Entity
from .evolution import EvolutionEngine
from .genome import Instruction, clone_genome
from .metrics import RoundMetrics, collect_metrics
from .persistence import GenomeArchive
from .vm import GenomeVM
from .world import Settlement, World


@dataclass
class Simulation:
    config: SimulationConfig
    policy: PlayerPolicy
    archive: GenomeArchive | None = None
    rng: Random = field(init=False)
    world: World = field(init=False)
    entities: list[Entity] = field(init=False)
    evolution: EvolutionEngine = field(init=False)
    vm: GenomeVM = field(init=False)
    round_index: int = 1
    history: list[RoundMetrics] = field(default_factory=list)
    round_ratings: list[tuple[int, float]] = field(default_factory=list)
    pending_metrics: RoundMetrics | None = None
    _round_start_agents: list[tuple[list[Instruction], dict[str, float]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = Random(self.config.seed)
        if self.round_index <= 1:
            self.round_index = self._resume_round_index()
        seed_agents = self._load_seed_agents()
        self.evolution = EvolutionEngine(self.config, self.policy, self.rng, seed_agents=seed_agents)
        self.vm = GenomeVM(self.config, self.policy)
        self.world = World(self.config, self.rng)
        self.entities = self.evolution.initial_population(self.world)
        self._remember_round_start()

    def step(self) -> None:
        self.world.step(self.entities, self.vm)
        self.reproduce_at_settlements()

    def reproduce_at_settlements(self) -> None:
        population_cap = max(self.config.population_size, self.config.population_cap)
        alive_count = sum(1 for entity in self.entities if entity.alive)
        if alive_count >= population_cap:
            return

        children: list[Entity] = []
        for parent in list(self.entities):
            if alive_count + len(children) >= population_cap:
                break
            if not self._can_reproduce(parent):
                continue

            settlement = self.world.settlement_at(parent.pos) or self.world.shelter_at(parent.pos)
            if settlement is None:
                continue

            settlement.stored_food -= self.config.reproduction_food_cost
            self.world.stored_food -= self.config.reproduction_food_cost
            parent.energy -= self.config.reproduction_energy_cost
            parent.stats.offspring += 1
            parent.memory["last_reproduction_tick"] = self.world.tick
            settlement.births += 1
            settlement.last_birth_tick = self.world.tick
            self.world.births += 1

            child = self.evolution.spawn_child(parent, self.world, settlement.pos)
            child.memory["birth_settlement_id"] = settlement.settlement_id
            children.append(child)

        self.entities.extend(children)

    def _can_reproduce(self, entity: Entity) -> bool:
        if not entity.alive:
            return False
        if entity.age < self.config.reproduction_min_age:
            return False
        if entity.energy <= self.config.reproduction_energy_cost + 1.0:
            return False
        last_tick = int(entity.memory.get("last_reproduction_tick", -10**9))
        if self.world.tick - last_tick < self.config.reproduction_cooldown_ticks:
            return False
        settlement = self.world.settlement_at(entity.pos) or self.world.shelter_at(entity.pos)
        if settlement is None:
            return False
        if settlement.level < 1:
            return False
        resident_count = self._settlement_agent_count(settlement)
        if self.world.tick - settlement.last_birth_tick < self._settlement_birth_cooldown(settlement, resident_count):
            return False
        if self.world.tick - settlement.last_entry_tick > self.config.settlement_birth_entry_window_ticks:
            return False
        if resident_count < self.config.reproduction_min_settlement_agents:
            return False
        if settlement.stored_food < self.config.reproduction_food_cost:
            return False
        if settlement.stored_water < self.config.reproduction_water_cost:
            return False
        post_birth_food = settlement.stored_food - self.config.reproduction_food_cost
        post_birth_water = settlement.stored_water
        shelter_stock_target = self.config.shelter_stock_target + settlement.level * self.config.shelter_stock_target_per_level
        if post_birth_food < self.config.settlement_food_reserve:
            return False
        if post_birth_water < self.config.settlement_water_reserve:
            return False
        if post_birth_food + post_birth_water < shelter_stock_target:
            return False
        return self.rng.random() <= self.config.reproduction_chance

    def _settlement_birth_cooldown(self, settlement: Settlement, resident_count: int) -> int:
        base = self.config.settlement_birth_cooldown_ticks
        if base <= 0:
            return 0
        level_bonus = max(0, settlement.level - 1) * max(0.0, self.config.settlement_birth_level_cooldown_bonus)
        extra_residents = max(0, resident_count - self.config.reproduction_min_settlement_agents)
        resident_bonus = min(
            max(0.0, self.config.settlement_birth_resident_bonus_cap),
            extra_residents * max(0.0, self.config.settlement_birth_resident_cooldown_bonus) * max(0, settlement.level - 1),
        )
        multiplier = max(1.0, 1.0 + level_bonus + resident_bonus)
        cooldown = int(round(base / multiplier))
        return max(self.config.settlement_birth_min_cooldown_ticks, cooldown)

    def _settlement_agent_count(self, settlement: Settlement) -> int:
        radius = self.config.shelter_radius + settlement.level * self.config.shelter_radius_per_level
        sx, sy = settlement.pos
        return sum(
            1
            for entity in self.entities
            if entity.alive and abs(entity.x - sx) + abs(entity.y - sy) <= radius
        )

    def run_ticks(self, ticks: int) -> None:
        for _ in range(ticks):
            if not any(entity.alive for entity in self.entities):
                break
            self.step()

    def run_round(self) -> RoundMetrics:
        remaining = max(0, self.config.round_ticks - self.world.tick)
        self.run_ticks(remaining)
        return self.end_round()

    def score_current_population(self) -> None:
        for entity in self.entities:
            self.evolution.fitness(entity)

    def best_current_fitness(self) -> float:
        self.score_current_population()
        return max((entity.fitness for entity in self.entities), default=0.0)

    def reconfigure(self, config: SimulationConfig, policy: PlayerPolicy, reset_world: bool = False) -> None:
        self.config = config
        self.policy = policy
        self.evolution.config = config
        self.evolution.policy = policy
        self.vm = GenomeVM(config, policy)
        if reset_world:
            self.world = World(config, self.rng)
            for entity in self.entities:
                entity.pos = self.world.spawn_position()
                entity.energy = config.start_energy
                entity.hydration = config.start_hydration
                entity.alive = True
            self._remember_round_start()

    def finalize_round(self) -> RoundMetrics:
        if self.pending_metrics is not None:
            return self.pending_metrics
        self.score_current_population()
        metrics = collect_metrics(self.round_index, self.world, self.entities)
        self.history.append(metrics)
        if self.archive is not None:
            candidates = self.evolution.archive_candidates(self.entities, self.config.archive_elite_count)
            self.archive.save_entities(self.round_index, self.policy.name, candidates, len(candidates))
        self.pending_metrics = metrics
        return metrics

    def advance_round(self) -> None:
        if self.pending_metrics is None:
            self.finalize_round()
        next_world = World(self.config, self.rng)
        if self.archive is not None:
            self.evolution.seed_agents = self._load_seed_agents()
        self.entities = self.evolution.next_population(self.entities, next_world)
        self.world = next_world
        self.round_index += 1
        self.pending_metrics = None
        self._remember_round_start()

    def discard_round(self) -> None:
        self.pending_metrics = None
        next_world = World(self.config, self.rng)
        if self.archive is not None:
            self.evolution.seed_agents = self._load_seed_agents()
        self.entities = self.evolution.population_from_agents(next_world, self._round_start_agents)
        self.world = next_world
        self.round_index += 1
        self._remember_round_start()

    def end_round(self) -> RoundMetrics:
        metrics = self.finalize_round()
        self.advance_round()
        return metrics

    def record_round_rating(self, round_index: int, rating: float) -> None:
        self.round_ratings.append((round_index, rating))

    def restart(self) -> None:
        self.history.clear()
        self.round_ratings.clear()
        self.pending_metrics = None
        self.round_index = self._resume_round_index()
        seed_agents = self._load_seed_agents()
        self.evolution = EvolutionEngine(self.config, self.policy, self.rng, seed_agents=seed_agents)
        self.world = World(self.config, self.rng)
        self.entities = self.evolution.initial_population(self.world)

        self._remember_round_start()

    def _remember_round_start(self) -> None:
        self._round_start_agents = [(clone_genome(entity.genome), dict(entity.weights)) for entity in self.entities]

    def _resume_round_index(self) -> int:
        if self.archive is None:
            return 1
        return max(1, self.archive.latest_round() + 1)

    def _load_seed_agents(self) -> list[tuple]:
        if self.archive is None:
            return []
        seed_fraction = max(
            self.config.seed_agent_fraction,
            self.config.resume_seed_agent_fraction,
            self.config.archive_replay_fraction,
        )
        seed_limit = max(1, int(self.config.population_size * seed_fraction))
        return self.archive.load(
            seed_limit,
            self.config.max_genome_length,
            behavioral=self.config.behavior_elite_fraction > 0.0,
        )
