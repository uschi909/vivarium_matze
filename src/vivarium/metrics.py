from __future__ import annotations

from dataclasses import dataclass

from .entity import Entity
from .world import World


@dataclass(frozen=True)
class RoundMetrics:
    round_index: int
    ticks: int
    population: int
    alive: int
    deaths: int
    stored_food: int
    stored_water: int
    settlements: int
    max_settlement_level: int
    farms: int
    average_shelter_quality: float
    settlement_degrades: int
    settlements_abandoned: int
    gathered_food: int
    gathered_farm: int
    gathered_water: int
    deposited_food: int
    deposited_water: int
    consumed_food: int
    consumed_water: int
    settlements_founded: int
    births: int
    sheltered_ticks: int
    exposed_ticks: int
    signals: int
    signal_follows: int
    signal_successes: int
    signal_teaches: int
    water_signal_successes: int
    water_signal_teaches: int
    signal_channels: int
    marker_follows: int
    marker_successes: int
    average_energy: float
    average_hydration: float
    best_fitness: float
    average_fitness: float


def collect_metrics(round_index: int, world: World, entities: list[Entity]) -> RoundMetrics:
    alive_entities = [entity for entity in entities if entity.alive]
    fitness_values = [entity.fitness for entity in entities]
    total_energy = sum(entity.energy for entity in alive_entities)
    total_hydration = sum(entity.hydration for entity in alive_entities)

    return RoundMetrics(
        round_index=round_index,
        ticks=world.tick,
        population=len(entities),
        alive=len(alive_entities),
        deaths=world.deaths,
        stored_food=world.stored_food,
        stored_water=world.stored_water,
        settlements=len(world.settlements),
        max_settlement_level=world.max_settlement_level(),
        farms=world.farm_count(),
        average_shelter_quality=world.average_shelter_quality(),
        settlement_degrades=world.settlement_degrades,
        settlements_abandoned=world.settlements_abandoned,
        gathered_food=sum(entity.stats.gathered for entity in entities),
        gathered_farm=sum(entity.stats.gathered_farm for entity in entities),
        gathered_water=sum(entity.stats.gathered_water for entity in entities),
        deposited_food=sum(entity.stats.deposited for entity in entities),
        deposited_water=sum(entity.stats.deposited_water for entity in entities),
        consumed_food=sum(entity.stats.consumed for entity in entities),
        consumed_water=sum(entity.stats.consumed_water for entity in entities),
        settlements_founded=sum(entity.stats.settlements_founded for entity in entities),
        births=world.births,
        sheltered_ticks=sum(entity.stats.sheltered_ticks for entity in entities),
        exposed_ticks=sum(entity.stats.exposed_ticks for entity in entities),
        signals=sum(entity.stats.signals for entity in entities),
        signal_follows=sum(entity.stats.signal_follows for entity in entities),
        signal_successes=sum(entity.stats.signal_successes for entity in entities),
        signal_teaches=sum(entity.stats.signal_teaches for entity in entities),
        water_signal_successes=sum(entity.stats.water_signal_successes for entity in entities),
        water_signal_teaches=sum(entity.stats.water_signal_teaches for entity in entities),
        signal_channels=len({channel for entity in entities for channel in entity.stats.signal_channels}),
        marker_follows=sum(entity.stats.marker_follows for entity in entities),
        marker_successes=sum(entity.stats.marker_successes for entity in entities),
        average_energy=total_energy / max(1, len(alive_entities)),
        average_hydration=total_hydration / max(1, len(alive_entities)),
        best_fitness=max(fitness_values, default=0.0),
        average_fitness=sum(fitness_values) / max(1, len(fitness_values)),
    )


def format_metrics(metrics: RoundMetrics) -> str:
    return (
        f"round={metrics.round_index} ticks={metrics.ticks} "
        f"alive={metrics.alive}/{metrics.population} deaths={metrics.deaths} "
        f"settlements={metrics.settlements} max_level={metrics.max_settlement_level} farms={metrics.farms} shelter_quality={metrics.average_shelter_quality:.2f} "
        f"degraded={metrics.settlement_degrades} abandoned={metrics.settlements_abandoned} "
        f"stock_food={metrics.stored_food} stock_water={metrics.stored_water} "
        f"gathered_food={metrics.gathered_food} farm_food={metrics.gathered_farm} gathered_water={metrics.gathered_water} "
        f"deposited_food={metrics.deposited_food} deposited_water={metrics.deposited_water} "
        f"consumed_food={metrics.consumed_food} consumed_water={metrics.consumed_water} "
        f"founded={metrics.settlements_founded} births={metrics.births} shelter={metrics.sheltered_ticks} exposed={metrics.exposed_ticks} "
        f"signals={metrics.signals} follows={metrics.signal_follows} successes={metrics.signal_successes} teaches={metrics.signal_teaches} water_signals={metrics.water_signal_successes}/{metrics.water_signal_teaches} channels={metrics.signal_channels} "
        f"marker_follows={metrics.marker_follows} marker_successes={metrics.marker_successes} "
        f"avg_energy={metrics.average_energy:.1f} avg_hydration={metrics.average_hydration:.1f} "
        f"best_fit={metrics.best_fitness:.1f} avg_fit={metrics.average_fitness:.1f}"
    )
