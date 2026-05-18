from __future__ import annotations

from dataclasses import dataclass, field

from .actions import Position


@dataclass(frozen=True)
class Observation:
    position: Position
    energy_ratio: float
    food_on_tile: int
    nearest_food: Position | None
    nearest_storage: Position | None
    at_storage: bool
    nearby_entities: int
    signal_strength: int
    signal_channel: int | None = None
    nearest_signal: Position | None = None
    nearest_signals: dict[int, Position] = field(default_factory=dict)
    signal_strengths: dict[int, int] = field(default_factory=dict)
    nearest_markers: dict[int, Position] = field(default_factory=dict)
    hydration_ratio: float = 1.0
    nearest_water: Position | None = None
    near_water: bool = False
    nearest_settlement: Position | None = None
    at_settlement: bool = False
    settlement_food: int = 0
    settlement_water: int = 0
    settlement_level: int = 0
