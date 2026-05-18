from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .actions import Position
from .genome import Instruction


@dataclass
class EntityStats:
    gathered: int = 0
    gathered_farm: int = 0
    gathered_water: int = 0
    deposited: int = 0
    deposited_water: int = 0
    needed_deposits: float = 0.0
    water_need_deposits: float = 0.0
    mismatched_deposits: float = 0.0
    consumed: int = 0
    consumed_water: int = 0
    signals: int = 0
    signal_follows: int = 0
    signal_successes: int = 0
    signal_teaches: int = 0
    water_signal_successes: int = 0
    water_signal_teaches: int = 0
    signal_channels: dict[int, int] = field(default_factory=dict)
    marker_follows: int = 0
    marker_successes: int = 0
    settlements_founded: int = 0
    offspring: int = 0
    sheltered_ticks: int = 0
    exposed_ticks: int = 0
    failed_actions: int = 0
    moves: int = 0
    storage_visits: int = 0
    visited: set[Position] = field(default_factory=set)


@dataclass
class Entity:
    entity_id: int
    x: int
    y: int
    genome: list[Instruction]
    weights: dict[str, float]
    energy: float
    hydration: float = 20.0
    parent_id: int | None = None
    inventory: dict[str, int] = field(default_factory=lambda: {"food": 0, "water": 0})
    memory: dict[str, Any] = field(default_factory=dict)
    pc: int = 0
    age: int = 0
    alive: bool = True
    fitness: float = 0.0
    stats: EntityStats = field(default_factory=EntityStats)

    @property
    def pos(self) -> Position:
        return (self.x, self.y)

    @pos.setter
    def pos(self, value: Position) -> None:
        self.x, self.y = value

    @property
    def food(self) -> int:
        return self.inventory.get("food", 0)

    def set_food(self, amount: int) -> None:
        self.inventory["food"] = max(0, amount)

    @property
    def water(self) -> int:
        return self.inventory.get("water", 0)

    def set_water(self, amount: int) -> None:
        self.inventory["water"] = max(0, amount)
