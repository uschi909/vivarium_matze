from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


Position = tuple[int, int]


class ActionType(str, Enum):
    MOVE_RANDOM = "MOVE_RANDOM"
    MOVE_TOWARD_SIGNAL = "MOVE_TOWARD_SIGNAL"
    MOVE_TOWARD_MARKER = "MOVE_TOWARD_MARKER"
    GATHER = "GATHER"
    GATHER_WATER = "GATHER_WATER"
    DROP = "DROP"
    DRINK = "DRINK"
    REST = "REST"
    SIGNAL = "SIGNAL"
    FOUND_SETTLEMENT = "FOUND_SETTLEMENT"
    NOOP = "NOOP"


@dataclass(frozen=True)
class ActionProposal:
    action_type: ActionType
    target: Position | None = None
    signal_channel: int | None = None
    marker_id: int | None = None


@dataclass(frozen=True)
class ActionResult:
    success: bool
    reason: str
    energy_delta: float = 0.0
    food_delta: int = 0
    water_delta: int = 0
    stored_delta: int = 0
    stored_water_delta: int = 0
