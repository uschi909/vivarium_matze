from __future__ import annotations

from random import Random

from .actions import ActionType


DEFAULT_WEIGHTS: dict[str, float] = {
    "hunger": 1.0,
    "thirst": 1.2,
    "inventory": 1.0,
    "water_inventory": 1.1,
    "food_nearby": 0.9,
    "water_nearby": 1.1,
    "storage_nearby": 1.0,
    "settlement_nearby": 1.0,
    "neighbors": 0.25,
    "signal": 0.25,
    "exploration": 0.35,
    "cooperation": 0.25,
    "settlement": 0.35,
    f"action:{ActionType.MOVE_RANDOM.value}": 0.05,
    f"action:{ActionType.MOVE_TOWARD_SIGNAL.value}": 0.05,
    f"action:{ActionType.MOVE_TOWARD_MARKER.value}": 0.18,
    f"action:{ActionType.GATHER.value}": 0.45,
    f"action:{ActionType.GATHER_WATER.value}": 0.45,
    f"action:{ActionType.DROP.value}": 0.35,
    f"action:{ActionType.DRINK.value}": 0.35,
    f"action:{ActionType.REST.value}": 0.15,
    f"action:{ActionType.SIGNAL.value}": -0.25,
    f"action:{ActionType.FOUND_SETTLEMENT.value}": -0.05,
    f"action:{ActionType.NOOP.value}": -1.0,
}


def initial_weights(rng: Random, sigma: float = 0.25) -> dict[str, float]:
    return mutate_weights(DEFAULT_WEIGHTS, rng, sigma)


def mutate_weights(weights: dict[str, float], rng: Random, sigma: float) -> dict[str, float]:
    mutated: dict[str, float] = {}
    for key, value in weights.items():
        mutated[key] = min(max(value + rng.gauss(0.0, sigma), -3.0), 3.0)
    return mutated
