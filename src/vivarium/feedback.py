from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from .config import PlayerPolicy, SimulationConfig


@dataclass(frozen=True)
class SliderSpec:
    key: str
    label: str
    low_label: str
    high_label: str
    internal_impact: str


LIVE_CONTROLS = [
    SliderSpec("survival", "SURVIVAL", "Neglect", "Sustain", "rest / drink / gather pressure"),
    SliderSpec("exploration", "EXPLORATION", "Stay Local", "Explore", "movement / scouting pressure"),
    SliderSpec("settlement", "SETTLEMENT", "Wander", "Settle", "stockpile / founding pressure"),
    SliderSpec("social", "SOCIAL", "Isolated", "Cooperative", "signals / shared-space pressure"),
    SliderSpec("innovation", "INNOVATION", "Stable", "Mutative", "mutation / novelty pressure"),
]

CONTROL_KEYS = {control.key for control in LIVE_CONTROLS}
DEFAULT_ROUND_RATING = 5.0


@dataclass
class LiveControlProfile:
    values: dict[str, float]

    @classmethod
    def neutral(cls) -> LiveControlProfile:
        return cls({control.key: 0.5 for control in LIVE_CONTROLS})

    @classmethod
    def load(cls, path: Path) -> LiveControlProfile:
        if not path.exists():
            return cls.neutral()
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        values = cls.neutral().values
        for key, value in data.get("values", {}).items():
            if key in CONTROL_KEYS:
                values[key] = _clamp01(float(value))
        return cls(values=values)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2, sort_keys=True)
            handle.write("\n")

    def set_value(self, key: str, value: float) -> None:
        if key in CONTROL_KEYS:
            self.values[key] = _clamp01(value)


class RoundRatingLog:
    def __init__(self, path: Path):
        self.path = path

    def write(
        self,
        round_index: int,
        rating: float,
        policy_name: str,
        metrics: Any | None = None,
        controls: LiveControlProfile | None = None,
        source: str = "player",
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        event = {
            "type": "round_rating",
            "round": round_index,
            "rating": normalize_round_rating(rating),
            "policy": policy_name,
            "source": source,
            "controls": dict(controls.values) if controls is not None else None,
            "metrics": asdict(metrics) if metrics is not None else None,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")


def parse_controls(text: str) -> LiveControlProfile:
    profile = LiveControlProfile.neutral()
    aliases = {
        "settle": "settlement",
        "social_dynamics": "social",
        "social-dynamics": "social",
        "mutate": "innovation",
        "mutation": "innovation",
    }
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid control '{item}'. Use key=value pairs.")
        key, raw_value = item.split("=", 1)
        key = aliases.get(key.strip().lower(), key.strip().lower())
        if key not in CONTROL_KEYS:
            known = ", ".join(sorted(CONTROL_KEYS))
            raise ValueError(f"Unknown control key '{key}'. Known keys: {known}")
        profile.set_value(key, normalize_slider_value(float(raw_value)))
    return profile


def parse_round_rating(text: str | float | int | None) -> float:
    if text is None:
        return DEFAULT_ROUND_RATING
    return normalize_round_rating(float(text))


def normalize_slider_value(value: float) -> float:
    if 1.0 <= value <= 5.0:
        return (value - 1.0) / 4.0
    if -1.0 <= value <= 1.0:
        return (value + 1.0) / 2.0
    return _clamp01(value)


def normalize_round_rating(value: float) -> float:
    return _clamp(value, 0.0, 10.0)


def prompt_for_round_rating(default: float = DEFAULT_ROUND_RATING) -> float:
    raw = input(f"Rate final world 0-10 [{default:.0f}]: ").strip()
    if not raw:
        return default
    return normalize_round_rating(float(raw))


def format_controls(profile: LiveControlProfile) -> str:
    parts = []
    for control in LIVE_CONTROLS:
        value = profile.values.get(control.key, 0.5)
        parts.append(f"{control.key}={value:.2f}")
    return ", ".join(parts)


def apply_live_controls(
    config: SimulationConfig,
    policy: PlayerPolicy,
    controls: LiveControlProfile,
) -> tuple[SimulationConfig, PlayerPolicy]:
    survival = controls.values.get("survival", 0.5)
    exploration = controls.values.get("exploration", 0.5)
    settlement = controls.values.get("settlement", 0.5)
    social = controls.values.get("social", 0.5)
    innovation = controls.values.get("innovation", 0.5)

    survival_delta = survival - 0.5
    exploration_delta = exploration - 0.5
    settlement_delta = settlement - 0.5
    social_delta = social - 0.5
    innovation_delta = innovation - 0.5

    adjusted_config = replace(
        config,
        mutation_sigma=_clamp(config.mutation_sigma * (1.0 + innovation_delta * 0.9), 0.03, 0.5),
        instruction_mutation_chance=_clamp(config.instruction_mutation_chance * (1.0 + innovation_delta * 1.3), 0.005, 0.25),
        elite_fraction=_clamp(config.elite_fraction * (1.0 - innovation_delta * 0.35), 0.10, 0.45),
        seed_agent_fraction=_clamp(config.seed_agent_fraction * (1.0 - innovation_delta * 0.45), 0.05, 0.65),
        signal_ttl=max(15, int(round(config.signal_ttl * (1.0 + social_delta * 0.9)))),
        max_settlements=max(1, int(round(config.max_settlements * (1.0 + settlement_delta * 0.5)))),
        found_settlement_cost=_clamp(config.found_settlement_cost * (1.0 - settlement_delta * 0.35), 0.5, 4.0),
    )

    reward_weights = dict(policy.reward_weights)
    action_bias = dict(policy.action_bias)

    reward_weights["survival"] = reward_weights.get("survival", 1.0) * (1.0 + survival_delta * 0.7)
    reward_weights["water"] = reward_weights.get("water", 1.0) * (1.0 + survival_delta * 0.6)
    reward_weights["resource"] = reward_weights.get("resource", 1.0) * (1.0 + survival_delta * 0.25)
    reward_weights["exploration"] = reward_weights.get("exploration", 0.0) * (1.0 + exploration_delta * 1.1)
    reward_weights["storage"] = reward_weights.get("storage", 1.0) * (1.0 + settlement_delta * 0.8)
    reward_weights["settlement"] = reward_weights.get("settlement", 1.0) * (1.0 + settlement_delta * 1.0)
    reward_weights["cooperation"] = reward_weights.get("cooperation", 0.0) * (1.0 + social_delta * 1.4)

    _add_bias(action_bias, "REST", survival_delta * 0.55)
    _add_bias(action_bias, "DRINK", survival_delta * 0.65)
    _add_bias(action_bias, "GATHER", survival_delta * 0.25)
    _add_bias(action_bias, "GATHER_WATER", survival_delta * 0.35)
    _add_bias(action_bias, "MOVE_RANDOM", exploration_delta * 0.65)
    _add_bias(action_bias, "MOVE_TOWARD_MARKER", exploration_delta * 0.25 + survival_delta * 0.35)
    _add_bias(action_bias, "DROP", settlement_delta * 0.60)
    _add_bias(action_bias, "MOVE_TOWARD_MARKER", settlement_delta * 0.65 + social_delta * 0.15)
    _add_bias(action_bias, "MOVE_TOWARD_SIGNAL", social_delta * 0.55 + innovation_delta * 0.15)
    _add_bias(action_bias, "FOUND_SETTLEMENT", settlement_delta * 0.60 + innovation_delta * 0.20)
    _add_bias(action_bias, "SIGNAL", social_delta * 0.95)

    adjusted_policy = PlayerPolicy(
        name=f"{policy.name}+live",
        reward_weights=reward_weights,
        action_bias=action_bias,
    )
    return adjusted_config, adjusted_policy


def _add_bias(action_bias: dict[str, float], key: str, amount: float) -> None:
    if abs(amount) < 1e-12:
        return
    action_bias[key] = action_bias.get(key, 0.0) + amount


def _clamp01(value: float) -> float:
    return _clamp(value, 0.0, 1.0)


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)
