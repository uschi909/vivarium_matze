from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from vivarium.config import SimulationConfig, policy_by_name
from vivarium.feedback import (
    DEFAULT_ROUND_RATING,
    LiveControlProfile,
    RoundRatingLog,
    apply_live_controls,
    parse_controls,
    parse_round_rating,
)
from vivarium.metrics import RoundMetrics


def test_parse_controls_uses_one_to_five_slider_values() -> None:
    controls = parse_controls("survival=1,exploration=3,settlement=5,social=4,innovation=2")

    assert controls.values["survival"] == 0.0
    assert controls.values["exploration"] == 0.5
    assert controls.values["settlement"] == 1.0
    assert controls.values["social"] == 0.75
    assert controls.values["innovation"] == 0.25


def test_parse_round_rating_defaults_and_clamps() -> None:
    assert parse_round_rating(None) == DEFAULT_ROUND_RATING
    assert parse_round_rating(-5) == 0.0
    assert parse_round_rating(12) == 10.0


def test_neutral_live_controls_do_not_change_config_or_policy() -> None:
    config = SimulationConfig()
    policy = policy_by_name("balanced")

    adjusted_config, adjusted_policy = apply_live_controls(config, policy, LiveControlProfile.neutral())

    assert adjusted_config == config
    assert adjusted_policy.reward_weights == policy.reward_weights
    assert adjusted_policy.action_bias == policy.action_bias


def test_innovation_increases_mutation_pressure() -> None:
    config = SimulationConfig()
    policy = policy_by_name("balanced")
    controls = LiveControlProfile.neutral()
    controls.values["innovation"] = 1.0

    adjusted_config, _ = apply_live_controls(config, policy, controls)

    assert adjusted_config.mutation_sigma > config.mutation_sigma
    assert adjusted_config.instruction_mutation_chance > config.instruction_mutation_chance


def test_social_control_boosts_communication_bias() -> None:
    config = SimulationConfig()
    policy = policy_by_name("balanced")
    controls = LiveControlProfile.neutral()
    controls.values["social"] = 1.0

    _, adjusted_policy = apply_live_controls(config, policy, controls)

    assert adjusted_policy.action_bias["SIGNAL"] > policy.action_bias.get("SIGNAL", 0.0)
    assert adjusted_policy.reward_weights["cooperation"] > policy.reward_weights["cooperation"]


def test_live_control_profile_saves_and_loads() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "controls.json"
        controls = LiveControlProfile.neutral()
        controls.set_value("settlement", 1.0)
        controls.save(path)

        loaded = LiveControlProfile.load(path)

        assert loaded.values["settlement"] == 1.0


def test_round_rating_log_writes_jsonl() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "ratings.jsonl"
        metrics = RoundMetrics(
            round_index=1,
            ticks=10,
            population=2,
            alive=1,
            deaths=1,
            stored_food=0,
            stored_water=0,
            settlements=1,
            max_settlement_level=1,
            farms=0,
            average_shelter_quality=1.0,
            settlement_degrades=0,
            settlements_abandoned=0,
            gathered_food=0,
            gathered_farm=0,
            gathered_water=0,
            deposited_food=0,
            deposited_water=0,
            consumed_food=0,
            consumed_water=0,
            settlements_founded=0,
            births=0,
            sheltered_ticks=0,
            exposed_ticks=0,
            signals=0,
            signal_follows=0,
            signal_successes=0,
            signal_teaches=0,
            water_signal_successes=0,
            water_signal_teaches=0,
            signal_channels=0,
            marker_follows=0,
            marker_successes=0,
            average_energy=1.0,
            average_hydration=1.0,
            best_fitness=2.0,
            average_fitness=1.0,
        )

        RoundRatingLog(path).write(1, 8.0, "balanced", metrics=metrics, controls=LiveControlProfile.neutral())

        assert path.read_text(encoding="utf-8")
