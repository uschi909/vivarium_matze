from __future__ import annotations

from pathlib import Path

from vivarium.config import SimulationConfig
from vivarium.main import DEFAULT_AGENT_ARCHIVE


def test_default_archive_path_is_single_training_line() -> None:
    assert DEFAULT_AGENT_ARCHIVE == Path("data/genomes/best.jsonl")


def test_config_uses_random_start_evolution_defaults() -> None:
    config = SimulationConfig(seed=1)

    assert config.max_genome_length == 48
    assert config.max_instructions_per_tick == 16
    assert config.random_injection_fraction > 0.0
    assert config.bootstrap_fitness
    assert 0.0 < config.survival_chain_chance < 1.0
    assert 0.0 < config.settlement_chain_chance < 1.0
    assert 0.0 < config.signal_chain_chance < 1.0
    assert 0.0 < config.farm_chain_chance < 1.0
    assert 0.0 < config.founding_chain_chance < 1.0
    assert config.behavior_elite_fraction > 0.0
