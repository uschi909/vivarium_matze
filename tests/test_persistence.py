from __future__ import annotations

import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from vivarium.archive_analysis import format_archive_analysis
from vivarium.config import SimulationConfig, policy_by_name
from vivarium.evolution import EvolutionEngine
from vivarium.persistence import GenomeArchive
from vivarium.world import World


def test_archive_saves_and_loads_best_agents() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "agents.jsonl"
        config = SimulationConfig(width=20, height=20, population_size=4, seed=1)
        rng = Random(1)
        policy = policy_by_name("balanced")
        world = World(config, rng)
        evolution = EvolutionEngine(config, policy, rng)
        entities = evolution.initial_population(world)
        entities[0].fitness = 10.0

        archive = GenomeArchive(path)
        archive.save_entities(1, policy.name, entities, limit=1)
        loaded = archive.load(limit=2, max_genome_length=config.max_genome_length)

        assert len(loaded) == 1
        genome, weights = loaded[0]
        assert genome
        assert weights


def test_archive_can_load_behavioral_records() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "agents.jsonl"
        records = [
            {
                "type": "agent",
                "round": 1,
                "entity_id": 1,
                "fitness": 100.0,
                "genome": [{"op": "NOOP", "args": []}],
                "weights": {"hunger": 1.0},
                "stats": {},
            },
            {
                "type": "agent",
                "round": 1,
                "entity_id": 2,
                "fitness": 1.0,
                "genome": [{"op": "DROP", "args": []}],
                "weights": {"hunger": 1.0},
                "stats": {"deposited": 3},
            },
            {
                "type": "agent",
                "round": 1,
                "entity_id": 3,
                "fitness": 1.0,
                "genome": [{"op": "FOUND_SETTLEMENT", "args": []}],
                "weights": {"hunger": 1.0},
                "stats": {"settlements_founded": 1},
            },
        ]
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

        loaded = GenomeArchive(path).load(limit=3, max_genome_length=8, behavioral=True)

        assert any(genome[0].op == "DROP" for genome, _weights in loaded)
        assert any(genome[0].op == "FOUND_SETTLEMENT" for genome, _weights in loaded)


def test_archive_reports_latest_saved_round() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "agents.jsonl"
        records = [
            {"type": "agent", "round": 2},
            {"type": "round_rating", "round": 99},
            {"type": "agent", "round": 7},
        ]
        path.write_text("not json\n" + "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

        assert GenomeArchive(path).latest_round() == 7


def test_archive_analysis_summarizes_saved_agents() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "agents.jsonl"
        config = SimulationConfig(width=20, height=20, population_size=4, seed=1)
        rng = Random(1)
        policy = policy_by_name("balanced")
        world = World(config, rng)
        evolution = EvolutionEngine(config, policy, rng)
        entities = evolution.initial_population(world)
        entities[0].fitness = 10.0

        GenomeArchive(path).save_entities(1, policy.name, entities, limit=1)

        summary = format_archive_analysis(path, latest_round=1, top_n=1)

        assert "genome_analysis" in summary
        assert "latest_round=1" in summary
        assert "top1" in summary
