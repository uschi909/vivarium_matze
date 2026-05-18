from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .entity import Entity
from .genome import Instruction, normalize_genome


class GenomeArchive:
    def __init__(self, path: Path):
        self.path = path

    def latest_round(self) -> int:
        if not self.path.exists():
            return 0

        latest = 0
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("type") != "agent":
                    continue
                try:
                    latest = max(latest, int(record.get("round", 0)))
                except (TypeError, ValueError):
                    continue
        return latest

    def load(
        self,
        limit: int,
        max_genome_length: int,
        behavioral: bool = False,
    ) -> list[tuple[list[Instruction], dict[str, float]]]:
        if not self.path.exists():
            return []

        records: list[dict] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("type") == "agent":
                    records.append(record)

        records = _select_records(records, limit, behavioral)
        agents: list[tuple[list[Instruction], dict[str, float]]] = []
        for record in records:
            genome = [_deserialize_instruction(item) for item in record.get("genome", [])]
            weights = {str(key): float(value) for key, value in record.get("weights", {}).items()}
            if genome and weights:
                agents.append((normalize_genome(genome, max_genome_length), weights))
        return agents

    def save_entities(self, round_index: int, policy_name: str, entities: list[Entity], limit: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ranked = sorted(entities, key=lambda entity: entity.fitness, reverse=True)[:limit]
        with self.path.open("a", encoding="utf-8") as handle:
            for entity in ranked:
                record = {
                    "type": "agent",
                    "round": round_index,
                    "policy": policy_name,
                    "entity_id": entity.entity_id,
                    "parent_id": entity.parent_id,
                    "fitness": entity.fitness,
                    "genome": [_serialize_instruction(instruction) for instruction in entity.genome],
                    "weights": entity.weights,
                    "stats": asdict(entity.stats) | {"visited": len(entity.stats.visited)},
                }
                handle.write(json.dumps(record, sort_keys=True) + "\n")


def _serialize_instruction(instruction: Instruction) -> dict:
    return {"op": instruction.op, "args": list(instruction.args)}


def _deserialize_instruction(record: dict) -> Instruction:
    return Instruction(str(record.get("op", "NOOP")), tuple(record.get("args", ())))


def _select_records(records: list[dict], limit: int, behavioral: bool) -> list[dict]:
    ranked = sorted(records, key=lambda item: float(item.get("fitness", 0.0)), reverse=True)
    if not behavioral or limit <= 1:
        return ranked[:limit]

    selected: list[dict] = []
    fitness_count = max(1, limit // 2)
    selected = _unique_records(selected + ranked[:fitness_count])
    selected = _unique_records(selected + _behavior_records(ranked, limit - len(selected)))
    selected = _unique_records(selected + _founding_records(ranked, 1))
    selected = _unique_records(selected + ranked)
    return selected[:limit]


def _behavior_records(records: list[dict], limit: int) -> list[dict]:
    if limit <= 0:
        return []
    selected: list[dict] = []
    for niche in (
        "balanced_survival",
        "storage",
        "settlement",
        "social",
        "farm",
        "water",
        "shelter",
    ):
        ranked = sorted(records, key=lambda record: _behavior_record_score(record, niche), reverse=True)
        for record in ranked:
            if _behavior_record_score(record, niche) <= 0.0:
                break
            before = len(selected)
            selected = _unique_records(selected + [record])
            if len(selected) == before:
                continue
            if len(selected) >= limit:
                return selected
            break
    return selected


def _founding_records(records: list[dict], limit: int) -> list[dict]:
    if limit <= 0:
        return []
    ranked = sorted(records, key=lambda record: _behavior_record_score(record, "founding"), reverse=True)
    return [record for record in ranked[:limit] if _behavior_record_score(record, "founding") > 0.0]


def _behavior_record_score(record: dict, niche: str) -> float:
    stats = record.get("stats", {})
    if not isinstance(stats, dict):
        return 0.0
    consumed = _stat(stats, "consumed")
    consumed_water = _stat(stats, "consumed_water")
    deposited = _stat(stats, "deposited")
    deposited_water = _stat(stats, "deposited_water")
    if niche == "balanced_survival":
        return min(consumed, consumed_water) * 5.0
    if niche == "storage":
        return (
            (deposited + deposited_water) * 18.0
            + min(deposited, deposited_water) * 12.0
            + _stat(stats, "needed_deposits") * 12.0
            + _stat(stats, "storage_visits") * 0.12
            - _stat(stats, "mismatched_deposits") * 8.0
        )
    if niche == "settlement":
        return _stat(stats, "settlements_founded") * 500.0 + _stat(stats, "offspring") * 220.0
    if niche == "founding":
        return _stat(stats, "settlements_founded") * 650.0 + (75.0 if _record_has_op(record, "FOUND_SETTLEMENT") else 0.0)
    if niche == "social":
        return (
            min(_stat(stats, "signal_successes"), 60.0) * 3.0
            + min(_stat(stats, "signal_teaches"), 60.0) * 3.5
            + min(_stat(stats, "water_signal_successes"), 60.0) * 6.0
            + min(_stat(stats, "water_signal_teaches"), 60.0) * 7.0
            + min(_stat(stats, "signal_follows"), 80.0) * 0.45
            + min(_stat(stats, "signals"), 40.0) * 0.2
        )
    if niche == "farm":
        return _stat(stats, "gathered_farm") * 25.0
    if niche == "water":
        return (
            consumed_water * 2.0
            + deposited_water * 10.0
            + _stat(stats, "water_need_deposits") * 18.0
            + _stat(stats, "gathered_water") * 0.4
            + _stat(stats, "water_signal_successes") * 8.0
            + _stat(stats, "water_signal_teaches") * 10.0
        )
    if niche == "shelter":
        return _stat(stats, "sheltered_ticks") * 0.08 - _stat(stats, "exposed_ticks") * 0.02
    return 0.0


def _stat(stats: dict, key: str) -> float:
    try:
        return float(stats.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def _record_has_op(record: dict, op: str) -> bool:
    return any(str(instruction.get("op", "")) == op for instruction in record.get("genome", []))


def _unique_records(records: list[dict]) -> list[dict]:
    selected: list[dict] = []
    seen: set[tuple[object, object, object]] = set()
    for record in records:
        key = (record.get("round"), record.get("entity_id"), record.get("fitness"))
        if key in seen:
            continue
        selected.append(record)
        seen.add(key)
    return selected
