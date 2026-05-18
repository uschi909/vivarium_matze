from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_agent_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("type") == "agent":
                record["_line"] = line_number
                records.append(record)
    return records


def format_archive_analysis(path: Path, latest_round: int | None = None, top_n: int = 3) -> str:
    records = load_agent_records(path)
    if not records:
        return f"genome_analysis archive={path} records=0"

    round_counts = Counter(int(record.get("round", 0)) for record in records)
    if latest_round is None:
        latest_round = max(round_counts)
    latest_records = [record for record in records if int(record.get("round", 0)) == latest_round]
    ranked = sorted(latest_records or records, key=_fitness, reverse=True)
    best = ranked[0] if ranked else max(records, key=_fitness)

    op_counts: Counter[str] = Counter()
    marker_ops: dict[str, Counter[int]] = defaultdict(Counter)
    signal_ops: dict[str, Counter[int]] = defaultdict(Counter)
    for record in latest_records or records:
        for instruction in record.get("genome", []):
            op = str(instruction.get("op", "NOOP"))
            args = instruction.get("args") or []
            op_counts[op] += 1
            if op in {"SENSE_MARKER", "MOVE_TOWARD_MARKER"} and args:
                marker_ops[op][int(args[0])] += 1
            if op in {"SENSE_SIGNAL", "MOVE_TOWARD_SIGNAL", "SIGNAL"} and args:
                signal_ops[op][int(args[0])] += 1

    lines = [
        (
            f"genome_analysis archive={path} records={len(records)} latest_round={latest_round} "
            f"round_records={len(latest_records)} best_fit={_fitness(best):.1f} best_id={best.get('entity_id')}"
        )
    ]

    for index, record in enumerate(ranked[:top_n], 1):
        stats = record.get("stats", {})
        lines.append(
            f"top{index} id={record.get('entity_id')} parent={record.get('parent_id')} fit={_fitness(record):.1f} "
            f"food={_stat(stats, 'gathered')}/{_stat(stats, 'consumed')}/{_stat(stats, 'deposited')} "
            f"water={_stat(stats, 'gathered_water')}/{_stat(stats, 'consumed_water')}/{_stat(stats, 'deposited_water')} "
            f"born={_stat(stats, 'offspring')} shelter={_stat(stats, 'sheltered_ticks')} exposed={_stat(stats, 'exposed_ticks')} "
            f"signals={_stat(stats, 'signals')} follows={_stat(stats, 'signal_follows')} ok={_stat(stats, 'signal_successes')} teach={_stat(stats, 'signal_teaches')} "
            f"markers={_stat(stats, 'marker_follows')}/{_stat(stats, 'marker_successes')} "
            f"genome={_format_genome(record)}"
        )

    lines.append("markers " + _format_nested_counts(marker_ops))
    lines.append("signals " + _format_nested_counts(signal_ops))
    lines.append("ops " + ", ".join(f"{op}:{count}" for op, count in op_counts.most_common(8)))
    return "\n".join(lines)


def _fitness(record: dict[str, Any]) -> float:
    return float(record.get("fitness", 0.0) or 0.0)


def _stat(stats: dict[str, Any], key: str) -> int:
    return int(stats.get(key, 0) or 0)


def _format_genome(record: dict[str, Any]) -> str:
    parts = []
    for instruction in record.get("genome", []):
        op = str(instruction.get("op", "NOOP"))
        args = instruction.get("args") or []
        suffix = " " + ",".join(str(arg) for arg in args) if args else ""
        parts.append(op + suffix)
    return " | ".join(parts)


def _format_nested_counts(counts: dict[str, Counter[int]]) -> str:
    if not counts:
        return "none"
    parts = []
    for op in sorted(counts):
        values = ",".join(f"{key}:{value}" for key, value in sorted(counts[op].items()))
        parts.append(f"{op}={values}")
    return "; ".join(parts)
