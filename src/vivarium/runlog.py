from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .config import PlayerPolicy, SimulationConfig
from .metrics import RoundMetrics


class RunLogger:
    def __init__(self, directory: Path, config: SimulationConfig, policy: PlayerPolicy):
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        self.path = directory / f"vivarium-{policy.name}-{stamp}.jsonl"
        self._write(
            {
                "type": "run_start",
                "created_at": stamp,
                "policy": policy.name,
                "config": asdict(config),
            }
        )

    def write_round(self, metrics: RoundMetrics) -> None:
        self._write({"type": "round_metrics", "metrics": asdict(metrics)})

    def _write(self, event: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
