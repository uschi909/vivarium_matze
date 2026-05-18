from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from vivarium.training import reset_training_files


def test_reset_training_files_removes_existing_files_only() -> None:
    with TemporaryDirectory() as directory:
        existing = Path(directory) / "agents.jsonl"
        missing = Path(directory) / "missing.jsonl"
        existing.write_text("data", encoding="utf-8")

        removed = reset_training_files([existing, missing])

        assert removed == [existing]
        assert not existing.exists()
