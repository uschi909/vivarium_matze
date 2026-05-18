from __future__ import annotations

from pathlib import Path


def reset_training_files(paths: list[Path]) -> list[Path]:
    removed: list[Path] = []
    for path in paths:
        if path.exists() and path.is_file():
            path.unlink()
            removed.append(path)
    return removed
