"""Append-only JSON-lines logs under runs/. Wear settings are deliberately not logged."""

import json
from pathlib import Path

RUN_LOG = Path("runs/runs.jsonl")


def append(path: Path, record: dict[str, object]) -> None:
    """Append one record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
