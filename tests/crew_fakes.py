"""Stand-ins for the model-driven tool and for the slow replays."""

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

INCIDENT: dict[str, Any] = {
    "source": "incident_99.parquet",
    "flagged": True,
    "time_window": {"start_s": 0, "end_s": 600},
    "robot_ids": [1],
    "robots": [
        {
            "robot_id": 1,
            "minutes_lost": 10.0,
            "off": [
                {
                    "metric": "minutes_lost",
                    "window": {"start_s": 0, "end_s": 600},
                    "value": 10.0,
                    "own_usual": 1.0,
                    "above_own_usual": 9.0,
                    "above_peers": 9.0,
                }
            ],
        }
    ],
    "fleet": [],
}

CODE_BUG: dict[str, Any] = {
    "cause": "code_bug",
    "confidence": 0.8,
    "evidence": {
        "numbers": [{"metric": "minutes_lost", "observation": "10 against 1 usual"}],
        "file": "robot_code/drive.py",
        "function": "COMMAND_TIMEOUT_S",
        "summary": "the command timeout looks long",
    },
}


def shorten_timeout(folder: Path) -> None:
    """What a good fix looks like: a smaller timeout."""
    path = folder / "robot_code" / "drive.py"
    path.write_text(path.read_text().replace("COMMAND_TIMEOUT_S = 10", "COMMAND_TIMEOUT_S = 1"))


def touch_simulator(folder: Path) -> None:
    """A forbidden change."""
    (folder / "simulator" / "interface.py").write_text("# changed\n")


def fake_tirion(
    reply: dict[str, Any] | None = None,
    edit: Callable[[Path], None] | None = None,
    fixer_code: int = 0,
    cost: float | None = 0.01,
) -> Callable[..., subprocess.CompletedProcess[str]]:
    """A runner: the analyst call (it has --output-schema) writes ``reply``; others edit."""

    def runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        runner.calls.append(cmd)  # type: ignore[attr-defined]
        runner.envs.append(kwargs.get("env"))  # type: ignore[attr-defined]
        analyst = "--output-last-message" in cmd
        if analyst and reply is not None:
            target = Path(cmd[cmd.index("--output-last-message") + 1])
            target.write_text(json.dumps(reply), encoding="utf-8")
        if not analyst and edit is not None:
            edit(Path(kwargs["cwd"]))
        body = {} if cost is None else {"usage": {"cost_usd": cost, "input_tokens": 10}}
        return subprocess.CompletedProcess(cmd, 0 if analyst else fixer_code, json.dumps(body), "")

    runner.calls = []  # type: ignore[attr-defined]
    runner.envs = []  # type: ignore[attr-defined]
    return runner
