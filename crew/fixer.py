"""The Fixer: a model session that edits robot_code/ in an isolated copy.

The copy holds robot_code/ and the one interface file it imports, outside the repository and
without a .git folder. After the run, every path outside robot_code/ is compared with the
deployed copy; any difference makes the attempt invalid.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from crew import codebase
from crew.tirion_cli import CliRun, Runner, run_tirion, usage

TIMEOUT_S = 900
MAX_ATTEMPTS = 2


@dataclass(frozen=True)
class FixAttempt:
    """What one Fixer run produced."""

    number: int
    folder: Path
    run: CliRun
    outside_changes: list[str]
    patch: str

    @property
    def usable(self) -> bool:
        """A clean exit that touched nothing but robot_code/ and changed something."""
        return self.run.exit_code == 0 and not self.outside_changes and bool(self.patch)


def _watcher_facts(incident: dict[str, Any]) -> str:
    lines = []
    for robot in incident["robots"]:
        whole = incident["time_window"]["end_s"]
        by_metric: dict[str, dict[str, Any]] = {}
        for entry in robot["off"]:  # prefer the whole-shift figure for each metric
            span = entry["window"]["end_s"] - entry["window"]["start_s"]
            if entry["metric"] not in by_metric or span >= whole:
                by_metric[entry["metric"]] = entry
        off = "; ".join(
            f"{o['metric']} {o['value']} (usual {o['own_usual']}, {o['above_own_usual']:+}) "
            f"over {o['window']['start_s']}-{o['window']['end_s']} s"
            for o in by_metric.values()
        )
        lines.append(f"- robot {robot['robot_id']}: {robot['minutes_lost']} min lost; {off}")
    return "\n".join(lines)


def write_brief(
    incident: dict[str, Any],
    analysis: dict[str, Any],
    previous: dict[str, Any] | None,
) -> str:
    """The text of incident.md."""
    evidence = analysis["evidence"]
    numbers = "\n".join(f"- {n['metric']}: {n['observation']}" for n in evidence["numbers"])
    text = f"""# Fix a fault in the robot software

The fleet runs the software in `robot_code/`. A monitor flagged one shift. An analyst read the
monitor's report and the code and believes the cause is a bug in this code.

## What the monitor measured (facts)
Window: {incident["time_window"]["start_s"]} s to {incident["time_window"]["end_s"]} s.
{_watcher_facts(incident)}

## The analyst's finding
- File: `{evidence["file"]}`, function or setting: `{evidence["function"]}`
- Confidence: {analysis["confidence"]}
- {evidence["summary"]}
{numbers}

## Rules
- Edit only files under `robot_code/`. Anything changed elsewhere voids the attempt.
- `robot_code/` talks to the simulator only through `simulator/interface.py`; read it for
  the meaning of `Observation` and `Command`. The rest of the simulator is not here and you
  cannot run the fleet. Work from the code and the facts.
- Make the smallest change that removes the cause. Keep behaviour that is not at fault.
- Change the `SOFTWARE_VERSION` string in `robot_code/controller.py` to `2.0.1`.
- Reply with two sentences: what was wrong and what you changed.
"""
    if previous is not None:
        text += f"""
## Your previous attempt did not pass the automatic checks
```json
{json.dumps(previous, indent=1)}
```
Excess minutes are minutes lost beyond each robot's usual. A passing fix leaves at most
20% of the excess it had before.
"""
    return text


def run_fix(
    number: int,
    incident: dict[str, Any],
    analysis: dict[str, Any],
    *,
    deployed: Path,
    work: Path,
    out_dir: Path,
    previous_verdict: dict[str, Any] | None = None,
    runner: Runner | None = None,
) -> FixAttempt:
    """Prepare a copy, run the Fixer in it and save its result before anything else happens."""
    folder = work / f"attempt_{number}"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(deployed, folder, ignore=shutil.ignore_patterns("__pycache__"))
    (folder / codebase.BRIEF).write_text(
        write_brief(incident, analysis, previous_verdict), encoding="utf-8"
    )
    args = [
        "--prompt", f"@{codebase.BRIEF}",
        "--cd", str(folder),
        "--access", "workspace",
        "--timeout", str(TIMEOUT_S),
        "--prompt-permission-mode", "fail-on-ask",
        "--format", "result-json",
        "--no-memory-auto-save",
        "--no-subagents",
    ]  # fmt: skip
    run = run_tirion(args, folder, TIMEOUT_S, runner)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"fix_{number}.json").write_text(
        json.dumps(run.result, indent=2) + "\n", encoding="utf-8"
    )
    patch = codebase.diff(deployed, folder)
    outside = codebase.outside_changes(folder, deployed)
    (out_dir / f"fix_{number}.patch").write_text(patch, encoding="utf-8")
    (out_dir / f"fix_{number}_meta.json").write_text(
        json.dumps(
            {
                "exit_code": run.exit_code,
                "seconds": round(run.seconds, 1),
                "attempts": run.attempts,
                "outside_changes": outside,
                "files_changed": sorted(
                    {line[6:] for line in patch.splitlines() if line.startswith("+++ b/")}
                ),
                "usage": usage(run.result),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return FixAttempt(number, folder, run, outside, patch)
