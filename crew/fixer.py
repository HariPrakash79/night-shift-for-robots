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

from crew import codebase, omega_subagent, self_check
from crew.tirion_cli import CliRun, Runner, provider_down, run_tirion, short_error, usage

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
    previous_patch: str | None = None,
    can_self_check: bool = False,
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
- Everything you need is in this folder. Reading or listing anything outside it is refused
  and ends the run.
- `robot_code/` talks to the simulator only through `simulator/interface.py`; read it for
  the meaning of `Observation` and `Command`. The rest of the simulator is not here and you
  cannot run the fleet. Work from the code and the facts.
- Make the smallest change that removes the cause. Keep behaviour that is not at fault.
- Change the `SOFTWARE_VERSION` string in `robot_code/controller.py` to `2.0.1`.
- Reply with two sentences: what was wrong and what you changed.
"""
    if can_self_check:
        text += """
## Measuring your change
Run `./check_fix` here whenever you want to. It replays the shift and prints one line,
`excess removed: X%`. Higher is better; a passing fix is near 100%. It takes about a minute and
tells you nothing about the shift's settings.
"""
    if previous is not None:
        if previous_patch:
            text += f"""
## Your previous attempt
Its changes are already applied in this folder. Build on them; do not start again. They are:
```diff
{previous_patch}```
"""
        else:
            text += """
## Your previous attempt
It produced no usable change, so this folder is a fresh copy of the deployed code.
"""
        text += f"""
The automatic checks did not pass it:
```json
{json.dumps(previous, indent=1)}
```
Excess minutes are minutes lost beyond each robot's usual. The failed shift is replayed
several times with different random noise. A passing fix removes at least 70% of the excess on
average and at least 50% in every replay.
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
    base: Path | None = None,
    previous_patch: str | None = None,
    self_check_token: Path | None = None,
    runner: Runner | None = None,
) -> FixAttempt:
    """Prepare a copy, run the Fixer in it and save its result before anything else happens.

    The copy starts from ``base``, a usable earlier attempt, or else from ``deployed``. The
    patch and the outside-change check always compare with ``deployed``, so they are cumulative.
    """
    folder = work / f"attempt_{number}"
    if folder.exists():
        shutil.rmtree(folder)
    ignore = shutil.ignore_patterns("__pycache__", ".tirion", ".pytest_cache")
    shutil.copytree(base or deployed, folder, ignore=ignore)
    (folder / codebase.BRIEF).write_text(
        write_brief(
            incident, analysis, previous_verdict, previous_patch, self_check_token is not None
        ),
        encoding="utf-8",
    )
    if self_check_token is not None:
        self_check.install_wrapper(folder, self_check_token)
    args = [
        "--prompt", f"@{codebase.BRIEF}",
        "--cd", str(folder),
        "--mode", "build",  # the build role picks the Fixer's model; the Analyst asks
        "--access", "workspace",
        "--timeout", str(TIMEOUT_S),
        "--prompt-permission-mode", "fail-on-ask",
        "--format", "result-json",
        "--no-memory-auto-save",
        "--no-subagents",
    ]  # fmt: skip
    # The launcher is Omega's subagent runner unless a caller injects its own (the tests do):
    # same flags, same folder, same result JSON, and the same exit codes reaching run_tirion.
    events: list[dict[str, Any]] = []
    run = run_tirion(args, folder, TIMEOUT_S, runner or omega_subagent.runner(events))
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
                "provider_down": provider_down(run),
                "stderr_tail": short_error(run.stderr),
                "seconds": round(run.seconds, 1),
                "attempts": run.attempts,
                "outside_changes": outside,
                "files_changed": sorted(
                    {line[6:] for line in patch.splitlines() if line.startswith("+++ b/")}
                ),
                "usage": usage(run.result),
                "omega_events": events,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return FixAttempt(number, folder, run, outside, patch)
