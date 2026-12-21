"""The Analyst: one model request that classifies an incident from facts and source code.

It gets everything as text in a single prompt and runs with every tool denied from an empty
folder, so it cannot read the answer key, Git history or tests. Its output is checked
before it is saved.
"""

import json
import tempfile
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from crew import codebase
from crew.evidence import digest
from crew.tirion_cli import (
    CliRun,
    ProviderDownError,
    Runner,
    provider_down,
    run_tirion,
    short_error,
    usage,
)

CAUSES = ("code_bug", "worn_part", "false_alarm")
TIMEOUT_S = 300
PROMPT_VERSION = 4

SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["cause", "confidence", "alternatives", "evidence"],
    "properties": {
        "cause": {"enum": list(CAUSES)},
        "confidence": {"type": "number"},  # the range is checked in validate()
        "alternatives": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["explanation", "why_rejected"],
                "properties": {
                    "explanation": {"type": "string"},
                    "why_rejected": {"type": "string"},
                },
            },
        },
        "evidence": {
            "type": "object",
            "additionalProperties": False,
            "required": ["numbers", "file", "function", "summary"],
            "properties": {
                "numbers": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["metric", "observation"],
                        "properties": {
                            "metric": {"type": "string"},
                            "observation": {"type": "string"},
                        },
                    },
                },
                "file": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "function": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "summary": {"type": "string"},
            },
        },
    },
}

INSTRUCTIONS = """\
You are the analyst of a warehouse robot fleet. A statistical watcher flagged a shift.
Decide what kind of problem it is, using only the text below. Do not use any tool.

Causes:
- code_bug: the robot software misbehaves under some condition. Cite the file and function.
- worn_part: the software is fine and a physical part (motor, battery, sensor) has degraded
  on specific robots. Set file and function to null.
- false_alarm: nothing is broken; the whole fleet or the whole floor was affected by
  ordinary conditions such as demand or a blocked aisle. Set file and function to null.

How to work:
1. Read the telemetry dictionary, then the watcher report and the digest. Note which robots
   are affected, which are not, and what the affected ones have in common in the data.
2. For each affected robot, read the rows that lead into its first errors: what was it doing
   in the seconds before, and does anything in the code explain why it did that?
3. Go through every module of robot_code and the contract it is written against. For each,
   ask whether it could produce exactly these numbers. A value that is fine in ordinary
   conditions but harmful in some other condition is a likely bug.
4. Pick the explanation that accounts for the most of the numbers, including the ones that
   are normal. Record at least two rival explanations and the number that rules each out.
5. If one robot or a few robots deviate in motor current, temperature, battery or sensor
   noise while their errors and task flow are ordinary, suspect a worn part. If the whole
   fleet moved together, suspect a false alarm.

Evidence must quote numbers from the facts below. Confidence is between 0 and 1; keep it
below 0.6 unless the code explains every affected robot and none of the unaffected ones.
Reply with one JSON object and nothing else, shaped like this schema:
{schema}

## Telemetry dictionary
- task_state: idle, to_pick, picking, to_drop, dropping, done (one row marks a finished
  task), to_charge, charging, blocked (wants to move but cannot), fault (stopped by an
  error), docking (creeping onto the charger contacts), backing_out (reversing out of a
  drop dock after a task).
- error_code: E_INVALID_MOVE (the floor refused a move into a shelf, closed cell or
  occupied cell), E_STUCK (blocked for 30 s), E_OVERHEAT (stopped until cool),
  E_BATTERY_EMPTY (emergency recharge), E_DOCK_STALL (docking makes no progress),
  E_BUMP (the bumper tripped and the robot stops for 60 s). The simulator raises it in two
  ways: a robot that is driving on a command it is still executing, but that its controller
  did not just renew, runs into a shelf, a closed cell or another robot; or a robot backing
  out of a drop dock swings the wrong way. An ordinary decision from the controller is
  never allowed to drive into an obstacle: the simulator refuses it as E_INVALID_MOVE or
  simply blocks it.
- what_precedes_each_error in the digest gives the state in the row before each error and
  how long the robot had been driving straight (same heading, moving every second).
- x is global across five zones of 32 cells; y is the row; heading is 0 north, 1 east,
  2 south, 3 west. Robots 0-19 are zone 0, 20-39 zone 1, and so on; zones are independent.
- speed is 1 when the robot moved that second. Sensors carry noise and about 1% dropouts.
"""


def build_prompt(
    incident: dict[str, Any], facts: dict[str, Any], code: str, contract: str = ""
) -> str:
    """The single prompt, as plain text."""
    instructions = INSTRUCTIONS.replace("{schema}", json.dumps(SCHEMA, indent=1))
    return (
        f"{instructions}\n## Watcher report (incident.json)\n{json.dumps(incident, indent=1)}\n\n"
        f"## Telemetry digest\n{json.dumps(facts, indent=1)}\n\n"
        f"## The contract robot_code is written against (simulator/interface.py)\n{contract}\n\n"
        f"## Deployed robot_code\n{code}\n"
    )


def parse_reply(text: str) -> Any:
    """The JSON object in a reply, allowing for a Markdown code fence around it."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("the analyst reply holds no JSON object")
    return json.loads(text[start : end + 1])


def validate(analysis: Any, root: Path) -> dict[str, Any]:
    """Reject anything outside the schema, or a code_bug that cites no real file."""
    if not isinstance(analysis, dict):
        raise ValueError("analysis is not a JSON object")
    cause, confidence = analysis.get("cause"), analysis.get("confidence")
    evidence = analysis.get("evidence")
    if cause not in CAUSES:
        raise ValueError(f"cause must be one of {CAUSES}, got {cause!r}")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be a number from 0 to 1")
    if not isinstance(evidence, dict) or not isinstance(evidence.get("numbers"), list):
        raise ValueError("evidence must have a list of numbers")
    if cause == "code_bug":
        name = evidence.get("file")
        if not isinstance(name, str) or not name.startswith("robot_code/"):
            raise ValueError("a code_bug must name a file under robot_code/")
        if not (root / name).is_file():
            raise ValueError(f"{name} does not exist in the deployed code")
        if not evidence.get("function"):
            raise ValueError("a code_bug must name a function")
    return analysis


def analyse(
    incident: dict[str, Any],
    shift: Path,
    deployed: Path,
    out_dir: Path,
    runner: Runner | None = None,
    *,
    guard: AbstractContextManager[None] | None = None,
) -> tuple[dict[str, Any], CliRun]:
    """Run the one model request and return the validated analysis.

    ``guard`` is held while the telemetry is read, which needs a lot of memory.
    """
    with guard or nullcontext():
        facts = digest(shift, incident["robot_ids"])
    prompt = build_prompt(
        incident, facts, codebase.source_text(deployed), codebase.contract_text(deployed)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analyst_prompt.txt").write_text(prompt, encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="analyst-") as empty:
        folder = Path(empty)
        reply = folder.parent / f"{folder.name}.reply.txt"
        prompt_file = folder.parent / f"{folder.name}.prompt.md"
        prompt_file.write_text(prompt, encoding="utf-8")  # too long for one argument
        args = [
            "--prompt", f"@{prompt_file}",
            "--cd", str(folder),
            "--mode", "ask",
            "--deny-tool", "*",
            "--max-model-requests", "1",
            "--prompt-permission-mode", "fail-on-ask",
            "--timeout", str(TIMEOUT_S),
            "--format", "result-json",
            "--output-last-message", str(reply),
            "--ephemeral",
            "--no-memory-auto-save",
            "--no-subagents",
        ]  # fmt: skip
        run = run_tirion(args, folder, TIMEOUT_S, runner)
        text = reply.read_text(encoding="utf-8") if reply.exists() else ""
        for leftover in (reply, prompt_file):
            leftover.unlink(missing_ok=True)
    (out_dir / "analyst_result.json").write_text(
        json.dumps(run.result, indent=2) + "\n", encoding="utf-8"
    )
    if provider_down(run):
        raise ProviderDownError(
            f"provider unusable after {run.attempts} attempt(s), exit code "
            f"{run.exit_code}: {short_error(run.stderr)}"
        )
    if run.exit_code != 0:
        raise RuntimeError(
            f"analyst run failed with exit code {run.exit_code}: {short_error(run.stderr, 300)}"
        )
    analysis = validate(parse_reply(text), deployed)
    analysis["meta"] = {
        "seconds": round(run.seconds, 1),
        "attempts": run.attempts,
        "usage": usage(run.result),
    }
    return analysis, run
