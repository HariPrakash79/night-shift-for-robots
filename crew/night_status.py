"""Read-only progress report for a night; safe to run while it is running.

    python -m crew.night_status [RUN_DIR]

It only reads log.jsonl and the files the steps have saved. It takes no lock and starts nothing.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from crew import codebase
from crew.night import spend, verify_log
from simulator.safepath import cli_path

SHOWN_EVENTS = 8
STATUS = {
    "arrived": "scanning",
    "clean": "clean",
    "flagged": "queued",
    "workflow_started": "running",
    "workflow_crashed_restarting": "running (restarted)",
    "scan_failed": "scan failed",
    "workflow_failed": "workflow failed",
    "runner_error": "runner error",
}


def latest(root: Path) -> Path:
    """The newest real night folder (dry runs are ignored)."""
    found = sorted(p for p in root.glob("night_*") if p.is_dir() and not p.name.endswith("_dry"))
    if not found:
        raise SystemExit(f"no night run under {root}")
    return found[-1]


def _status(event: dict[str, str]) -> str:
    if event["event"] == "workflow_finished":
        return event["outcome"]
    if event["event"] == "not_attempted":
        return f"not attempted: {event['reason']}"
    return STATUS[event["event"]]


def report(run_dir: Path) -> str:
    """A short text report for the run in ``run_dir``."""
    log = run_dir / "log.jsonl"
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    begun = events[0]
    states: dict[str, str] = {}
    for event in events:
        if event["event"] in STATUS or event["event"] in ("workflow_finished", "not_attempted"):
            states[event["incident"]] = _status(event)
    intact, count = verify_log(log)
    pauses = [e for e in events if e["event"] in ("provider_paused", "provider_resumed")]
    provider = "working"
    if pauses and pauses[-1]["event"] == "provider_paused":
        provider = f"PAUSED since {pauses[-1]['t']}: {str(pauses[-1].get('message'))[:120]}"
    done = events[-1]["event"] == "night_finished"
    lines = [
        f"{run_dir.name}: {'finished' if done else 'running'}; started {begun['t']}",
        f"last event {events[-1]['t']}; {count} events; hash chain "
        f"{'intact' if intact else 'BROKEN'}",
        f"spend ${spend(run_dir / 'incidents'):.2f} of ${begun['budget_usd']:.2f}",
        f"provider {provider}",
        "",
        *(f"  {name:<14} {state}" for name, state in states.items()),
        "",
        "recent events:",
        *(
            f"  {e['t']} {e['event']} {e.get('incident', '')} "
            f"{e.get('outcome', e.get('reason', e.get('error', '')))}"
            for e in events[-SHOWN_EVENTS:]
        ),
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Show how a night run is going.")
    parser.add_argument("run_dir", type=cli_path, nargs="?")
    args = parser.parse_args(argv)
    print(report(args.run_dir or latest(codebase.REPO / "runs")))


if __name__ == "__main__":
    main()
