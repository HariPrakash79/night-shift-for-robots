#!/usr/bin/env python3
"""A stand-in for the `tirion` command line, for rehearsals and tests (standard library only).

Point TIRION_BIN at this file. The Analyst call (it has --output-last-message) writes a canned
analysis; any other call is the Fixer and applies a canned fix in its working folder. Knobs:

  FAKE_TIRION_LOG           append one JSON line per call (role, source, pid, time)
  FAKE_TIRION_SLEEP         seconds to wait inside each call, after it is logged
  FAKE_TIRION_COST_MICROS   reported cost per call, in millionths of a dollar
  FAKE_TIRION_CAUSES        comma list; incident number N gets item N % len(list)
  FAKE_TIRION_DOWN_SOURCES  comma list of shift names whose calls exit 75 (provider unreachable)
  FAKE_TIRION_PLAN_GONE     comma list whose calls exit 1 the way a spent plan does
"""

import json
import os
import re
import sys
import time
from pathlib import Path


def _option(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def _source(args):
    """The shift name inside the Analyst's prompt, or the folder name for a Fixer call."""
    prompt = _option(args, "--prompt") or ""
    if prompt.startswith("@") and Path(prompt[1:]).is_file():
        match = re.search(r'"source": "([^"]+?)(?:\.parquet)?"', Path(prompt[1:]).read_text())
        if match:
            return match.group(1)
    return Path(_option(args, "--cd") or ".").parent.name


def _apply_fix(folder):
    drive = folder / "robot_code" / "drive.py"
    if drive.exists():
        drive.write_text(
            drive.read_text().replace("COMMAND_TIMEOUT_S = 10", "COMMAND_TIMEOUT_S = 1")
        )
    controller = folder / "robot_code" / "controller.py"
    if controller.exists():
        controller.write_text(controller.read_text().replace('"2.0.0"', '"2.0.1"'))


def main():
    args = sys.argv[1:]
    analyst = "--output-last-message" in args
    role = "analyst" if analyst else "fixer"
    source = _source(args)
    log = os.environ.get("FAKE_TIRION_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            line = {"role": role, "source": source, "pid": os.getpid(), "time": time.time()}
            handle.write(json.dumps(line) + "\n")
    time.sleep(float(os.environ.get("FAKE_TIRION_SLEEP", "0")))
    down = [s for s in os.environ.get("FAKE_TIRION_DOWN_SOURCES", "").split(",") if s]
    if source in down:
        print("provider unreachable", file=sys.stderr)
        sys.exit(75)
    gone = [s for s in os.environ.get("FAKE_TIRION_PLAN_GONE", "").split(",") if s]
    if source in gone:  # the shape of the real 2026-12-21 failure
        print(
            f"tirion: failed after 18s - no tool calls - session sess_{os.getpid():x}",
            file=sys.stderr,
        )
        print(
            "error: This Claude plan is unavailable. Check the session's provider and try again.",
            file=sys.stderr,
        )
        sys.exit(1)
    if analyst:
        causes = [c for c in os.environ.get("FAKE_TIRION_CAUSES", "code_bug").split(",") if c]
        number = int("".join(c for c in source if c.isdigit()) or 0)
        reply = {
            "cause": causes[number % len(causes)],
            "confidence": 0.6,
            "alternatives": [],
            "evidence": {
                "numbers": [{"metric": "minutes_lost", "observation": "canned (dry run)"}],
                "file": "robot_code/drive.py",
                "function": "COMMAND_TIMEOUT_S",
                "summary": "canned analysis from the fake tirion",
            },
        }
        Path(_option(args, "--output-last-message")).write_text(json.dumps(reply))
    else:
        _apply_fix(Path.cwd())
    micros = int(os.environ.get("FAKE_TIRION_COST_MICROS", "250000"))
    result = {
        "schema_version": 1,
        "exit_code": 0,
        "usage": {"turn": {"estimated_usd_micros": micros}},
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
