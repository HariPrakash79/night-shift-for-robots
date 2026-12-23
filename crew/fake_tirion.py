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
  FAKE_TIRION_DOWN_FLAG     path; while it exists every ordinary call fails as a spent plan
  FAKE_TIRION_DOWN_AFTER    source name; the flag is created once that source's analysis is done
  FAKE_TIRION_HEAL_ON_PROBE 1: a probe call (a smoke_<role> folder) removes the flag and succeeds
"""

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

# Standard library only, so it cannot import simulator.safepath: the same check, inline -- and
# the same roots, the repository included. A rehearsal's work tree lives in runs/<night>/work,
# inside the repository, so leaving it out refused every Fixer call of a dry run.
REPO = Path(__file__).resolve().parents[1]
ALLOWED_ROOTS = (REPO, Path.home().resolve(), Path(tempfile.gettempdir()).resolve())


def _option(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def _checked(value):
    """A path from the command line, resolved and refused if it leaves the allowed folders."""
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    if any(path == root or root in path.parents for root in ALLOWED_ROOTS):
        return path
    print(f"error: {value} is outside the folders this stand-in may touch", file=sys.stderr)
    sys.exit(2)


def _source(args):
    """The shift name inside the Analyst's prompt, or the folder name for a Fixer call."""
    prompt = _option(args, "--prompt") or ""
    if prompt.startswith("@"):
        given = _checked(prompt[1:])
        if given is not None and given.is_file():
            match = re.search(r'"source": "([^"]+?)(?:\.parquet)?"', given.read_text())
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


def _plan_gone():
    print(
        f"tirion: failed after 18s - no tool calls - session sess_{os.getpid():x}",
        file=sys.stderr,
    )
    print(
        "error: This Claude plan is unavailable. Check the session's provider and try again.",
        file=sys.stderr,
    )
    sys.exit(1)


def main():
    args = sys.argv[1:]
    analyst = "--output-last-message" in args
    role = "analyst" if analyst else "fixer"
    source = _source(args)
    probe = "smoke_" in (_option(args, "--cd") or "")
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
        _plan_gone()
    flag = os.environ.get("FAKE_TIRION_DOWN_FLAG")
    if flag and Path(flag).exists():
        if probe and os.environ.get("FAKE_TIRION_HEAL_ON_PROBE"):
            Path(flag).unlink()  # the plan works again from this check onwards
        else:
            _plan_gone()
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
        _checked(_option(args, "--output-last-message")).write_text(json.dumps(reply))
    else:
        _apply_fix(Path.cwd())
    if flag and analyst and source == os.environ.get("FAKE_TIRION_DOWN_AFTER"):
        Path(flag).touch()  # the provider goes down right after this source's analysis
    model = "claude-haiku-5-5" if analyst else "claude-sonnet-5-5"  # the night's role models
    print(f"tirion: completed in 1s - {model} - 10 input and 2 output tokens", file=sys.stderr)
    micros = int(os.environ.get("FAKE_TIRION_COST_MICROS", "250000"))
    result = {
        "schema_version": 1,
        "exit_code": 0,
        "usage": {"turn": {"estimated_usd_micros": micros}},
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
