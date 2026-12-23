"""CLI: report which numbers in a shift are off, as facts without a cause.

python -m crew.watcher data/incidents/incident_07.parquet --out runs/incident_07/
"""

import argparse
import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from crew.features import METRICS, features, load
from crew.profile import PROFILE_PATH, SIGNS, Profile, compare, scores
from simulator.safepath import cli_path

NAMES = list(METRICS)
LOST = NAMES.index("minutes_lost")


def _span(window: int, profile: Profile, seconds: int) -> dict[str, int]:
    window = int(window)  # NumPy integers are not JSON serializable
    if window == profile.own.shape[2] - 1:
        return {"start_s": 0, "end_s": seconds}
    start = window * profile.window_s
    return {"start_s": start, "end_s": min(seconds, start + profile.window_s)}


def _covering(windows: list[int], profile: Profile, seconds: int) -> dict[str, int]:
    """The span of the flagged hours; the whole shift if only the shift total is off."""
    hours = [w for w in windows if w < profile.own.shape[2] - 1] or windows
    return {
        "start_s": _span(min(hours), profile, seconds)["start_s"],
        "end_s": _span(max(hours), profile, seconds)["end_s"],
    }


def _number(value: float) -> float:
    return round(float(value), 3)


def judge(values: np.ndarray, profile: Profile, seconds: int) -> dict[str, Any]:
    """Compare one shift's features with the healthy profile."""
    if values.shape != profile.own.shape:
        raise ValueError(f"shift shape {values.shape} does not match profile {profile.own.shape}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # windows with no docking visit
        delta, fleet = compare(values, profile.own)
    score = scores(delta, fleet, profile.own_scale, profile.peer_scale)
    robot_hits = score > profile.limit[:, None, :]
    robots = []
    for robot in np.flatnonzero(robot_hits.any(axis=(0, 2))):
        hits = np.argwhere(robot_hits[:, robot, :])
        off = [
            {
                "metric": NAMES[metric],
                "window": _span(window, profile, seconds),
                "value": _number(values[metric, robot, window]),
                "own_usual": _number(profile.own[metric, robot, window]),
                "above_own_usual": _number(delta[metric, robot, window]),
                "above_peers": _number(delta[metric, robot, window] - fleet[metric, 0, window]),
            }
            for metric, window in hits
        ]
        robots.append(
            {
                "robot_id": int(robot),
                "time_window": _covering([int(w) for _, w in hits], profile, seconds),
                "minutes_lost": _number(values[LOST, robot, -1]),
                "minutes_lost_above_usual": _number(delta[LOST, robot, -1]),
                "off": off,
            }
        )
    return _report(robots, _fleet_hits(fleet, profile, seconds), delta, profile, seconds)


def _fleet_hits(fleet: np.ndarray, profile: Profile, seconds: int) -> list[dict[str, Any]]:
    hits = np.argwhere((SIGNS * fleet)[:, 0, :] > profile.fleet_limit)
    return [
        {
            "metric": NAMES[metric],
            "window": _span(window, profile, seconds),
            "median_robot_above_usual": _number(fleet[metric, 0, window]),
        }
        for metric, window in hits
    ]


def _report(robots, fleet, delta, profile: Profile, seconds: int) -> dict[str, Any]:
    spans = [r["time_window"] for r in robots] + [f["window"] for f in fleet]
    window = None
    if spans:
        window = {
            "start_s": min(s["start_s"] for s in spans),
            "end_s": max(s["end_s"] for s in spans),
        }
    return {
        "flagged": bool(spans),
        "time_window": window,
        "robot_ids": [r["robot_id"] for r in robots],
        "fleet_minutes_lost_above_usual": _number(np.nansum(delta[LOST, :, -1])),
        "robots": robots,
        "fleet": fleet,
    }


def watch(shift: Path, profile: Profile, out: Path) -> dict[str, Any]:
    """Write ``out``/incident.json and return its contents."""
    telemetry = load(shift)
    seconds = int(telemetry["time"].max()) + 1
    report = {
        "source": shift.name,
        **judge(features(telemetry, profile.window_s), profile, seconds),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "incident.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Report what is unusual in one shift.")
    parser.add_argument("shift", type=cli_path)
    parser.add_argument("--out", type=cli_path, required=True)
    parser.add_argument("--profile", type=cli_path, default=PROFILE_PATH)
    args = parser.parse_args(argv)
    if not args.profile.is_file():
        parser.error(f"no profile at {args.profile}; run: python -m crew.profile data/baseline/")
    report = watch(args.shift, Profile.read(args.profile), args.out)
    print(
        f"{report['source']}: flagged={report['flagged']} robots={len(report['robot_ids'])} "
        f"fleet_findings={len(report['fleet'])}"
    )


if __name__ == "__main__":
    main()
