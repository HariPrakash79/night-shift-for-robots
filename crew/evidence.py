"""A plain-text digest of the telemetry around an incident, for the Analyst.

Only facts from the telemetry itself: how long each flagged robot spent in each state,
which errors it raised, and its longest stretches in one state, set beside the robots
that were not flagged.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

COLUMNS = [
    "time",
    "robot_id",
    "task_state",
    "error_code",
    "task_id",
    "motor_current",
    "speed",
    "x",
    "y",
    "heading",
]
LONGEST_RUNS = 3
MAX_ROBOTS = 12
LEAD_IN_ROWS = 8
LEAD_IN_EPISODES = 2
CONTEXT_ROBOTS = 6
REFERENCE_ROBOTS = 10


def _run_lengths(robot: pd.DataFrame) -> np.ndarray:
    """For each row, seconds the robot has just been moving without changing heading.

    Needs one row per second; where rows are sampled the count restarts at every gap.
    """
    t = robot["time"].to_numpy()
    x, y = robot["x"].to_numpy(), robot["y"].to_numpy()
    heading = robot["heading"].to_numpy()
    lengths = np.zeros(len(robot), dtype=int)
    for i in range(1, len(robot)):
        moved = t[i] - t[i - 1] == 1 and (x[i] != x[i - 1] or y[i] != y[i - 1])
        if moved:
            same = heading[i] == heading[i - 1]
            lengths[i] = lengths[i - 1] + 1 if same else 1
    return lengths


def _straight_stops(lengths: np.ndarray) -> np.ndarray:
    """Length of every straight drive, taken where it ended."""
    ended = np.append(lengths[1:] != lengths[:-1] + 1, True) & (lengths > 0)
    return lengths[ended]


def _spread(values: np.ndarray) -> dict[str, float]:
    if not len(values):
        return {}
    return {
        "drives": len(values),
        "median_s": float(np.median(values)),
        "p99_s": float(np.percentile(values, 99)),
        "max_s": int(values.max()),
    }


def _episodes(robot: pd.DataFrame) -> list[tuple[int, str, int]]:
    """(first row index, error code, rows) for each unbroken run of one error code."""
    codes = robot["error_code"].astype(str).to_numpy()
    found: list[tuple[int, str, int]] = []
    start = 0
    for index in range(1, len(codes) + 1):
        if index == len(codes) or codes[index] != codes[start]:
            if codes[start] != "NONE":
                found.append((start, codes[start], index - start))
            start = index
    return found


def _error_episodes(robot: pd.DataFrame, step: int) -> dict[str, Any]:
    """How many separate episodes of each error, how long they last, and what led into them."""
    robot = robot.reset_index(drop=True)
    episodes = _episodes(robot)
    by_code: dict[str, list[int]] = {}
    for _, code, rows in episodes:
        by_code.setdefault(code, []).append(rows * step)
    summary = {
        code: {
            "episodes": len(lengths),
            "median_seconds": int(pd.Series(lengths).median()),
            "max_seconds": max(lengths),
        }
        for code, lengths in by_code.items()
    }
    lengths = _run_lengths(robot)
    context: dict[str, dict[str, Any]] = {}
    for code in by_code:
        starts = [first for first, c, _ in episodes if c == code]
        before = [robot.loc[i - 1, "task_state"] for i in starts if i > 0]
        context[code] = {
            "state_in_the_row_before": {
                str(k): int(v) for k, v in pd.Series(before).astype(str).value_counts().items()
            },
            "straight_drive_ending_at_the_row_before": _spread(
                np.array([lengths[i - 1] for i in starts if i > 0 and lengths[i - 1] > 0])
            ),
        }
    lead_ins = []
    for first, code, rows in episodes[:LEAD_IN_EPISODES]:
        before = robot.iloc[max(0, first - LEAD_IN_ROWS) : first]
        after = robot.iloc[first + rows : first + rows + 1]
        lead_ins.append(
            {
                "error": code,
                "starts_at_s": int(robot.loc[first, "time"]),
                "rows_before": [_row(r) for r in before.itertuples()],
                "first_row_with_error": _row(next(robot.iloc[first : first + 1].itertuples())),
                "row_after_error_ends": [_row(r) for r in after.itertuples()],
            }
        )
    return {
        "error_episodes": summary,
        "what_precedes_each_error": context,
        "lead_in_to_first_errors": lead_ins,
    }


def _row(row: Any) -> str:
    """One telemetry row as short text."""
    return (
        f"t={int(row.time)} {row.task_state} at ({int(row.x)},{int(row.y)}) "
        f"heading={int(row.heading)} speed={row.speed:.0f} error={row.error_code}"
    )


def _step(times: pd.Series) -> int:
    """Seconds between samples. Event rows fall between samples, but only a sampled second
    has a row for every robot, so the spacing of those seconds is the sampling step."""
    counts = times.value_counts()
    sampled = counts[counts == counts.max()].index.sort_values()
    return int(sampled.to_series().diff().median()) if len(sampled) > 1 else 1


def _state_seconds(frame: pd.DataFrame, step: int) -> pd.DataFrame:
    counts = frame.groupby(["robot_id", "task_state"], observed=True).size().unstack(fill_value=0)
    return counts * step


def _longest_runs(robot: pd.DataFrame, step: int) -> list[dict[str, Any]]:
    states = robot["task_state"].astype(str).to_numpy()
    times = robot["time"].to_numpy()
    runs: list[dict[str, Any]] = []
    start = 0
    for index in range(1, len(states) + 1):
        if index == len(states) or states[index] != states[start]:
            runs.append(
                {
                    "state": states[start],
                    "start_s": int(times[start]),
                    "seconds": int(times[index - 1] - times[start]) + step,
                }
            )
            start = index
    skip = {"idle"}
    runs = [run for run in runs if run["state"] not in skip]
    return sorted(runs, key=lambda run: -run["seconds"])[:LONGEST_RUNS]


def _errors(frame: pd.DataFrame) -> dict[str, int]:
    shown = frame.loc[frame["error_code"] != "NONE", "error_code"].astype(str)
    return {str(code): int(count) for code, count in shown.value_counts().items()}


def digest(shift: Path, robot_ids: list[int]) -> dict[str, Any]:
    """Facts about the flagged robots, and the same facts for the others as a median."""
    frame = pq.read_table(shift, columns=COLUMNS, read_dictionary=["task_state"]).to_pandas()
    frame = frame.sort_values("time", kind="stable")
    step = _step(frame["time"])
    flagged = sorted(robot_ids)[:MAX_ROBOTS]
    seconds = _state_seconds(frame, step)
    others = seconds.drop(index=[r for r in robot_ids if r in seconds.index])
    moving = frame["speed"] > 0.5
    robots = []
    for position, robot_id in enumerate(flagged):
        mine = frame[frame["robot_id"] == robot_id]
        episodes = _error_episodes(mine, step)
        if position >= CONTEXT_ROBOTS:  # the lead-in traces are long; keep them for a few
            episodes.pop("lead_in_to_first_errors")
        robots.append(
            {
                "robot_id": robot_id,
                "state_seconds": {k: int(v) for k, v in seconds.loc[robot_id].items() if v},
                "error_rows": _errors(mine),
                **episodes,
                "longest_non_idle_stretches": _longest_runs(mine, step),
                "tasks_done": int((mine["task_state"] == "done").sum()),
                "mean_motor_current_moving_a": round(
                    float(mine.loc[moving[mine.index], "motor_current"].mean()), 3
                ),
            }
        )
    reference = [
        _straight_stops(_run_lengths(frame[frame["robot_id"] == r]))
        for r in others.index[:REFERENCE_ROBOTS]
    ]
    return {
        "seconds_between_rows": step,
        "straight_drives_of_unflagged_robots": _spread(
            np.concatenate(reference) if reference else np.array([])
        ),
        "shift_seconds": int(frame["time"].max()) + step,
        "flagged_robots": robots,
        "median_unflagged_robot_state_seconds": {
            k: int(v) for k, v in others.median().items() if v
        },
        "unflagged_robots_with_errors": {
            "count": int(
                frame.loc[
                    (frame["error_code"] != "NONE") & ~frame["robot_id"].isin(robot_ids),
                    "robot_id",
                ].nunique()
            ),
            "of": int(others.shape[0]),
        },
    }
