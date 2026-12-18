"""A plain-text digest of the telemetry around an incident, for the Analyst.

Only facts from the telemetry itself: how long each flagged robot spent in each state,
which errors it raised, and its longest stretches in one state, set beside the robots
that were not flagged.
"""

from pathlib import Path
from typing import Any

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
    return {"error_episodes": summary, "lead_in_to_first_errors": lead_ins}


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
    return {
        "seconds_between_rows": step,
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
