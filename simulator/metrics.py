"""Time lost, measured against what each route should have taken.

A task's expected time is the shortest route plus the handling time, so slow or
wandering robots count even when they are never formally blocked or faulted.
"""

from collections import deque
from functools import cache

import pandas as pd

from simulator.engine import DROP_TICKS, PICK_TICKS
from simulator.interface import STEPS, Cell, step
from simulator.layout import WIDTH, build_warehouse

OFF_DUTY_STATES = ("blocked", "fault", "to_charge", "charging", "docking")
NEEDED_COLUMNS = ("time", "robot_id", "x", "y", "task_id", "task_state")


@cache
def _distances(goal: Cell) -> dict[Cell, int]:
    warehouse = build_warehouse()
    result = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for move in STEPS:
            neighbor = step(cell, move)
            if neighbor not in result and warehouse.is_open(neighbor):
                result[neighbor] = result[cell] + 1
                queue.append(neighbor)
    return result


def _route(start: Cell, end: Cell) -> int:
    return _distances(end)[start]


def _expected_ticks(first: Cell, pick: Cell | None, dock: Cell | None, last: Cell) -> int:
    """Healthy duration of a task, or of as much of it as was completed."""
    if pick is None:
        return 1 + _route(first, last)
    if dock is None:
        return 1 + _route(first, pick) + PICK_TICKS + _route(pick, last)
    return 1 + _route(first, pick) + PICK_TICKS + _route(pick, dock) + DROP_TICKS


def _cells(rows: pd.DataFrame) -> dict[tuple[int, int], Cell]:
    """First zone-local position per (robot, task) among ``rows``."""
    first = rows.groupby(["robot_id", "task_id"], sort=False)[["x", "y"]].first()
    return {
        key: (int(x) % WIDTH, int(y))
        for key, x, y in zip(first.index, first["x"], first["y"], strict=True)
    }


def task_table(telemetry: pd.DataFrame) -> pd.DataFrame:
    """One row per (robot, task): when it ran and how many ticks it overran."""
    rows = telemetry.loc[telemetry["task_id"].notna(), list(NEEDED_COLUMNS)]
    rows = rows.sort_values("time", kind="stable")
    grouped = rows.groupby(["robot_id", "task_id"], sort=True)
    spans = grouped["time"].agg(["min", "max"])
    last = grouped[["x", "y"]].last()
    first = _cells(rows)
    picks = _cells(rows[rows["task_state"] == "picking"])
    docks = _cells(rows[rows["task_state"].isin(("dropping", "done"))])
    records = []
    for key, start, end, x, y in zip(
        spans.index, spans["min"], spans["max"], last["x"], last["y"], strict=True
    ):
        final = (int(x) % WIDTH, int(y))
        expected = _expected_ticks(first[key], picks.get(key), docks.get(key), final)
        overrun = max(0, int(end - start) + 1 - expected)
        records.append((int(key[0]), int(key[1]), int(start), int(end), overrun))
    return pd.DataFrame(records, columns=["robot_id", "task_id", "start", "end", "overrun"])


def lost_ticks(telemetry: pd.DataFrame) -> pd.Series:
    """Boolean-like per-row cost of time spent without a task, aligned with ``telemetry``."""
    idle_cost = telemetry["task_id"].isna() & telemetry["task_state"].isin(OFF_DUTY_STATES)
    backing = telemetry["task_state"] == "backing_out"
    # The first tick of backing out is the normal manoeuvre; anything longer is lost.
    continued = backing & backing.groupby(telemetry["robot_id"]).shift(fill_value=False)
    return (idle_cost | continued).astype(int)


def minutes_lost(telemetry: pd.DataFrame) -> pd.Series:
    """Minutes lost per robot_id; ``telemetry`` must be ordered by time."""
    robots = telemetry["robot_id"]
    off_task = lost_ticks(telemetry).groupby(robots).sum()
    overrun = task_table(telemetry).groupby("robot_id")["overrun"].sum()
    return off_task.add(overrun, fill_value=0) / 60
