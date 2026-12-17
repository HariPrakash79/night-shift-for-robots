"""Turn one shift of telemetry into numbers per robot, per hour and for the whole shift.

The result is an array shaped (metrics, robots, windows); the last window is the whole
shift. Hourly windows let a short disturbance stand out instead of being averaged away.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from simulator.metrics import NEEDED_COLUMNS, lost_ticks, task_table

WINDOW_S = 3600
# name -> +1 if higher is worse, -1 if lower is worse
METRICS = {
    "minutes_lost": 1,
    "tasks_per_hour": -1,
    "battery_pct_per_hour": 1,
    "motor_current_moving_a": 1,
    "motor_temp_c": 1,
    "docking_s_per_visit": 1,
    "sensor_jitter_c": 1,
}
COLUMNS = (*NEEDED_COLUMNS, "speed", "battery_pct", "motor_current", "motor_temp")


def load(path: Path) -> pd.DataFrame:
    """Read only what is needed, ordered by time then robot."""
    table = pq.read_table(path, columns=list(COLUMNS), read_dictionary=["task_state"])
    return table.to_pandas()


class _Windows:
    """Aggregates values by (robot, hour) and by robot."""

    def __init__(self, telemetry: pd.DataFrame, window_s: int) -> None:
        self.window_s = window_s
        self.seconds = int(telemetry["time"].max()) + 1
        self.robots = np.sort(telemetry["robot_id"].unique())
        self.hours = range((self.seconds + window_s - 1) // window_s)
        lengths = [min(window_s, self.seconds - hour * window_s) for hour in self.hours]
        self.lengths_h = np.array([*lengths, self.seconds]) / 3600

    def table(self, values: pd.Series, robot: pd.Series, time: pd.Series, how: str) -> np.ndarray:
        """(robots, hours + 1) array; NaN where there is nothing to aggregate."""
        hourly = values.groupby([robot, time // self.window_s]).agg(how).unstack()
        hourly = hourly.reindex(index=self.robots, columns=self.hours)
        whole = values.groupby(robot).agg(how).reindex(self.robots)
        return np.column_stack([hourly.to_numpy(float), whole.to_numpy(float)])


def _minutes_lost(telemetry: pd.DataFrame, windows: _Windows) -> np.ndarray:
    off_task = windows.table(lost_ticks(telemetry), telemetry["robot_id"], telemetry["time"], "sum")
    # A task's overrun is charged to its last seconds, when it was already late.
    tasks = task_table(telemetry)
    counts = tasks["overrun"].to_numpy()
    offsets = np.arange(counts.sum()) - np.repeat(counts.cumsum() - counts, counts)
    times = pd.Series(np.repeat(tasks["end"].to_numpy() - counts + 1, counts) + offsets)
    robots = pd.Series(np.repeat(tasks["robot_id"].to_numpy(), counts))
    overrun = windows.table(pd.Series(1, index=times.index), robots, times, "sum")
    return (np.nan_to_num(off_task) + np.nan_to_num(overrun)) / 60


def _tasks_per_hour(telemetry: pd.DataFrame, windows: _Windows) -> np.ndarray:
    done = (telemetry["task_state"] == "done").astype(int)
    counts = windows.table(done, telemetry["robot_id"], telemetry["time"], "sum")
    return counts / windows.lengths_h


def _battery_per_hour(telemetry: pd.DataFrame, windows: _Windows) -> np.ndarray:
    """Drop between one-minute medians, skipping minutes spent charging."""
    minute = (telemetry["time"] // 60).rename("minute")
    grouped = telemetry.assign(
        minute=minute, charging=telemetry["task_state"] == "charging"
    ).groupby(["robot_id", "minute"], sort=True)
    level = grouped["battery_pct"].median()
    charging = grouped["charging"].max()
    previous_charging = charging.groupby(level="robot_id").shift(fill_value=True)
    drop = -level.groupby(level="robot_id").diff()
    drop = drop.where(~charging & ~previous_charging.astype(bool)).reset_index()
    used = windows.table(drop["battery_pct"], drop["robot_id"], drop["minute"] * 60, "sum")
    return used / windows.lengths_h


def _docking_seconds(telemetry: pd.DataFrame, windows: _Windows) -> np.ndarray:
    docking = telemetry["task_state"] == "docking"
    started = docking & ~docking.groupby(telemetry["robot_id"]).shift(fill_value=False)
    visit = started.astype(int).groupby(telemetry["robot_id"]).cumsum()
    rows = telemetry.loc[docking, ["robot_id", "time"]].assign(visit=visit[docking])
    visits = rows.groupby(["robot_id", "visit"])["time"].agg(["min", "size"]).reset_index()
    return windows.table(visits["size"], visits["robot_id"], visits["min"], "mean")


def features(telemetry: pd.DataFrame, window_s: int = WINDOW_S) -> np.ndarray:
    """(metrics, robots, hours + 1), in the order of ``METRICS``."""
    windows = _Windows(telemetry, window_s)
    robot, time = telemetry["robot_id"], telemetry["time"]
    moving = telemetry["motor_current"].where(telemetry["speed"] > 0.5)
    jitter = telemetry["motor_temp"].groupby(robot).diff().abs()
    return np.stack(
        [
            _minutes_lost(telemetry, windows),
            _tasks_per_hour(telemetry, windows),
            _battery_per_hour(telemetry, windows),
            windows.table(moving, robot, time, "mean"),
            windows.table(telemetry["motor_temp"], robot, time, "mean"),
            _docking_seconds(telemetry, windows),
            windows.table(jitter, robot, time, "median"),
        ]
    )
