"""Turn simulation results into Parquet telemetry, one row per robot per second."""

import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from simulator.config import ZONE_ROBOTS
from simulator.engine import Error, SimResult, State

STATE_NAMES = pa.array([state.name.lower() for state in State])
ERROR_NAMES = pa.array([error.name for error in Error])
SENSOR_COLUMNS = ("speed", "battery_pct", "motor_current", "motor_temp")


DEFAULT_LOG_EVERY = 5


def keep_mask(result: SimResult, log_every: int) -> np.ndarray:
    """Which (tick, robot) rows to write: every Nth second, plus every error and state change."""
    if log_every < 1:
        raise ValueError("log_every must be at least 1 second")
    ticks = result.columns["x"].shape[0]
    state, error = result.columns["task_state"], result.columns["error_code"]
    keep = error != 0
    keep[1:] |= state[1:] != state[:-1]
    keep |= (np.arange(ticks) % log_every == 0)[:, None]
    return keep


def to_table(result: SimResult, log_every: int = 1) -> pa.Table:
    """Build telemetry ordered by time, then robot_id; ``log_every`` samples quiet seconds."""
    table = _full_table(result)
    if log_every == 1:
        return table
    return table.filter(pa.array(keep_mask(result, log_every).ravel()))


def _full_table(result: SimResult) -> pa.Table:
    ticks, robot_count = result.columns["x"].shape
    flat = {name: values.ravel() for name, values in result.columns.items()}
    task_id = flat["task_id"].astype(np.int32)
    data: dict[str, pa.Array] = {
        "time": pa.array(np.repeat(np.arange(ticks, dtype=np.int32), robot_count)),
        "robot_id": pa.array(np.tile(np.arange(robot_count, dtype=np.int16), ticks)),
        "x": pa.array(flat["x"].astype(np.int16)),
        "y": pa.array(flat["y"].astype(np.int16)),
        "heading": pa.array(flat["heading"].astype(np.int8)),
    }
    for name in SENSOR_COLUMNS:
        data[name] = pa.array(flat[name], mask=np.isnan(flat[name]))
    data["task_id"] = pa.array(task_id, mask=task_id < 0)
    data["task_state"] = STATE_NAMES.take(pa.array(flat["task_state"].astype(np.int8)))
    data["error_code"] = ERROR_NAMES.take(pa.array(flat["error_code"].astype(np.int8)))
    versions = pa.array(result.software_versions)
    data["software_version"] = versions.take(data["robot_id"])
    masses = np.array(result.masses_kg, dtype=np.float32)
    data["mass_kg"] = pa.array(np.tile(masses, ticks))
    data["zone"] = pa.array(np.tile(np.arange(robot_count, dtype=np.int8) // ZONE_ROBOTS, ticks))
    return pa.table(data)


def write_parquet(result: SimResult, path: Path, log_every: int = 1) -> int:
    """Write telemetry, creating parent directories; return the number of rows written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = to_table(result, log_every)
    pq.write_table(table, path, compression="zstd")
    return table.num_rows


def digest(result: SimResult) -> str:
    """Fingerprint of a run, independent of file format."""
    sha = hashlib.sha256()
    for name in sorted(result.columns):
        sha.update(name.encode())
        sha.update(np.ascontiguousarray(result.columns[name]).tobytes())
    sha.update("|".join(result.software_versions).encode())
    return sha.hexdigest()
