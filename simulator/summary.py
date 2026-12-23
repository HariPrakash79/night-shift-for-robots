"""CLI: per-robot shift report computed from telemetry alone."""

import argparse
from collections.abc import Sequence

import pandas as pd
import pyarrow.parquet as pq

from simulator.metrics import NEEDED_COLUMNS, minutes_lost
from simulator.safepath import cli_path

EDGE_SAMPLES = 30


def battery_used(robot: pd.DataFrame) -> float:
    """Percentage points discharged, estimated from noisy readings.

    Summing tick-to-tick drops would accumulate sensor noise, so each stretch
    between recharges is measured from the medians of its first and last readings.
    """
    charging = robot["task_state"] == "charging"
    stretch = (charging != charging.shift()).cumsum()
    used = 0.0
    for _, readings in robot.loc[~charging].groupby(stretch[~charging])["battery_pct"]:
        values = readings.dropna()
        if len(values) >= 2:
            edge = min(EDGE_SAMPLES, len(values) // 2)
            used += max(0.0, values.iloc[:edge].median() - values.iloc[-edge:].median())
    return float(used)


def error_events(codes: pd.Series) -> int:
    """Count episodes, not seconds: a fault lasting a minute is one error."""
    return int(((codes != "NONE") & (codes != codes.shift())).sum())


def summarize(telemetry: pd.DataFrame) -> pd.DataFrame:
    """One row per robot."""
    rows = []
    ordered = telemetry.sort_values("time", kind="stable")
    lost = minutes_lost(ordered)
    for robot_id, robot in ordered.groupby("robot_id"):
        rows.append(
            {
                "robot_id": int(robot_id),
                "tasks_done": int((robot["task_state"] == "done").sum()),
                "minutes_lost": round(float(lost[robot_id]), 1),
                "battery_used_pct": round(battery_used(robot), 1),
                "errors": error_events(robot["error_code"]),
            }
        )
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=cli_path)
    args = parser.parse_args(argv)
    columns = [*NEEDED_COLUMNS, "battery_pct", "error_code"]
    report = summarize(pq.read_table(args.telemetry, columns=columns).to_pandas())
    print(report.to_string(index=False))
    totals = report.drop(columns="robot_id").sum()
    print(
        f"\nfleet: tasks_done={int(totals['tasks_done'])} "
        f"minutes_lost={totals['minutes_lost']:.1f} "
        f"battery_used_pct={totals['battery_used_pct']:.1f} errors={int(totals['errors'])}"
    )


if __name__ == "__main__":
    main()
