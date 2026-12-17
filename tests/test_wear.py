import ast
from pathlib import Path

import numpy as np

from robot_code.controller import make_controller
from simulator.config import SimConfig, WearKind
from simulator.engine import Error, SimResult, simulate
from simulator.summary import summarize
from simulator.telemetry import to_table

ROBOT = 4
TWO_HOURS = 2 * 3600
ROOT = Path(__file__).resolve().parents[1]


def _worn(kind: WearKind, ticks: int = TWO_HOURS) -> SimResult:
    return simulate(SimConfig(1, ticks, ((ROBOT, kind),), robot_count=20), make_controller)


def _moving_mean(result: SimResult, column: str) -> float:
    moving = result.columns["speed"][:, ROBOT] > 0.5
    return float(np.nanmean(result.columns[column][moving, ROBOT]))


def test_worn_motor_draws_more_current_and_heats_at_same_speed(
    healthy_two_hours: SimResult,
) -> None:
    worn = _worn(WearKind.MOTOR)
    assert abs(_moving_mean(worn, "speed") - _moving_mean(healthy_two_hours, "speed")) < 0.01
    assert _moving_mean(worn, "motor_current") > 1.3 * _moving_mean(
        healthy_two_hours, "motor_current"
    )
    assert _moving_mean(worn, "motor_temp") > _moving_mean(healthy_two_hours, "motor_temp") + 5


def test_weak_battery_drains_faster(healthy_two_hours: SimResult) -> None:
    def used(result: SimResult) -> float:
        report = summarize(to_table(result).to_pandas())
        return float(report.loc[report["robot_id"] == ROBOT, "battery_used_pct"].iloc[0])

    assert used(_worn(WearKind.BATTERY)) > 1.3 * used(healthy_two_hours)


def test_dirty_sensor_is_noisier_without_changing_hardware(
    healthy_two_hours: SimResult,
) -> None:
    dirty = _worn(WearKind.SENSOR)

    def jitter(result: SimResult, column: str) -> float:
        # Median ignores the large steps when a motor starts or stops.
        return float(np.nanmedian(np.abs(np.diff(result.columns[column][:, ROBOT]))))

    for column in ("speed", "motor_current", "motor_temp", "battery_pct"):
        assert jitter(dirty, column) > 2 * jitter(healthy_two_hours, column), column


def test_about_one_percent_of_sensor_values_are_missing(healthy_two_hours: SimResult) -> None:
    for column in ("speed", "battery_pct", "motor_current", "motor_temp"):
        assert 0.008 < np.isnan(healthy_two_hours.columns[column]).mean() < 0.012


def test_severe_heat_and_empty_battery_are_handled() -> None:
    from simulator import physics  # noqa: PLC0415

    original = physics.OVERHEAT_C, physics.COOLED_C, physics.DRAIN_PCT_PER_AMP
    physics.OVERHEAT_C, physics.COOLED_C, physics.DRAIN_PCT_PER_AMP = 40.0, 30.0, 0.2
    try:
        result = simulate(SimConfig(1, 3600, robot_count=20), make_controller)
    finally:
        physics.OVERHEAT_C, physics.COOLED_C, physics.DRAIN_PCT_PER_AMP = original
    codes = result.columns["error_code"]
    assert (codes == Error.E_OVERHEAT).any()
    assert (codes == Error.E_BATTERY_EMPTY).any()
    assert np.nanmin(result.columns["battery_pct"]) >= 0


def test_robot_code_only_imports_the_interface() -> None:
    for path in (ROOT / "robot_code").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                if name.split(".")[0] == "simulator":
                    assert name == "simulator.interface", f"{path.name} imports {name}"
