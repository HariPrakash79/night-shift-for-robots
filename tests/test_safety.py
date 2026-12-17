"""Physical invariants, checked on a full shift and against a hostile controller."""

import numpy as np

from simulator.config import SimConfig
from simulator.engine import Error, SimResult, State, simulate
from simulator.interface import Command, Observation, WarehouseMap
from simulator.layout import WIDTH, build_warehouse


def assert_no_collisions(result: SimResult) -> None:
    x, y = result.columns["x"], result.columns["y"]
    cells = y * 1000 + x
    assert (np.diff(np.sort(cells, axis=1), axis=1) != 0).all(), "two robots share a cell"
    zones = (result.columns["x"].shape[1] + 19) // 20
    shelves = [
        sy * 1000 + sx + zone * WIDTH
        for sx, sy in build_warehouse().shelves
        for zone in range(zones)
    ]
    assert not np.isin(cells, shelves).any(), "robot inside a shelf"
    assert (np.abs(np.diff(x, axis=0)) + np.abs(np.diff(y, axis=0)) <= 1).all()
    swapped = (cells[1:, :, None] == cells[:-1, None, :]) & (
        cells[:-1, :, None] == cells[1:, None, :]
    )
    robot_count = result.columns["x"].shape[1]
    swapped &= ~np.eye(robot_count, dtype=bool)
    assert not swapped.any(), "robots passed through each other"


def test_healthy_shift_has_no_collisions(healthy_shift: SimResult) -> None:
    assert_no_collisions(healthy_shift)


def test_battery_readings_stay_in_range(healthy_shift: SimResult) -> None:
    battery = healthy_shift.columns["battery_pct"]
    assert np.nanmin(battery) >= 0
    assert np.nanmax(battery) <= 100


def test_healthy_shift_completes_most_tasks(healthy_shift: SimResult) -> None:
    assert healthy_shift.tasks_released > 5000
    assert healthy_shift.tasks_done / healthy_shift.tasks_released > 0.95
    done_rows = (healthy_shift.columns["task_state"] == State.DONE).sum()
    assert done_rows == healthy_shift.tasks_done


class Bulldozer:
    """Broken robot code that drives north forever."""

    software_version = "broken"

    def decide(self, observation: Observation) -> Command:
        return Command(turn=0)  # robots start facing north


def test_simulator_blocks_unsafe_moves_and_flags_them() -> None:
    def factory(warehouse: WarehouseMap, robot_id: int) -> Bulldozer:
        return Bulldozer()

    result = simulate(SimConfig(1, 200), factory)
    assert_no_collisions(result)
    codes = result.columns["error_code"]
    assert (codes == Error.E_INVALID_MOVE).any()
