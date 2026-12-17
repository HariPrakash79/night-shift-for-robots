"""Speed-ups must not change results; long runs report progress and stop when frozen."""

import io
from pathlib import Path

import numpy as np
import pytest
from golden import Greedy, golden_config

from simulator import parallel, run
from simulator.config import SimConfig
from simulator.engine import SimResult, simulate
from simulator.interface import Command, Observation, WarehouseMap
from simulator.parallel import run_zones
from simulator.progress import Board, StalledRunError, Watch
from simulator.scenario import Scenario
from simulator.telemetry import digest

# Recorded from the engine as it was before zones could run in parallel.
GOLDEN_DIGEST = "fd9c10a135fa4ce02fe3c9e79979da5958e0811c95cbb592858b4c022ac04394"


class Statue:
    """Never moves."""

    software_version = "statue"

    def __init__(self, warehouse: WarehouseMap, robot_id: int) -> None:
        pass

    def decide(self, observation: Observation) -> Command:
        return Command()


def _assert_equal(first: SimResult, second: SimResult) -> None:
    for name, values in first.columns.items():
        assert values.dtype == second.columns[name].dtype, name
        np.testing.assert_array_equal(values, second.columns[name], err_msg=name)
    assert (first.software_versions, first.masses_kg) == (
        second.software_versions,
        second.masses_kg,
    )
    assert (first.tasks_released, first.tasks_done) == (second.tasks_released, second.tasks_done)


def test_serial_parallel_and_the_old_engine_agree() -> None:
    serial = simulate(golden_config(), Greedy)
    assert digest(serial) == GOLDEN_DIGEST
    out = io.StringIO()
    split = run_zones(golden_config(), Greedy, workers=3, out=out)
    _assert_equal(serial, split)
    assert "simulated 0:20:00 of 0:20:00 | real" in out.getvalue()
    assert "left" in out.getvalue()


@pytest.mark.parametrize("workers", [1, 2])
def test_a_frozen_fleet_is_stopped_after_five_minutes(workers: int) -> None:
    with pytest.raises(StalledRunError, match="from t=0s to t=299s"):
        run_zones(SimConfig(1, 900, robot_count=40), Statue, workers=workers)


def test_the_stall_limit_needs_the_whole_fleet_to_stand_still() -> None:
    board = Board.local(10, 2)
    for tick in range(10):
        board.report(0, tick, tick % 3 == 0)  # one zone still moving now and then
        board.report(1, tick, False)
    Watch(board, 3, None).poll()
    with pytest.raises(StalledRunError):
        Watch(board, 2, None).poll()
    Watch(board, None, None).poll()


def test_zones_that_share_a_sensor_bus_stay_in_one_process(monkeypatch) -> None:
    monkeypatch.setattr(parallel, "_run_parallel", None)  # calling it would fail
    linked = SimConfig(1, 60, robot_count=40, scenario=Scenario(boot_groups=((1, 21),)))
    run_zones(linked, Greedy, workers=2)


def test_the_command_line_reports_a_stall(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(run, "make_controller", Statue)
    with pytest.raises(SystemExit, match="stopped: no robot moved"):
        run.main(
            [
                "--seed",
                "1",
                "--hours",
                "0.2",
                "--robots",
                "20",
                "--out",
                str(tmp_path / "a"),
                "--log",
                str(tmp_path / "log.jsonl"),
            ]
        )
