"""The simulator's physical rules, driven by hand-written commands."""

import numpy as np
from test_safety import assert_no_collisions

from robot_code.controller import make_controller
from simulator.actions import (
    DOCK_STALL_RESCUE_TICKS,
    WRONG_TURN_TICKS,
    Robot,
    back_out,
    dock,
)
from simulator.config import SimConfig
from simulator.engine import Error, SimResult, State, simulate
from simulator.interface import Backout, Command, Observation, WarehouseMap
from simulator.physics import Hardware
from simulator.scenario import Closure, Scenario


class Scripted:
    """Sends one fixed command and remembers what it was told."""

    software_version = "scripted"

    def __init__(self, command: Command) -> None:
        self.command = command
        self.seen: list[Observation] = []

    def decide(self, observation: Observation) -> Command:
        self.seen.append(observation)
        return self.command


def _run(command: Command, scenario: Scenario, ticks: int = 120, robots: int = 2):
    fleet: list[Scripted] = []

    def factory(warehouse: WarehouseMap, robot_id: int) -> Scripted:
        fleet.append(Scripted(command))
        return fleet[-1]

    result = simulate(SimConfig(1, ticks, robot_count=robots, scenario=scenario), factory)
    return result, fleet


def _robot(mass_kg: float = 30.0) -> Robot:
    return Robot(0, (0, 0), Hardware(battery=50.0), Scripted(Command()), mass_kg)


def test_docking_needs_enough_speed_for_the_mass() -> None:
    light = _robot()
    for time in range(10):
        dock(light, 0.2, time)
    assert light.contact_since == 9

    heavy = _robot(60.0)
    for time in range(DOCK_STALL_RESCUE_TICKS - 1):
        dock(heavy, 0.2, time)
    assert heavy.contact_since is None and heavy.error is Error.E_DOCK_STALL
    dock(heavy, 0.2, DOCK_STALL_RESCUE_TICKS)
    assert heavy.contact_since == DOCK_STALL_RESCUE_TICKS


def test_backing_out_penalises_the_wrong_swing() -> None:
    robot = _robot()
    robot.backout = Backout(turn=1, speed_limit=0.5)
    back_out(robot, Command())  # not reversing: nothing happens
    assert robot.backout is not None
    back_out(robot, Command(wheels=(-0.1, -0.3)))
    assert robot.error is Error.E_BUMP
    for _ in range(WRONG_TURN_TICKS):
        back_out(robot, Command())
    assert robot.backout is None

    robot.backout = Backout(turn=1, speed_limit=0.5)
    back_out(robot, Command(wheels=(-0.3, -0.1)))
    assert robot.backout is None


def test_commands_only_persist_while_their_hold_time_lasts() -> None:
    weak = Scenario(weak_link=frozenset({0}))
    stopped, _ = _run(Command(turn=2, hold_s=1), weak, ticks=600)
    holding, _ = _run(Command(turn=2, hold_s=30), weak, ticks=600)
    assert not (stopped.columns["error_code"] == Error.E_BUMP).any()
    assert (holding.columns["error_code"] == Error.E_BUMP).any()


def test_closed_cells_refuse_entry() -> None:
    above_bays = tuple((x, 22) for x in range(32))
    closure = Scenario(closures=(Closure(0, 100, 0, above_bays),))
    result, fleet = _run(Command(turn=0), closure, ticks=50)
    assert (result.columns["y"] == 23).all()
    assert (6, 22) in fleet[0].seen[0].occupied


def test_busy_periods_halve_speed_and_add_orders() -> None:
    quiet, _ = _run(Command(turn=0), Scenario(), ticks=4)
    busy, _ = _run(Command(turn=0), Scenario(busy=((0, 4),)), ticks=4)
    assert quiet.columns["y"][-1, 0] < busy.columns["y"][-1, 0]
    long_quiet, _ = _run(Command(), Scenario(), ticks=2000)
    long_busy, _ = _run(Command(), Scenario(busy=((0, 2000),)), ticks=2000)
    assert long_busy.tasks_released > 1.5 * long_quiet.tasks_released


def test_sensors_reflect_the_conditions() -> None:
    scenario = Scenario(heavy=frozenset({1}), boot_groups=((1, 0),), odometry_offset=frozenset({1}))
    result, fleet = _run(Command(), scenario, ticks=2)
    first, second = fleet[0].seen[0], fleet[1].seen[0]
    assert [robot for robot, _ in first.imu] == [0, 1]
    assert (first.mass_kg, second.mass_kg) == (30.0, 60.0)
    assert first.odometry == first.position
    assert second.odometry != second.position
    assert result.masses_kg == (30.0, 60.0)


def _everything() -> Scenario:
    return Scenario(
        busy=((600, 1200),),
        closures=(Closure(300, 900, 0, ((4, 10), (5, 10))),),
        heavy=frozenset({1, 2}),
        fast_chargers=frozenset({3, 4}),
        narrow_docks=frozenset({(0, 2), (0, 5)}),
        weak_link=frozenset({5}),
        boot_groups=((6, 7, 8),),
        odometry_offset=frozenset({9}),
    )


def _hostile_day() -> SimResult:
    config = SimConfig(1, 3 * 3600, robot_count=20, scenario=_everything())
    return simulate(config, make_controller)


def test_all_conditions_together_stay_safe_and_repeatable() -> None:
    first, second = _hostile_day(), _hostile_day()
    assert_no_collisions(first)
    assert (first.columns["task_state"] == State.DOCKING).any()
    battery = first.columns["battery_pct"]
    assert np.nanmin(battery) >= 0 and np.nanmax(battery) <= 100
    for name, values in first.columns.items():
        np.testing.assert_array_equal(values, second.columns[name])
