"""Robot state and the physical actions a command can trigger."""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

from simulator import physics
from simulator.interface import (
    HEADINGS,
    Backout,
    Cell,
    Command,
    RobotController,
    WarehouseMap,
    step,
)

DOCK_DISTANCE = 1.0
DOCK_RESISTANCE_PER_KG = 1 / 300
DOCK_STALL_WARNING_TICKS = 60
DOCK_STALL_RESCUE_TICKS = 900  # staff push the robot onto the contacts
BACKOUT_DISTANCE = 0.2
WRONG_TURN_TICKS = 20
PROTECTIVE_STOP_TICKS = 60
_EPSILON = 1e-9


class State(IntEnum):
    """task_state values."""

    IDLE = 0
    TO_PICK = 1
    PICKING = 2
    TO_DROP = 3
    DROPPING = 4
    DONE = 5
    TO_CHARGE = 6
    CHARGING = 7
    BLOCKED = 8
    FAULT = 9
    DOCKING = 10
    BACKING_OUT = 11


class Error(IntEnum):
    """error_code values."""

    NONE = 0
    E_INVALID_MOVE = 1
    E_STUCK = 2
    E_OVERHEAT = 3
    E_BATTERY_EMPTY = 4
    E_DOCK_STALL = 5
    E_BUMP = 6


@dataclass
class Task:
    """One pick job."""

    task_id: int
    pick: Cell
    dock: Cell


@dataclass
class Zone:
    """One floor area with its own robots' positions and task queue."""

    occupied: set[Cell]
    queue: deque[Task]
    closed: frozenset[Cell] = frozenset()


@dataclass
class Robot:
    """Simulator-side bookkeeping for one robot."""

    robot_id: int
    position: Cell
    hardware: physics.Hardware
    controller: RobotController
    mass_kg: float
    heading: int = 0
    task: Task | None = None
    carrying: bool = False
    dwell: int = 0
    wants_charge: bool = False
    blocked_ticks: int = 0
    overheated: bool = False
    depleted: bool = False
    moved: bool = False
    state: State = State.IDLE
    error: Error = Error.NONE
    last_command: Command = Command()
    last_command_time: int = 0
    stopped_until: int = 0
    contact_since: int | None = None
    dock_progress: float = 0.0
    dock_ticks: int = 0
    backout: Backout | None = None
    backout_progress: float = 0.0
    wrong_turn_ticks: int = 0


def drive(robot: Robot, zone: Zone, warehouse: WarehouseMap, turn: int) -> bool:
    """Turn and try to advance one cell; refuse anything that would collide."""
    robot.heading = (robot.heading + turn) % len(HEADINGS)
    target = step(robot.position, HEADINGS[robot.heading])
    if not warehouse.is_open(target) or target in zone.occupied or target in zone.closed:
        return False
    zone.occupied.remove(robot.position)
    zone.occupied.add(target)
    robot.position = target
    robot.moved = True
    return True


def undock(robot: Robot) -> None:
    """Forget any charger approach or contact."""
    robot.contact_since = None
    robot.dock_progress = 0.0
    robot.dock_ticks = 0


def dock(robot: Robot, speed: float, time: int) -> None:
    """Creep onto the contacts; too little speed for the mass means no progress."""
    if robot.contact_since is not None:
        return
    robot.dock_ticks += 1
    robot.dock_progress += max(0.0, speed - robot.mass_kg * DOCK_RESISTANCE_PER_KG)
    rescued = robot.dock_ticks >= DOCK_STALL_RESCUE_TICKS
    if rescued or robot.dock_progress >= DOCK_DISTANCE - _EPSILON:
        robot.contact_since = time
    elif robot.dock_ticks > DOCK_STALL_WARNING_TICKS:
        robot.error = Error.E_DOCK_STALL


def back_out(robot: Robot, command: Command) -> None:
    """Reverse out of a dock; swinging the wrong way costs a recovery manoeuvre."""
    assert robot.backout is not None
    if robot.wrong_turn_ticks:
        robot.wrong_turn_ticks -= 1
        if not robot.wrong_turn_ticks:
            _finish_backout(robot)
        return
    left, right = command.wheels
    speed = -(left + right) / 2
    if speed <= 0:
        return
    if (right - left) * robot.backout.turn < 0:
        robot.wrong_turn_ticks = WRONG_TURN_TICKS
        robot.error = Error.E_BUMP
        return
    robot.backout_progress += min(speed, robot.backout.speed_limit)
    if robot.backout_progress >= BACKOUT_DISTANCE - _EPSILON:
        _finish_backout(robot)


def _finish_backout(robot: Robot) -> None:
    robot.backout = None
    robot.backout_progress = 0.0
