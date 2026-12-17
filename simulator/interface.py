"""The only contract between the simulator and robot_code.

robot_code may import this module and nothing else from ``simulator``.
Everything here is immutable and describes only what a real robot could know.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

Cell = tuple[int, int]


class Move(Enum):
    """One step per tick; the value is the (dx, dy) offset."""

    WAIT = (0, 0)
    NORTH = (0, -1)
    SOUTH = (0, 1)
    WEST = (-1, 0)
    EAST = (1, 0)

    def __init__(self, dx: int, dy: int) -> None:
        self.dx = dx  # plain attributes: Enum.value is slow in the tick loop
        self.dy = dy


STEPS: tuple[Move, ...] = (Move.NORTH, Move.SOUTH, Move.WEST, Move.EAST)
# Heading index 0..3, clockwise from north.
HEADINGS: tuple[Move, ...] = (Move.NORTH, Move.EAST, Move.SOUTH, Move.WEST)


def step(cell: Cell, move: Move) -> Cell:
    """Return the cell reached by applying ``move`` to ``cell``."""
    return (cell[0] + move.dx, cell[1] + move.dy)


@dataclass(frozen=True, eq=False)
class WarehouseMap:
    """Static floor plan. Compared by identity so it is a cheap cache key."""

    width: int
    height: int
    shelves: frozenset[Cell]
    docks: tuple[Cell, ...]
    charger_bays: tuple[Cell, ...]
    pick_faces: tuple[Cell, ...]

    def is_open(self, cell: Cell) -> bool:
        """True if the cell is on the floor and not a shelf."""
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height and cell not in self.shelves


@dataclass(frozen=True)
class TaskView:
    """The pick task a robot is currently working on."""

    pick: Cell
    dock: Cell
    carrying: bool


@dataclass(frozen=True)
class Backout:
    """A request to reverse out of a drop dock before doing anything else."""

    turn: int  # +1 or -1: which way the robot must swing while reversing
    speed_limit: float


@dataclass(frozen=True)
class Observation:
    """What one robot senses at the start of one tick (one second)."""

    time: int
    robot_id: int
    position: Cell
    battery_pct: float | None
    task: TaskView | None
    occupied: frozenset[Cell]  # adjacent cells that are currently not free
    odometry: tuple[float, float]  # measured position
    imu: tuple[tuple[int, int], ...]  # (robot_id, heading) of every IMU on the power-on bus
    charger_contact: bool
    mass_kg: float
    backout: Backout | None


@dataclass(frozen=True)
class Command:
    """A robot's decision for one tick."""

    turn: int | None = None  # drive one cell, this many quarter turns clockwise; None: stay
    charging: bool = False  # True: do not give me new tasks, I am going to charge
    arrived: bool = False  # True: I am at my pick or drop point, start handling
    dock_speed: float = 0.0  # approach speed onto the charger contacts
    wheels: tuple[float, float] = (0.0, 0.0)  # (left, right), used while backing out
    hold_s: int = 1  # how long the drive keeps going if no newer command arrives


class RobotController(Protocol):
    """Implemented by robot_code; one instance per robot."""

    software_version: str

    def decide(self, observation: Observation) -> Command:
        """Choose the action for this tick. Must be deterministic."""
        ...


class ControllerFactory(Protocol):
    """Builds the controller for one robot."""

    def __call__(self, warehouse: WarehouseMap, robot_id: int) -> RobotController: ...
