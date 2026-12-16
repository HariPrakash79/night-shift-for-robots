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
class Observation:
    """What one robot senses at the start of one tick (one second)."""

    time: int
    robot_id: int
    position: Cell
    battery_pct: float | None
    task: TaskView | None
    occupied: frozenset[Cell]  # adjacent cells currently holding another robot


@dataclass(frozen=True)
class Command:
    """A robot's decision for one tick."""

    move: Move = Move.WAIT
    charging: bool = False  # True: do not give me new tasks, I am going to charge


class RobotController(Protocol):
    """Implemented by robot_code; one instance per robot."""

    software_version: str

    def decide(self, observation: Observation) -> Command:
        """Choose the action for this tick. Must be deterministic."""
        ...


class ControllerFactory(Protocol):
    """Builds the controller for one robot."""

    def __call__(self, warehouse: WarehouseMap, robot_id: int) -> RobotController: ...
