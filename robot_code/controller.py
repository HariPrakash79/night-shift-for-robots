"""Baseline controller: follow shortest paths, step aside when blocked, recharge when low."""

from collections import deque
from functools import lru_cache

from simulator.interface import STEPS, Cell, Command, Move, Observation, WarehouseMap, step

SOFTWARE_VERSION = "1.0.0"
CRITICAL_BATTERY = 15.0
IDLE_CHARGE_BELOW = 30.0
CHARGED_AT = 90.0
PATIENCE_TICKS = 3


@lru_cache(maxsize=1024)
def distances_to(warehouse: WarehouseMap, goal: Cell) -> dict[Cell, int]:
    """Breadth-first distance from every reachable open cell to ``goal``."""
    result = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for move in STEPS:
            neighbor = step(cell, move)
            if neighbor not in result and warehouse.is_open(neighbor):
                result[neighbor] = result[cell] + 1
                queue.append(neighbor)
    return result


class GridController:
    """Controller for a single robot."""

    software_version = SOFTWARE_VERSION

    def __init__(self, warehouse: WarehouseMap, robot_id: int) -> None:
        self._warehouse = warehouse
        self._bay = warehouse.charger_bays[robot_id % len(warehouse.charger_bays)]
        self._battery = 100.0
        self._charging = False
        self._stuck = 0

    def decide(self, observation: Observation) -> Command:
        """Choose the action for this tick."""
        self._update_charging(observation)
        goal = self._goal(observation)
        if observation.position == goal:
            self._stuck = 0
            return Command(Move.WAIT, self._charging)
        return Command(self._next_move(observation, goal), self._charging)

    def _update_charging(self, observation: Observation) -> None:
        if observation.battery_pct is not None:  # sensor dropouts keep the last value
            self._battery = observation.battery_pct
        limit = IDLE_CHARGE_BELOW if observation.task is None else CRITICAL_BATTERY
        if self._battery < limit:
            self._charging = True
        elif self._battery >= CHARGED_AT:
            self._charging = False

    def _goal(self, observation: Observation) -> Cell:
        task = observation.task
        if self._charging or task is None:
            return self._bay
        return task.dock if task.carrying else task.pick

    def _next_move(self, observation: Observation, goal: Cell) -> Move:
        distance = distances_to(self._warehouse, goal)
        here = observation.position
        free = [
            move
            for move in STEPS
            if step(here, move) in distance and step(here, move) not in observation.occupied
        ]
        closer = [move for move in free if distance[step(here, move)] < distance[here]]
        if closer:
            self._stuck = 0
            return closer[0]
        self._stuck += 1
        if self._stuck <= PATIENCE_TICKS or not free:
            return Move.WAIT
        # Deterministic "random" sidestep so that two robots do not mirror each other.
        return free[(observation.time * 5 + observation.robot_id * 3) % len(free)]


def make_controller(warehouse: WarehouseMap, robot_id: int) -> GridController:
    """Entry point the simulator uses."""
    return GridController(warehouse, robot_id)
