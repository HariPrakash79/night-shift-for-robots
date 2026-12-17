"""Shortest-path driving with a sidestep when blocked."""

from collections import deque
from functools import lru_cache

from simulator.interface import STEPS, Cell, Move, Observation, WarehouseMap, step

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


class Navigator:
    """Path following state for one robot."""

    def __init__(self, warehouse: WarehouseMap) -> None:
        self._warehouse = warehouse
        self._stuck = 0

    def reset(self) -> None:
        """Call when the robot has reached its goal."""
        self._stuck = 0

    def next_move(self, observation: Observation, goal: Cell) -> Move:
        """Choose the next cell towards ``goal``."""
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
