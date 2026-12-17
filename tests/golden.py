"""A fixed controller and scenario, independent of robot_code, for pinning engine output.

It lives in its own module so that spawned worker processes can import it.
"""

from simulator.config import SimConfig, WearKind
from simulator.interface import HEADINGS, STEPS, Command, Observation, WarehouseMap, step
from simulator.scenario import Closure, Scenario


class Greedy:
    """Steps towards its goal without any path search."""

    software_version = "golden"

    def __init__(self, warehouse: WarehouseMap, robot_id: int) -> None:
        self._warehouse = warehouse
        self._bay = warehouse.charger_bays[robot_id % len(warehouse.charger_bays)]

    def decide(self, observation: Observation) -> Command:
        task = observation.task
        charging = observation.battery_pct is not None and observation.battery_pct < 60
        goal = self._bay
        if task is not None and not charging:
            goal = task.dock if task.carrying else task.pick
        here = observation.position
        if observation.backout is not None:
            return Command(wheels=(-0.2, -0.2), charging=charging)
        if here == goal:
            return Command(charging=charging, arrived=True, dock_speed=1.0)
        free = [
            move
            for move in STEPS
            if self._warehouse.is_open(step(here, move))
            and step(here, move) not in observation.occupied
        ]
        if not free:
            return Command(charging=charging)
        closer = [m for m in free if _distance(step(here, m), goal) < _distance(here, goal)]
        wander = observation.time // 3 + observation.robot_id
        move = closer[0] if closer and wander % 5 else free[wander % len(free)]
        heading = dict(observation.imu)[observation.robot_id]
        turn = (HEADINGS.index(move) - heading) % len(HEADINGS)
        return Command(turn=turn, charging=charging, hold_s=3)


def _distance(first: tuple[int, int], second: tuple[int, int]) -> int:
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def golden_config() -> SimConfig:
    """Three zones (the last one partial) with every kind of condition switched on."""
    scenario = Scenario(
        busy=((200, 500),),
        closures=(Closure(100, 700, 1, ((4, 6), (5, 6))),),
        heavy=frozenset({2, 22}),
        fast_chargers=frozenset({1, 21}),
        narrow_docks=frozenset({(0, 2)}),
        weak_link=frozenset({5, 25, 41}),
        boot_groups=((6, 7, 8), (26, 27)),
        odometry_offset=frozenset({9}),
    )
    wear = ((3, WearKind.MOTOR), (27, WearKind.BATTERY), (44, WearKind.SENSOR))
    return SimConfig(11, 1200, wear, 45, scenario)
