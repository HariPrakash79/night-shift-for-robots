"""Controller: follow shortest paths, step aside when blocked, recharge when low."""

from robot_code.arrival import has_arrived
from robot_code.charging import ChargePolicy
from robot_code.docking import dock_speed
from robot_code.drive import COMMAND_TIMEOUT_S, quarter_turns
from robot_code.heading import current_heading
from robot_code.motion import reverse_out
from robot_code.navigation import Navigator
from simulator.interface import Cell, Command, Observation, WarehouseMap

SOFTWARE_VERSION = "1.0.0"


class GridController:
    """Controller for a single robot."""

    software_version = SOFTWARE_VERSION

    def __init__(self, warehouse: WarehouseMap, robot_id: int) -> None:
        self._bay = warehouse.charger_bays[robot_id % len(warehouse.charger_bays)]
        self._charger = ChargePolicy()
        self._navigator = Navigator(warehouse)

    def decide(self, observation: Observation) -> Command:
        """Choose the action for this tick."""
        charging = self._charger.update(observation)
        if observation.backout is not None:
            wheels = reverse_out(observation.backout.turn, observation.backout.speed_limit)
            return Command(charging=charging, wheels=wheels)
        goal = self._goal(observation)
        if observation.position == goal:
            self._navigator.reset()
            return Command(
                charging=charging,
                arrived=has_arrived(observation, goal),
                dock_speed=dock_speed(observation.mass_kg) if charging else 0.0,
            )
        move = self._navigator.next_move(observation, goal)
        turn = quarter_turns(move, current_heading(observation))
        return Command(turn=turn, charging=charging, hold_s=COMMAND_TIMEOUT_S)

    def _goal(self, observation: Observation) -> Cell:
        task = observation.task
        if self._charger.charging or task is None:
            return self._bay
        return task.dock if task.carrying else task.pick


def make_controller(warehouse: WarehouseMap, robot_id: int) -> GridController:
    """Entry point the simulator uses."""
    return GridController(warehouse, robot_id)
