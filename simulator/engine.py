"""The tick loop. The simulator owns truth; robot_code only proposes moves."""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from simulator import physics
from simulator.config import ZONE_ROBOTS, SimConfig, WearKind
from simulator.interface import (
    STEPS,
    Cell,
    Command,
    ControllerFactory,
    Move,
    Observation,
    RobotController,
    TaskView,
    WarehouseMap,
    step,
)
from simulator.layout import WIDTH, build_warehouse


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


class Error(IntEnum):
    """error_code values."""

    NONE = 0
    E_INVALID_MOVE = 1
    E_STUCK = 2
    E_OVERHEAT = 3
    E_BATTERY_EMPTY = 4


class Sensor(IntEnum):
    """Column order of the sensor noise arrays."""

    SPEED = 0
    BATTERY = 1
    CURRENT = 2
    TEMP = 3


NOISE_STD = (0.02, 0.1, 0.05, 0.3)
DIRTY_SENSOR_FACTOR = 5.0
MISSING_RATE = 0.01
TASKS_PER_TICK = 0.2
PICK_TICKS = 8
DROP_TICKS = 5
STUCK_TICKS = 30

# RNG stream ids: separate streams keep wear from shifting any random draw.
_NOISE, _MISSING, _ARRIVALS, _LOCATIONS, _INITIAL = range(5)

COLUMNS = (
    "x",
    "y",
    "speed",
    "battery_pct",
    "motor_current",
    "motor_temp",
    "task_id",
    "task_state",
    "error_code",
)


@dataclass
class Task:
    """One pick job."""

    task_id: int
    pick: Cell
    dock: Cell


@dataclass
class Robot:
    """Simulator-side bookkeeping for one robot."""

    robot_id: int
    position: Cell
    hardware: physics.Hardware
    controller: RobotController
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


@dataclass
class Zone:
    """One floor area with its own robots' positions and task queue."""

    occupied: set[Cell]
    queue: deque[Task]


@dataclass(frozen=True)
class SimResult:
    """Sensor readings and ground truth, shaped (ticks, robots); NaN means missing."""

    columns: dict[str, np.ndarray]
    software_versions: tuple[str, ...]
    tasks_released: int
    tasks_done: int


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng([seed, stream])


class Simulation:
    """One run of the fleet; use :func:`simulate`."""

    def __init__(self, config: SimConfig, factory: ControllerFactory) -> None:
        self.config = config
        robot_count = config.robot_count
        self.warehouse: WarehouseMap = build_warehouse()
        shape = (config.ticks, robot_count, len(Sensor))
        scale = np.tile(NOISE_STD, (robot_count, 1))
        for robot_id in range(robot_count):
            if config.has_wear(robot_id, WearKind.SENSOR):
                scale[robot_id] *= DIRTY_SENSOR_FACTOR
        self.noise = _rng(config.seed, _NOISE).standard_normal(shape) * scale
        self.missing = _rng(config.seed, _MISSING).random(shape) < MISSING_RATE
        per_zone = (config.ticks, config.zones)
        self.arrivals = _rng(config.seed, _ARRIVALS).random(per_zone) < TASKS_PER_TICK
        # One draw per tick and zone, so a task's location never depends on earlier arrivals.
        sizes = (len(self.warehouse.pick_faces), len(self.warehouse.docks))
        self.locations = _rng(config.seed, _LOCATIONS).integers(sizes, size=(*per_zone, 2))
        charge = _rng(config.seed, _INITIAL).uniform(60.0, 100.0, robot_count)
        self.robots = [self._new_robot(i, float(charge[i]), factory) for i in range(robot_count)]
        self.zones = [
            Zone({r.position for r in self.robots[first : first + ZONE_ROBOTS]}, deque())
            for first in range(0, robot_count, ZONE_ROBOTS)
        ]
        self.released = 0
        self.done = 0

    def _new_robot(self, robot_id: int, charge: float, factory: ControllerFactory) -> Robot:
        hardware = physics.Hardware(battery=charge)
        if self.config.has_wear(robot_id, WearKind.MOTOR):
            hardware.motor_factor = physics.WORN_MOTOR_FACTOR
        if self.config.has_wear(robot_id, WearKind.BATTERY):
            hardware.capacity = physics.WEAK_BATTERY_CAPACITY
        return Robot(
            robot_id,
            self._bay(robot_id),
            hardware,
            factory(self.warehouse, robot_id),
        )

    def _bay(self, robot_id: int) -> Cell:
        return self.warehouse.charger_bays[robot_id % ZONE_ROBOTS]

    def _zone(self, robot: Robot) -> Zone:
        return self.zones[robot.robot_id // ZONE_ROBOTS]

    def run(self) -> SimResult:
        """Run every tick and collect telemetry."""
        records: dict[str, list[float]] = {name: [] for name in COLUMNS}
        robot_count = self.config.robot_count
        for time in range(self.config.ticks):
            self._release_tasks(time)
            # Rotate who acts first so no robot always wins a contested cell.
            for offset in range(robot_count):
                self._advance(self.robots[(time + offset) % robot_count], time)
            for robot in self.robots:
                _record(records, robot, WIDTH * (robot.robot_id // ZONE_ROBOTS))
        return self._result(records)

    def _release_tasks(self, time: int) -> None:
        picks, docks = self.warehouse.pick_faces, self.warehouse.docks
        for index, zone in enumerate(self.zones):
            if not self.arrivals[time, index]:
                continue
            pick, dock = self.locations[time, index]
            zone.queue.append(Task(self.released, picks[pick], docks[dock]))
            self.released += 1

    def _advance(self, robot: Robot, time: int) -> None:
        robot.moved = False
        robot.error = Error.NONE
        hardware = robot.hardware
        robot.overheated = hardware.temp >= (
            physics.COOLED_C if robot.overheated else physics.OVERHEAT_C
        )
        robot.depleted = hardware.battery <= (physics.SERVICE_RESUME_PCT if robot.depleted else 0.0)
        if robot.depleted:  # service recharge where it stands
            robot.state, robot.error = State.CHARGING, Error.E_BATTERY_EMPTY
            hardware.tick(moving=False, loaded=False, charging=True)
        elif robot.overheated:
            robot.state, robot.error = State.FAULT, Error.E_OVERHEAT
            hardware.tick(moving=False, loaded=False, charging=False)
        else:
            self._act(robot, time)

    def _act(self, robot: Robot, time: int) -> None:
        queue = self._zone(robot).queue
        if robot.task is None and not robot.wants_charge and queue:
            robot.task = queue.popleft()
        command = robot.controller.decide(self._observe(robot, time))
        robot.wants_charge = command.charging
        self._move(robot, command)
        charging = (
            not robot.moved and command.charging and (robot.position == self._bay(robot.robot_id))
        )
        loaded = robot.carrying
        self._update_task(robot, command)
        if charging:
            robot.state = State.CHARGING
        robot.hardware.tick(robot.moved, loaded, charging)

    def _observe(self, robot: Robot, time: int) -> Observation:
        battery: float | None = None
        if not self.missing[time, robot.robot_id, Sensor.BATTERY]:
            noisy = robot.hardware.battery + self.noise[time, robot.robot_id, Sensor.BATTERY]
            battery = float(min(100.0, max(0.0, noisy)))
        task = None
        if robot.task is not None:
            task = TaskView(robot.task.pick, robot.task.dock, robot.carrying)
        occupied = self._zone(robot).occupied
        nearby = frozenset(
            cell for move in STEPS if (cell := step(robot.position, move)) in occupied
        )
        return Observation(time, robot.robot_id, robot.position, battery, task, nearby)

    def _move(self, robot: Robot, command: Command) -> None:
        if command.move is Move.WAIT:
            return
        target = step(robot.position, command.move)
        occupied = self._zone(robot).occupied
        if not self.warehouse.is_open(target) or target in occupied:
            robot.error = Error.E_INVALID_MOVE
            return
        occupied.remove(robot.position)
        occupied.add(target)
        robot.position = target
        robot.moved = True

    def _update_task(self, robot: Robot, command: Command) -> None:
        task = robot.task
        goal = None
        if task is not None:
            goal = task.dock if robot.carrying else task.pick
        if command.charging:
            goal = self._bay(robot.robot_id)
        working = task is not None and not command.charging
        at_goal = working and not robot.moved and robot.position == goal
        robot.dwell = robot.dwell + 1 if at_goal else 0

        if at_goal:
            robot.state = State.DROPPING if robot.carrying else State.PICKING
            self._finish_dwell(robot)
        elif command.charging:
            robot.state = State.TO_CHARGE
        elif task is not None:
            robot.state = State.TO_DROP if robot.carrying else State.TO_PICK
        else:
            robot.state = State.IDLE
        self._track_blocking(robot, wanted_elsewhere=goal is not None and robot.position != goal)

    def _finish_dwell(self, robot: Robot) -> None:
        if robot.dwell < (DROP_TICKS if robot.carrying else PICK_TICKS):
            return
        robot.dwell = 0
        if robot.carrying:
            robot.carrying, robot.state = False, State.DONE
            self.done += 1
        else:
            robot.carrying = True

    def _track_blocking(self, robot: Robot, wanted_elsewhere: bool) -> None:
        if robot.moved or not wanted_elsewhere:
            robot.blocked_ticks = 0
            return
        robot.blocked_ticks += 1
        robot.state = State.BLOCKED
        if robot.blocked_ticks >= STUCK_TICKS and robot.error is Error.NONE:
            robot.error = Error.E_STUCK

    def _result(self, records: dict[str, list[float]]) -> SimResult:
        shape = (self.config.ticks, self.config.robot_count)
        columns = {name: np.array(values).reshape(shape) for name, values in records.items()}
        sensed = {
            "speed": Sensor.SPEED,
            "battery_pct": Sensor.BATTERY,
            "motor_current": Sensor.CURRENT,
            "motor_temp": Sensor.TEMP,
        }
        for name, sensor in sensed.items():
            reading = columns[name] + self.noise[:, :, sensor]
            if sensor is not Sensor.TEMP:
                reading = np.clip(reading, 0.0, 100.0 if sensor is Sensor.BATTERY else None)
            reading[self.missing[:, :, sensor]] = np.nan
            columns[name] = reading.astype(np.float32)
        versions = tuple(robot.controller.software_version for robot in self.robots)
        return SimResult(columns, versions, self.released, self.done)


def _record(records: dict[str, list[float]], robot: Robot, offset_x: int) -> None:
    records["x"].append(robot.position[0] + offset_x)
    records["y"].append(robot.position[1])
    records["speed"].append(1.0 if robot.moved else 0.0)
    records["battery_pct"].append(robot.hardware.battery)
    records["motor_current"].append(robot.hardware.current)
    records["motor_temp"].append(robot.hardware.temp)
    records["task_id"].append(-1 if robot.task is None else robot.task.task_id)
    records["task_state"].append(robot.state)
    records["error_code"].append(robot.error)
    if robot.state is State.DONE:
        robot.task = None  # released only after the completion tick is recorded


def simulate(config: SimConfig, factory: ControllerFactory) -> SimResult:
    """Run the warehouse for ``config.ticks`` seconds."""
    return Simulation(config, factory).run()
