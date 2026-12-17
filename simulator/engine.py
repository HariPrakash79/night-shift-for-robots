"""The tick loop. The simulator owns truth; robot_code only proposes commands."""

from array import array
from bisect import bisect_left
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np

from simulator import physics
from simulator.actions import (
    PROTECTIVE_STOP_TICKS,
    Error,
    Robot,
    State,
    Task,
    Zone,
    back_out,
    dock,
    drive,
    undock,
)
from simulator.config import ZONE_ROBOTS, SimConfig, WearKind
from simulator.interface import (
    STEPS,
    Backout,
    Cell,
    Command,
    ControllerFactory,
    Observation,
    TaskView,
    WarehouseMap,
    step,
)
from simulator.layout import WIDTH, build_warehouse


class Sensor(IntEnum):
    """Column order of the sensor noise arrays."""

    SPEED = 0
    BATTERY = 1
    CURRENT = 2
    TEMP = 3


NOISE_STD = (0.02, 0.1, 0.05, 0.3)
DIRTY_SENSOR_FACTOR = 5.0
MISSING_RATE = 0.01
TASKS_PER_TICK = 0.2  # per zone
BUSY_FACTOR = 2.0
PICK_TICKS = 8
DROP_TICKS = 5
STUCK_TICKS = 30
LINK_DROP_RATE = 0.01
LINK_DROP_TICKS = 6
PLUG_IN_BUMP_PCT = 70.0
PLUG_IN_BUMP_TICKS = 90
NARROW_DOCK_SPEED = 0.05
OPEN_DOCK_SPEED = 0.5
ODOMETRY_OFFSET = (0.2, 0.1)

# RNG stream ids: separate streams keep wear and conditions from shifting any random draw.
_NOISE, _MISSING, _ARRIVALS, _LOCATIONS, _INITIAL, _LINK = range(6)

COLUMNS = (
    "x",
    "y",
    "heading",
    "speed",
    "battery_pct",
    "motor_current",
    "motor_temp",
    "task_id",
    "task_state",
    "error_code",
)
INTEGER_COLUMNS = frozenset(("x", "y", "heading", "task_id", "task_state", "error_code"))

Report = Callable[[int, int, bool], None]  # (zone, tick, did any robot in it move)


@dataclass(frozen=True)
class SimResult:
    """Sensor readings and ground truth, shaped (ticks, robots); NaN means missing."""

    columns: dict[str, np.ndarray]
    software_versions: tuple[str, ...]
    masses_kg: tuple[float, ...]
    tasks_released: int
    tasks_done: int


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng([seed, stream])


class Simulation:
    """One run of the whole fleet, or of one of its zones; use :func:`simulate`."""

    def __init__(
        self, config: SimConfig, factory: ControllerFactory, only_zone: int | None = None
    ) -> None:
        self.config = config
        self.scenario = config.scenario
        self.warehouse: WarehouseMap = build_warehouse()
        zone_ids = range(config.zones) if only_zone is None else (only_zone,)
        self.first = zone_ids[0] * ZONE_ROBOTS
        end = min(config.robot_count, (zone_ids[-1] + 1) * ZONE_ROBOTS)
        self._draw_randomness(slice(self.first, end))
        charge = _rng(config.seed, _INITIAL).uniform(60.0, 100.0, config.robot_count)
        self.robots = {
            i: self._new_robot(i, float(charge[i]), factory) for i in range(self.first, end)
        }
        self.zones = {
            index: Zone(
                {r.position for i, r in self.robots.items() if i // ZONE_ROBOTS == index}, deque()
            )
            for index in zone_ids
        }
        self.boot_bus = {
            member: tuple(sorted(group)) for group in self.scenario.boot_groups for member in group
        }
        self.released = 0
        self.done = 0

    def _draw_randomness(self, mine: slice) -> None:
        """Draw for the whole fleet, then keep only the robots simulated here."""
        config = self.config
        shape = (config.ticks, config.robot_count, len(Sensor))
        scale = np.tile(NOISE_STD, (config.robot_count, 1))
        for robot_id in range(config.robot_count):
            if config.has_wear(robot_id, WearKind.SENSOR):
                scale[robot_id] *= DIRTY_SENSOR_FACTOR
        noise = _rng(config.seed, _NOISE).standard_normal(shape) * scale
        self.noise = noise[:, mine].copy()
        self.missing = (_rng(config.seed, _MISSING).random(shape) < MISSING_RATE)[:, mine].copy()
        per_zone = (config.ticks, config.zones)
        rate = np.full((config.ticks, 1), TASKS_PER_TICK)
        for start, end in self.scenario.busy:
            rate[start:end] = TASKS_PER_TICK * BUSY_FACTOR
        self.arrivals = _rng(config.seed, _ARRIVALS).random(per_zone) < rate
        # Fleet-wide task numbers are fixed in advance, so zones can run separately.
        self.task_ids = self.arrivals.ravel().cumsum().reshape(per_zone) - 1
        # One draw per tick and zone, so a task's location never depends on earlier arrivals.
        sizes = (len(self.warehouse.pick_faces), len(self.warehouse.docks))
        self.locations = _rng(config.seed, _LOCATIONS).integers(sizes, size=(*per_zone, 2))
        starts = (_rng(config.seed, _LINK).random(shape[:2]) < LINK_DROP_RATE)[:, mine]
        self.link_down = starts.copy()
        for delay in range(1, LINK_DROP_TICKS):
            self.link_down[delay:] |= starts[:-delay]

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
            self.scenario.mass_kg(robot_id),
        )

    def _bay(self, robot_id: int) -> Cell:
        return self.warehouse.charger_bays[robot_id % ZONE_ROBOTS]

    def _zone(self, robot: Robot) -> Zone:
        return self.zones[robot.robot_id // ZONE_ROBOTS]

    def run(self, report: Report | None = None) -> SimResult:
        """Run every tick and collect telemetry."""
        records = {name: array("q" if name in INTEGER_COLUMNS else "d") for name in COLUMNS}
        members = list(self.robots)
        for time in range(self.config.ticks):
            self._update_floor(time)
            # Rotate who acts first so no robot always wins a contested cell.
            split = bisect_left(members, time % self.config.robot_count)
            for robot_id in members[split:] + members[:split]:
                self._advance(self.robots[robot_id], time)
            for robot in self.robots.values():
                self._record(records, robot, time)
            if report is not None:
                moved = {i // ZONE_ROBOTS for i, robot in self.robots.items() if robot.moved}
                for index in self.zones:
                    report(index, time, index in moved)
        return self._result(records)

    def _update_floor(self, time: int) -> None:
        picks, docks = self.warehouse.pick_faces, self.warehouse.docks
        for index, zone in self.zones.items():
            zone.closed = self.scenario.closed_cells(time, index)
            if not self.arrivals[time, index]:
                continue
            pick, dock_index = self.locations[time, index]
            task_id = int(self.task_ids[time, index])
            zone.queue.append(Task(task_id, picks[pick], docks[dock_index]))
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
            undock(robot)
            hardware.tick(moving=False, loaded=False, charging=True)
        elif robot.overheated or time < robot.stopped_until:
            robot.state = State.FAULT
            robot.error = Error.E_OVERHEAT if robot.overheated else Error.E_BUMP
            hardware.tick(moving=False, loaded=False, charging=False)
        else:
            self._act(robot, time)

    def _act(self, robot: Robot, time: int) -> None:
        queue = self._zone(robot).queue
        if robot.task is None and robot.backout is None and not robot.wants_charge and queue:
            robot.task = queue.popleft()
        command, stale = self._command(robot, time)
        robot.wants_charge = command.charging
        if robot.backout is not None:
            back_out(robot, command)
            robot.state = State.BACKING_OUT
            robot.hardware.tick(moving=False, loaded=False, charging=False)
            return
        self._drive(robot, command, time, stale)
        charging = self._dock(robot, command, time)
        loaded = robot.carrying
        self._update_task(robot, command)
        if command.charging and not robot.moved and robot.position == self._bay(robot.robot_id):
            robot.state = State.CHARGING if charging else State.DOCKING
        robot.hardware.tick(robot.moved, loaded, charging)

    def _command(self, robot: Robot, time: int) -> tuple[Command, bool]:
        """Return the command in force and whether it is a leftover from an earlier tick."""
        cut_off = (
            robot.robot_id in self.scenario.weak_link
            and self.link_down[time, robot.robot_id - self.first]
        )
        if not cut_off:
            command = robot.controller.decide(self._observe(robot, time))
            robot.last_command, robot.last_command_time = command, time
            return command, False
        last = robot.last_command
        keeps_going = last.turn is not None and time - robot.last_command_time < last.hold_s
        return replace(last, turn=0 if keeps_going else None), True

    def _drive(self, robot: Robot, command: Command, time: int, stale: bool) -> None:
        crowded = self.scenario.is_busy(time) and time % 2 == 1
        if command.turn is None or crowded:
            return
        if drive(robot, self._zone(robot), self.warehouse, command.turn):
            return
        if stale:  # nobody was steering: bumper trips and the robot stops
            robot.stopped_until = time + PROTECTIVE_STOP_TICKS
            robot.error = Error.E_BUMP
        else:
            robot.error = Error.E_INVALID_MOVE

    def _dock(self, robot: Robot, command: Command, time: int) -> bool:
        """Advance any charger approach; True once current is flowing."""
        at_bay = robot.position == self._bay(robot.robot_id)
        if robot.moved or not command.charging or not at_bay:
            undock(robot)
            return False
        dock(robot, command.dock_speed, time)
        return robot.contact_since is not None

    def _observe(self, robot: Robot, time: int) -> Observation:
        battery: float | None = None
        column = robot.robot_id - self.first
        if not self.missing[time, column, Sensor.BATTERY]:
            noisy = self._voltage_pct(robot, time) + self.noise[time, column, Sensor.BATTERY]
            battery = float(min(100.0, max(0.0, noisy)))
        task = None
        if robot.task is not None:
            task = TaskView(robot.task.pick, robot.task.dock, robot.carrying)
        zone = self._zone(robot)
        nearby = frozenset(
            cell
            for move in STEPS
            if (cell := step(robot.position, move)) in zone.occupied or cell in zone.closed
        )
        x, y = robot.position
        dx, dy = ODOMETRY_OFFSET if robot.robot_id in self.scenario.odometry_offset else (0.0, 0.0)
        bus = self.boot_bus.get(robot.robot_id, (robot.robot_id,))
        return Observation(
            time,
            robot.robot_id,
            robot.position,
            battery,
            task,
            nearby,
            odometry=(x + dx, y + dy),
            imu=tuple((member, self.robots[member].heading) for member in bus),
            charger_contact=robot.contact_since is not None,
            mass_kg=robot.mass_kg,
            backout=robot.backout,
        )

    def _voltage_pct(self, robot: Robot, time: int) -> float:
        """Charge level as the battery voltage suggests it."""
        level = robot.hardware.battery
        if robot.contact_since is None or robot.robot_id not in self.scenario.fast_chargers:
            return level
        fade = max(0.0, 1.0 - (time - robot.contact_since) / PLUG_IN_BUMP_TICKS)
        return level + PLUG_IN_BUMP_PCT * fade

    def _update_task(self, robot: Robot, command: Command) -> None:
        task = robot.task
        goal = None
        if task is not None:
            goal = task.dock if robot.carrying else task.pick
        if command.charging:
            goal = self._bay(robot.robot_id)
        working = task is not None and not command.charging
        at_goal = working and not robot.moved and robot.position == goal and command.arrived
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
        if not robot.carrying:
            robot.carrying = True
            return
        robot.carrying, robot.state = False, State.DONE
        self.done += 1
        zone = robot.robot_id // ZONE_ROBOTS
        dock_x = robot.position[0]
        narrow = (zone, dock_x) in self.scenario.narrow_docks
        limit = NARROW_DOCK_SPEED if narrow else OPEN_DOCK_SPEED
        robot.backout = Backout(1 if dock_x % 2 == 0 else -1, limit)

    def _track_blocking(self, robot: Robot, wanted_elsewhere: bool) -> None:
        if robot.moved or not wanted_elsewhere:
            robot.blocked_ticks = 0
            return
        robot.blocked_ticks += 1
        robot.state = State.BLOCKED
        if robot.blocked_ticks >= STUCK_TICKS and robot.error is Error.NONE:
            robot.error = Error.E_STUCK

    def _record(self, records: dict[str, array], robot: Robot, time: int) -> None:
        records["x"].append(robot.position[0] + WIDTH * (robot.robot_id // ZONE_ROBOTS))
        records["y"].append(robot.position[1])
        records["heading"].append(robot.heading)
        records["speed"].append(1.0 if robot.moved else 0.0)
        records["battery_pct"].append(self._voltage_pct(robot, time))
        records["motor_current"].append(robot.hardware.current)
        records["motor_temp"].append(robot.hardware.temp)
        records["task_id"].append(-1 if robot.task is None else robot.task.task_id)
        records["task_state"].append(robot.state)
        records["error_code"].append(robot.error)
        if robot.state is State.DONE:
            robot.task = None  # released only after the completion tick is recorded

    def _result(self, records: dict[str, array]) -> SimResult:
        shape = (self.config.ticks, len(self.robots))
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
        versions = tuple(robot.controller.software_version for robot in self.robots.values())
        masses = tuple(robot.mass_kg for robot in self.robots.values())
        return SimResult(columns, versions, masses, self.released, self.done)


def simulate(config: SimConfig, factory: ControllerFactory) -> SimResult:
    """Run the warehouse for ``config.ticks`` seconds."""
    return Simulation(config, factory).run()
