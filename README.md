# Night Shift: warehouse fleet simulator

All robot data is simulated

A deterministic 2D simulation of 100 warehouse robots in five zones of 20, working 8-hour shifts
(configurable via `--hours`). It produces per-second telemetry for each robot. Use `--robots N`
for 1–100 robots.

This milestone is the simulator and its data only.

## Run it

Needs Python 3.13.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python -m simulator.run --seed 1 --hours 8 --out data/shift_1.parquet
python -m simulator.baseline --days 5 --out data/baseline/
python -m simulator.summary data/shift_1.parquet
python -m simulator.benchmark                 # times a shift, a scenario and 300 scenarios

python -m pytest --cov --cov-report=term-missing
ruff check . && ruff format --check .
```

To inject hardware wear (off by default, repeatable), add `--wear ROBOT:KIND` to
`simulator.run`, with robot `0`..`99` for the default fleet and kind `motor`, `battery` or `sensor`.

## Layout

| Path | Contents |
| --- | --- |
| `simulator/` | World, physics, sensors, CLIs. **Coding agents must never edit it.** |
| `robot_code/` | Robot control software. This is what agents may edit later. |
| `tests/` | Determinism, safety, wear and CLI tests. |
| `data/` | Generated telemetry, git-ignored. |
| `runs/` | Run and benchmark logs (JSON lines), meant to be committed. |

The separation is a convention that tests check (`robot_code` imports only
`simulator.interface`). It is not a security sandbox: whatever later runs agents must also
deny them write access to `simulator/`.

## The interface

`simulator/interface.py` is the only contract. The simulator builds one `RobotController`
per robot and calls `decide(Observation) -> Command` once per second.

- `Observation`: time, robot id, position, odometry, IMU headings, battery *sensor reading* (may
  be `None`), charger contact, mass, current task, adjacent cells that are not free, and any
  request to back out of a dock.
- `Command`: a turn-and-drive (or stay), `charging`, `arrived`, docking speed, wheel speeds for
  backing out, and how long the drive may keep going without a newer command.

Wear settings, true battery level and motor state are not in the interface, the telemetry or
the logs.

## World and data

- Five identical zones side by side, each a 32×24 grid with two shelf blocks, two-wide aisles,
  10 drop docks along the top and 20 private charger bays along the bottom. Robots never leave
  their zone. 1 tick = 1 s, at most 1 cell per tick.
- Pick tasks arrive at random in each zone (about one per 5 s) and go to that zone's free robots
  first come, first served. Picking takes 8 s and dropping 5 s, then the robot backs out of the
  dock. Charging starts only once the robot has crept onto the charger contacts.
- `simulator/scenario.py` can switch on world conditions such as busy periods and closed aisles.
- One Parquet row per robot per second. For 100 robots and an 8-hour shift, that is 2,880,000 rows:
  `time, robot_id, x, y, heading, speed, battery_pct, motor_current, motor_temp, task_id,
  task_state, error_code, software_version, mass_kg, zone`. `x` spans all zones (32 per zone).
- `speed`, `battery_pct`, `motor_current` and `motor_temp` have Gaussian jitter and about 1%
  missing values each. `x` and `y` are exact.
- `task_state`: `idle, to_pick, picking, to_drop, dropping, done, to_charge, charging,
  blocked, fault, docking, backing_out`. A `done` row marks a completed task.
- `error_code`: `NONE, E_INVALID_MOVE, E_STUCK` (30 s blocked), `E_OVERHEAT` (stops until
  cool), `E_BATTERY_EMPTY` (service recharge where it stands), `E_DOCK_STALL`, `E_BUMP`.

| Wear | Effect |
| --- | --- |
| `motor` | 2.1× current at the same speed, so more heat and more battery drain |
| `battery` | 25% of normal capacity |
| `sensor` | 5× noise on that robot's four sensor channels |

**Summary definitions.** *Minutes lost* is each task's time beyond its shortest route plus
handling, and, with no task in hand, time blocked, faulted, docking or charging. *Battery used* is percentage points discharged, so it can exceed 100 with
recharges; it is estimated from the noisy readings (medians at both ends of each stretch
between charges). *Errors* counts episodes, not seconds.

## Design choices

- **The simulator owns the truth.** It validates every move, so faulty robot code produces
  `E_INVALID_MOVE` instead of a collision. Robots act one at a time in a rotating order.
- **Reproducibility.** All randomness comes from separately seeded streams for noise, missing
  values, task arrivals, task locations and starting charge. Enabling wear therefore does not
  shift any random draw, and a short run is an exact prefix of a longer one. No wall clock is
  an input (it is only used to measure elapsed time) and no set is iterated to decide
  anything. Reproducibility is promised for the same code and pinned package versions.
- **Simple robot behaviour.** Follow a cached shortest-path distance field; if blocked for a
  few seconds, step aside in a fixed pseudo-random direction.

## Long runs

- The zones share nothing, so `simulator.run`, `baseline` and `benchmark` simulate them in parallel
  processes (`simulator/parallel.py`). Output is identical to a serial run, which tests assert
  against a fingerprint recorded before the change.
- A progress line shows simulated time, real time and estimated time left.
- A run stops if no robot anywhere has moved for 5 simulated minutes. A fleet of one or two
  robots can trip this simply by charging.

## The Watcher

```bash
python -m crew.profile data/baseline/ --out runs/watcher_profile.json
python -m crew.watcher data/incidents/incident_07.parquet --out runs/incident_07/
```

Plain statistics, no AI model. It writes `incident.json` with facts only: which robots, when,
which numbers are off and by how much, and minutes lost.

- Numbers per robot: minutes lost, tasks per hour, battery use, motor current while moving,
  motor temperature, docking time per visit and temperature sensor jitter.
- A robot is reported only if it is worse than its own healthy history **and** than the other
  robots in the same shift. A change shared by most of the fleet is reported as a fleet finding.
- Each hour is checked as well as the whole shift, so a short disturbance is not averaged away.
- Limits come from healthy shifts only: each day is scored against the others and the limit is
  1.2 times the worst healthy score.

## Fixing one incident

```bash
python -m crew.run_one data/incidents/incident_07.parquet
```

Watcher, then Analyst (one model request), then up to two rounds of Fixer and Checker. Each
step saves its output in `runs/<incident>/` and a rerun skips steps whose inputs are unchanged.
It prints seconds per step and the model cost reported by `tirion`.

- **Analyst** (`crew/analyst.py`): gets the Watcher report, a plain-text digest of the
  telemetry and the deployed `robot_code/` in one prompt. It runs with every tool denied, from
  an empty folder, and its answer must match a JSON schema.
- **Fixer** (`crew/fixer.py`): works in `~/night-shift-work/<incident>/attempt_N/`, outside the
  repository, in a copy of `robot_code/` (taken with `git archive`, so no `.git`) plus
  `simulator/interface.py`. Any change outside `robot_code/` voids the attempt.
- **Checker** (`crew/checker.py`, no model): the fix must remove at least 80% of the failed
  shift's excess minutes lost (beyond each robot's healthy usual), be no worse on 300 unseen
  one-zone, 10-minute scenarios, pass the existing tests and change nothing outside
  `robot_code/`. `verdict.json` holds every number.
- Replays need a spec (seed, zone, conditions) kept outside the repository, in
  `~/night-shift-replay/<incident>.json`.

## Replaying 300 scenarios

A scenario is a fresh short run fully defined by `SimConfig(seed, ticks, wear)`, so
scenarios are independent (`simulator/replay.py`):

1. They run in a `spawn` process pool capped at `min(8, CPUs)`.
2. Each returns only task counts and a SHA-256 digest of its telemetry. Nothing is written
   to disk and telemetry is not retained, so memory stays flat.
3. Results come back in input order regardless of which worker finishes first, and tests
   assert they equal a serial run.
4. Shortest-path fields are cached per worker, since the floor plan never changes.

A replay starts from the beginning of a shift; it cannot resume from the middle of one.

### Measured times

Python 3.13.18, WSL2, 12 logical CPUs, 8 workers. Latest results are appended to
`runs/benchmark.jsonl`; times vary by machine.

| Workload | Elapsed |
| --- | --- |
| Full 8-hour shift, including Parquet write | 37.334 s |
| One 10-minute scenario | 0.945 s |
| 300 scenarios of 10 minutes | 45.270 s |

## AI tools used

- Tirion coding agent (built on Anthropic's Claude Agent SDK), model `claude-sonnet-5-5`,
  wrote the simulator, robot code, tests and this README.
