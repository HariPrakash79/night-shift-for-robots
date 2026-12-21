"""Stand-ins that let the whole loop run in seconds, for rehearsals and tests.

The Watcher and the model-driven steps are real (the model is a fake ``tirion``); only the
slow replays and the test suite are replaced by instant, deterministic numbers.
"""

import json
from pathlib import Path
from typing import Any

from crew.profile import Profile
from crew.run_one import Settings
from crew.watcher import LOST
from simulator.config import ZONE_ROBOTS

FIRST_UNSEEN_SEED = 10_000


def fake_tests(tree: Path) -> dict[str, Any]:
    """Pretend the project's tests passed."""
    return {
        "ran": True,
        "exit_code": 0,
        "summary": "dry run: tests not run",
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "seconds": 0.0,
    }


def make_job(runs: Path, profile: Profile) -> Any:
    """A replay job that returns plausible numbers: the deployed tree is broken, fixes are not."""

    def job(tree: Path, kind: str, spec_path: Path, out: Path, extra: Any = ()) -> Any:
        broken = tree.name == "tree_deployed"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if kind == "unseen":
            count = int(extra[extra.index("--count") + 1])
            return [
                {
                    "seed": FIRST_UNSEEN_SEED + i,
                    "conditions": i % 2 == 1,
                    "minutes": 10.0 if broken else 9.5,
                    "tasks_done": 10,
                    "tasks_released": 10,
                }
                for i in range(count)
            ]
        incident = json.loads((runs / out.parent.name / "incident.json").read_text("utf-8"))
        reported = {r["robot_id"]: r["minutes_lost"] for r in incident["robots"]}
        first = ZONE_ROBOTS * spec["zone"]
        kept = 0.10 + 0.01 * (spec["seed"] % 5)  # a fix leaves a little excess
        minutes = {}
        for robot in range(first, min(first + ZONE_ROBOTS, profile.own.shape[1])):
            usual = float(profile.own[LOST, robot, -1])
            lost = reported.get(robot, usual)
            minutes[str(robot)] = lost if broken else usual + (lost - usual) * kept
        return {
            "minutes": minutes,
            "tasks_done": 100,
            "tasks_released": 100,
            "digest": f"{tree.name}-{spec['seed']}",
        }

    return job


def settings(options: dict[str, Any]) -> Settings:
    """Loop settings with fake replays, fake tests, a small unseen set and no frozen check."""
    base = Settings(**options)
    return Settings(
        work_root=base.work_root,
        spec_dir=base.spec_dir,
        profile_path=base.profile_path,
        ref=base.ref,
        runs=base.runs,
        job=make_job(base.runs, Profile.read(base.profile_path)),
        tests=fake_tests,
        scenarios=20,
        frozen_path=None,
    )


def ensure_spec(cfg: Settings, name: str) -> Path:
    """Write a made-up replay spec for ``name`` if it has none (real specs live elsewhere)."""
    path = cfg.spec_dir / f"{name}.json"
    if not path.exists():
        incident = json.loads((cfg.runs / name / "incident.json").read_text(encoding="utf-8"))
        first = (incident["robot_ids"] or [0])[0]
        number = int("".join(c for c in name if c.isdigit()) or 0)
        spec = {"seed": 3000 + number, "zone": first // ZONE_ROBOTS, "ticks": 28800}
        cfg.spec_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(spec), encoding="utf-8")
    return path
