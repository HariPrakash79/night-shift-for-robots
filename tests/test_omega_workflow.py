"""The Omega workflow: kill it in the middle of the fix, restart it, and nothing finished reruns."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from crew import profile as profiles
from robot_code.controller import make_controller
from simulator.config import SimConfig, WearKind
from simulator.engine import simulate
from simulator.telemetry import write_parquet

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / "crew" / "omega" / "incident_workflow.mjs"
FAKE_TIRION = ROOT / "crew" / "fake_tirion.py"
OMEGA_CORE = Path.home() / "omega-examples" / "packages" / "core" / "dist" / "index.js"
TICKS = 2 * 3600

pytestmark = [
    pytest.mark.needs_git,
    pytest.mark.skipif(
        shutil.which("node") is None or not OMEGA_CORE.exists(), reason="needs node and Omega"
    ),
]


@pytest.fixture(scope="module")
def area(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Four healthy two-hour days, a profile learned from them and one worn-motor shift."""
    folder = tmp_path_factory.mktemp("night")
    healthy = folder / "healthy"
    for day in range(4):
        write_parquet(
            simulate(SimConfig(500 + day, TICKS, (), 20), make_controller),
            healthy / f"{day}.parquet",
        )
    profiles.main([str(healthy), "--out", str(folder / "profile.json"), "--workers", "2"])
    worn = simulate(SimConfig(900, TICKS, ((4, WearKind.MOTOR),), 20), make_controller)
    write_parquet(worn, folder / "incident_99.parquet")
    return folder


def _start(area: Path, sleep: str) -> subprocess.Popen[bytes]:
    extra = [
        "--runs", str(area / "runs"), "--work-root", str(area / "work"),
        "--spec-dir", str(area / "specs"), "--profile", str(area / "profile.json"),
        "--code-ref", "v2", "--dry-run",
    ]  # fmt: skip
    env = {
        **os.environ,
        "OMEGA_CORE": str(OMEGA_CORE),
        "PYTHON_BIN": sys.executable,
        "CREW_STAGED_ARGS": json.dumps(extra),
        "TIRION_BIN": str(FAKE_TIRION),
        "FAKE_TIRION_LOG": str(area / "tirion_calls.jsonl"),
        "FAKE_TIRION_SLEEP": sleep,
    }
    command = [
        "node",
        str(WORKFLOW),
        str(area / "incident_99.parquet"),
        str(area / "runs" / "incident_99"),
    ]
    return subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # fmt: skip


def _calls(area: Path) -> list[str]:
    path = area / "tirion_calls.jsonl"
    if not path.exists():
        return []
    return [json.loads(line)["role"] for line in path.read_text().splitlines()]


def test_killed_mid_fix_then_restarted_without_rerunning_finished_steps(area: Path) -> None:
    run = _start(area, sleep="6")
    deadline = time.time() + 100
    while "fixer" not in _calls(area) and time.time() < deadline:
        time.sleep(0.2)
    assert _calls(area) == ["analyst", "fixer"], "the fixer should be running"
    os.killpg(run.pid, signal.SIGKILL)  # the workflow, its python step and the fake tirion
    run.wait()

    out = area / "runs" / "incident_99"
    analysis = out / "analysis.json"
    saved = json.loads((out / "omega_checkpoint.json").read_text())["checkpoint"]
    assert saved["completedNodeIds"][-1] == "analyse" and "attempt_1" in saved["nextNodeIds"]
    before = analysis.stat().st_mtime_ns
    assert not (out / "omega_done.json").exists()

    second = _start(area, sleep="0")
    stdout, stderr = second.communicate(timeout=100)
    assert second.returncode == 0, stderr.decode()[-500:]
    assert "workflow succeeded" in stdout.decode()
    assert _calls(area) == ["analyst", "fixer", "fixer"]  # the analyst did not run again
    assert analysis.stat().st_mtime_ns == before
    events = [json.loads(line) for line in (out / "omega_events.jsonl").read_text().splitlines()]
    assert any("resumed_from" in event for event in events)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["outcome"].startswith("fix accepted") and summary["cause"] == "code_bug"
    assert summary["model_cost_usd"] == pytest.approx(
        0.5
    )  # one analyst + the one fixer that finished
    assert json.loads((out / "omega_done.json").read_text())["steps"][-1] == "final"

    third = _start(area, sleep="0")  # a finished incident is left alone
    assert third.communicate(timeout=60)[0].decode().strip() == "workflow already finished"
    assert _calls(area) == ["analyst", "fixer", "fixer"]
