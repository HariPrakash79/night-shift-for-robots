"""The Fixer's launcher: a Tirion session run as an Omega subagent.

These drive the real Node bridge, with ``/bin/sh`` standing in for tirion, so the API names and the
sandbox's behaviour are checked against Omega itself rather than against a stub of it.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from crew import omega_subagent
from crew.tirion_cli import run_tirion

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not omega_subagent.core_path().is_file(),
    reason=f"needs node and @omega/core built at {omega_subagent.core_path()}",
)


def _sh(script: str) -> list[str]:
    return ["/bin/sh", "-c", script]


def test_only_what_tirion_needs_reaches_the_session() -> None:
    """The crew's own settings stay out of a session that can read its environment."""
    kept = omega_subagent.session_env(
        {
            "TIRION_HOME": "/home/u/.nightshift/tirion_home",
            "FAKE_TIRION_SLEEP": "4",
            "CREW_STAGED_ARGS": '["--spec-dir", "/home/u/night-shift-replay"]',
            "OMEGA_CORE": "/home/u/omega-examples/packages/core/dist/index.js",
            "ANTHROPIC_API_KEY": "secret",
            "PYTHON_BIN": "/usr/bin/python3",
        }
    )
    assert kept == {"TIRION_HOME": "/home/u/.nightshift/tirion_home", "FAKE_TIRION_SLEEP": "4"}


def test_the_session_sees_the_work_folder_and_none_of_our_environment(tmp_path: Path) -> None:
    """The run's folder, result JSON and exit code are what a plain subprocess produced."""
    os.environ["TIRION_BIN"] = "/bin/sh"
    script = 'pwd >cwd.txt; echo "${CREW_STAGED_ARGS:-absent}" >leak.txt; echo \'{"exit_code": 0}\''
    events: list[dict] = []
    run = run_tirion(["-c", script], tmp_path, 30, omega_subagent.runner(events), extra_env=None)
    assert run.exit_code == 0
    assert run.result == {"exit_code": 0}  # tirion's stdout still arrives verbatim
    assert (tmp_path / "cwd.txt").read_text().strip() == str(tmp_path)
    assert (tmp_path / "leak.txt").read_text().strip() == "absent"


def test_omegas_subagent_events_are_recorded_with_their_status(tmp_path: Path) -> None:
    events: list[dict] = []
    run_tirion(_sh("echo '{}'")[1:], tmp_path, 30, omega_subagent.runner(events))
    kinds = [event["kind"] for event in events]
    assert "subagent.started" in kinds and "subagent.finished" in kinds
    terminal = [event for event in events if event["status"] is not None]
    assert [(event["status"], event["exitCode"]) for event in terminal] == [("succeeded", 0)]


def test_an_unreachable_provider_is_still_retried_once(tmp_path: Path) -> None:
    """Exit 75 keeps its meaning: run_tirion tries again, and gives up after the second."""
    os.environ["TIRION_BIN"] = "/bin/sh"
    events: list[dict] = []
    run = run_tirion(["-c", "exit 75"], tmp_path, 30, omega_subagent.runner(events))
    assert run.exit_code == 75 and run.attempts == 2
    assert [event["exitCode"] for event in events if event["status"] is not None] == [75, 75]


def test_a_session_that_overruns_is_cancelled_and_reported_as_a_timeout(tmp_path: Path) -> None:
    """The launcher raises TimeoutExpired, which run_tirion already turns into exit 143.

    The limit is asked of the launcher directly: ``run_tirion`` adds its 60-second grace on top,
    so going through it would mean a test that waits a minute to prove a second's worth of rule.
    """
    with pytest.raises(subprocess.TimeoutExpired):
        omega_subagent.runner()(["/bin/sh", "-c", "sleep 30"], cwd=tmp_path, env={}, timeout=2)


def test_a_launcher_that_prints_no_result_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="printed no result"):
        omega_subagent.runner(node="/bin/true")(["x"], cwd=tmp_path, env={}, timeout=5)


def test_the_bridge_refuses_a_request_it_cannot_run(tmp_path: Path) -> None:
    """A command that does not exist comes back as an error, not as a silent success."""
    request = {
        "command": str(tmp_path / "not-a-program"),
        "args": [],
        "cwd": str(tmp_path),
        "env": {},
        "timeoutMs": 5000,
        "task": "t",
    }
    done = subprocess.run(
        ["node", str(omega_subagent.RUNNER_MJS)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        env={**os.environ, "OMEGA_CORE": str(omega_subagent.core_path())},
        check=False,
    )
    reply = json.loads(done.stdout)
    assert reply["status"] == "failed"
