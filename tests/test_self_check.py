"""The Fixer's own ``check_fix`` command: one number, and nothing about the shift's settings."""

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from crew import codebase, self_check
from crew.features import METRICS
from crew.profile import Profile

pytestmark = pytest.mark.needs_git

SPEC = {"seed": 3007, "zone": 1, "ticks": 28800, "scenario": {"weak_link": [22]}, "wear": []}
SECRETS = ("3007", "weak_link", "zone", "seed", "night-shift-replay", "wear")


@pytest.fixture
def area(tmp_path: Path) -> dict[str, Any]:
    """A work folder, a profile, a spec outside it and a token for one incident."""
    profile_path = tmp_path / "profile.json"
    own = np.zeros((len(METRICS), 40, 3))
    scale = np.ones((len(METRICS), 3))
    Profile(3600, own, scale, scale, scale, scale).save(profile_path)
    spec = tmp_path / "specs" / "incident_07.json"
    spec.parent.mkdir()
    spec.write_text(json.dumps(SPEC))
    work = tmp_path / "work"
    work.mkdir()
    token = self_check.write_token(work, {"robot_ids": [22]}, spec, "v2", profile_path)
    return {"work": work, "token": token, "folder": tmp_path / "attempt_1"}


def _fake_job(after: float) -> Any:
    def job(tree: Path, kind: str, spec: Path, out: Path, extra: Any = ()) -> Any:
        minutes = 10.0 if tree.name == "tree_deployed" else after
        return {"minutes": {"22": minutes}, "tasks_done": 1, "tasks_released": 1, "digest": "d"}

    return job


def test_the_token_lives_outside_the_fixers_folder_and_the_wrapper_reveals_nothing(
    area: dict[str, Any],
) -> None:
    folder = codebase.deployed_copy(area["folder"])
    wrapper = self_check.install_wrapper(folder, area["token"])
    text = wrapper.read_text()
    for word in SECRETS:
        assert word not in text, word
    assert wrapper.name == codebase.SELF_CHECK and oct(wrapper.stat().st_mode & 0o111)
    assert area["token"].parent.parent == area["work"]  # outside the folder the Fixer can read
    assert area["work"] not in folder.parents
    assert (
        codebase.outside_changes(folder, codebase.deployed_copy(area["folder"].parent / "d")) == []
    )
    settings = json.loads(area["token"].read_text())
    assert settings["robots"] == [22] and oct(area["token"].stat().st_mode & 0o777) == "0o600"


@pytest.mark.parametrize(("after", "shown"), [(2.0, "80%"), (0.0, "100%"), (12.0, "0%")])
def test_it_prints_the_share_removed_and_nothing_else(
    area: dict[str, Any], capsys: pytest.CaptureFixture[str], after: float, shown: str
) -> None:
    folder = codebase.deployed_copy(area["folder"])
    self_check.main([str(area["token"]), "--folder", str(folder)], job=_fake_job(after))
    out = capsys.readouterr()
    assert out.out == f"excess removed: {shown}\n" and out.err == ""
    assert re.fullmatch(r"excess removed: \d+%\n", out.out)
    for word in SECRETS:
        assert word not in out.out


def test_no_excess_to_remove_reads_as_zero(area: dict[str, Any]) -> None:
    folder = codebase.deployed_copy(area["folder"])
    settings = json.loads(area["token"].read_text())
    assert self_check.measure(settings, folder, _fake_job(10.0)) == 0.0
    flat = _fake_job(0.0)

    def no_excess(tree: Path, kind: str, spec: Path, out: Path, extra: Any = ()) -> Any:
        return {**flat(tree, kind, spec, out, extra), "minutes": {"22": 0.0}}

    assert self_check.measure(settings, folder, no_excess) == 0.0


def test_the_wrapper_runs_as_a_plain_command(area: dict[str, Any]) -> None:
    folder = codebase.deployed_copy(area["folder"])
    wrapper = self_check.install_wrapper(folder, area["token"])
    done = subprocess.run(
        [str(wrapper)], cwd=folder, capture_output=True, text=True, timeout=600, check=False
    )
    assert done.returncode == 0, done.stderr[-400:]
    assert re.fullmatch(r"excess removed: \d+%\n", done.stdout), done.stdout
