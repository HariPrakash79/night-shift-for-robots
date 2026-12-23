"""The night's Tirion home, what tirion sees, the status report and spec-folder isolation."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from crew_fakes import CODE_BUG, fake_tirion, shorten_timeout
from test_crew_loop import Env

from crew import night, night_status, run_one, tirion_home
from crew.night import Arrival, NightConfig, NightLog
from crew.tirion_cli import SCRUBBED_ENV, child_env, run_tirion


def test_the_home_holds_model_settings_only_and_is_never_overwritten(tmp_path: Path) -> None:
    home = tirion_home.ensure(tmp_path / "home")
    path = tirion_home.settings_file(home)
    text = path.read_text()
    for word in ("credential", "vortex", "mcp", "token", "key"):
        assert word not in text.lower()
    assert 'access = "workspace"' in text and "uploads_enabled = false" in text
    assert (
        oct(path.stat().st_mode & 0o777) == "0o600" and oct(home.stat().st_mode & 0o777) == "0o700"
    )
    path.write_text("# mine\n")
    tirion_home.ensure(home)
    assert path.read_text() == "# mine\n"
    tirion_home.main(["setup", "--home", str(home)])


def test_each_role_has_its_own_model_and_the_settings_name_both(tmp_path: Path) -> None:
    text = tirion_home.settings_file(tirion_home.ensure(tmp_path / "home")).read_text()
    assert tirion_home.ANALYST_MODEL == "claude-haiku-5-5"  # the smallest family on the plan
    assert tirion_home.FIXER_MODEL == "claude-sonnet-5-5"
    assert 'ask = "night-analyst"' in text and 'build = "night-fixer"' in text
    assert f'base_model = "{tirion_home.ANALYST_MODEL}"' in text
    assert f'base_model = "{tirion_home.FIXER_MODEL}"' in text
    assert 'reasoning_effort = "medium"' in text  # the Analyst, on the smallest model
    assert 'reasoning_effort = "high"' in text  # the Fixer: its one-minute turns were too thin


def test_the_smoke_run_of_each_role_uses_that_roles_own_flags(tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def good(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        folder = Path(kwargs["cwd"])
        if "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "ask":
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text('{"cause": "code_bug"}')
            model = tirion_home.ANALYST_MODEL
        else:
            (folder / "hello.txt").write_text("ok")
            model = tirion_home.FIXER_MODEL
        body = {
            "configured_model": tirion_home.FIXER_MODEL,  # the profile default, for either role
            "permissions": {"mode": "fail-on-ask", "auto_approved": 0, "denied": 0},
        }
        summary = f"tirion: completed in 9s - {model} - 10 input and 2 output tokens"
        return subprocess.CompletedProcess(cmd, 0, json.dumps(body), summary)

    fixer = tirion_home.smoke(tmp_path / "home", good, role="fixer")
    assert fixer["no_card"] and fixer["did_the_work"] and fixer["model_matches"]
    assert seen[0][seen[0].index("--mode") + 1] == "build" and "--access" in seen[0]

    analyst = tirion_home.smoke(tmp_path / "home", good, role="analyst")
    assert analyst["no_card"] and analyst["did_the_work"] and analyst["model_matches"]
    # The profile default names sonnet for both roles, so only tirion's own line proves the model.
    assert analyst["configured_default"] == tirion_home.FIXER_MODEL
    assert seen[1][seen[1].index("--mode") + 1] == "ask" and "--deny-tool" in seen[1]


def test_the_smoke_run_fails_when_work_is_missing_or_a_card_was_needed(tmp_path: Path) -> None:
    seen: list[dict[str, str]] = []

    def quiet(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(kwargs["env"])  # exits 0 but writes nothing
        return subprocess.CompletedProcess(cmd, 0, "{}", "")

    result = tirion_home.smoke(tmp_path / "home", quiet)
    assert not result["no_card"] and not result["did_the_work"]
    assert result["configured_default"] is None and result["model_matches"] is None
    assert seen[0]["TIRION_HOME"] == str(tmp_path / "home")

    def asked(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        body = {"permissions": {"denied": 2}}
        return subprocess.CompletedProcess(cmd, 1, json.dumps(body), "asked")

    assert not tirion_home.smoke(tmp_path / "home", asked)["no_card"]


def test_the_smoke_command_exits_nonzero_when_a_card_was_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    checked: list[str] = []

    def fine(home: Path, role: str = "fixer") -> dict[str, Any]:
        checked.append(role)
        return {"no_card": True, "model_matches": True}

    monkeypatch.setattr(tirion_home, "smoke", fine)
    tirion_home.main(["check", "--home", str(tmp_path)])
    assert '"no_card": true' in capsys.readouterr().out
    assert checked == ["analyst", "fixer"]  # one check per model by default
    monkeypatch.setattr(
        tirion_home, "smoke", lambda home, role="fixer": {"no_card": True, "model_matches": False}
    )
    with pytest.raises(SystemExit):  # the right model must actually have run
        tirion_home.main(["check", "--home", str(tmp_path), "--role", "analyst"])
    capsys.readouterr()
    monkeypatch.setattr(tirion_home, "smoke", lambda home, role="fixer": {"no_card": False})
    with pytest.raises(SystemExit):
        tirion_home.main(["check", "--home", str(tmp_path)])


def test_tirion_never_sees_the_crews_own_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in SCRUBBED_ENV:
        monkeypatch.setenv(name, "/home/x/night-shift-replay")
    monkeypatch.setenv("TIRION_BIN", "/x/tirion")
    env = child_env({"TIRION_HOME": "/h"})
    assert not set(SCRUBBED_ENV) & set(env)
    assert env["TIRION_HOME"] == "/h" and env["TIRION_BIN"] == "/x/tirion"
    seen: list[Any] = []

    def runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(kwargs["env"])
        return subprocess.CompletedProcess(cmd, 0, "{}", "")

    run_tirion(["x"], Path.cwd(), 5, runner)
    assert not set(SCRUBBED_ENV) & set(seen[0])


@pytest.mark.needs_git
def test_the_analyst_and_fixer_never_get_the_spec_folder(
    tmp_path: Path, shift: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Env(tmp_path, shift, monkeypatch)
    spec_dir = str(env.settings.spec_dir)
    monkeypatch.setenv("CREW_STAGED_ARGS", json.dumps(["--spec-dir", spec_dir]))
    runner = fake_tirion(CODE_BUG, shorten_timeout)
    env.fix_trees["tree_fix_1"] = 11.0  # two attempts, so the second brief is checked too
    env.run(runner)
    assert len(runner.calls) >= 3
    for command in runner.calls:
        assert not any(spec_dir in part or "night-shift-replay" in part for part in command)
    for child_env_ in runner.envs:
        assert not any(spec_dir in value for value in child_env_.values())
    out = env.settings.runs / "incident_99"
    work = env.settings.work_root / "incident_99"
    texts = [(out / "analyst_prompt.txt"), *work.glob("attempt_*/incident.md")]
    assert len(texts) == 3
    for path in texts:
        assert spec_dir not in path.read_text() and "incident_99.json" not in path.read_text()


def test_the_fake_tirion_is_recorded_as_a_program_a_clone_can_run() -> None:
    """``TIRION_BIN`` names this file, so a clone has to receive it with its execute bit set.

    The working tree proves nothing here: this repository sits on a drive that reports every file
    as executable, so the bit was missing from the index while every test passed locally and the
    two that launch the fake failed on a runner with ``PermissionError``. The index is the only
    honest source for what a clone will get.
    """
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        pytest.skip("needs the Git repository, which code copies do not carry")
    recorded = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-s", "crew/fake_tirion.py"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert recorded and recorded[0] == "100755", recorded


def test_the_fake_tirion_accepts_a_work_tree_inside_the_repository(tmp_path: Path) -> None:
    """A rehearsal's work tree is ``runs/<night>/work``, so the repository is an allowed root.

    The stand-in copies ``simulator.safepath``'s check by hand, and for a while it copied only two
    of the three roots: every Fixer call of a dry run exited 2 with "outside the folders this
    stand-in may touch", while the tests, whose folders are temporary, passed.
    """
    root = Path(__file__).resolve().parents[1]
    assert root in night.FAKE_TIRION.parents
    folder = root / "runs" / f"fake_tirion_roots_{tmp_path.name}" / "attempt_1"
    (folder / "robot_code").mkdir(parents=True)
    (folder / "robot_code" / "drive.py").write_text("COMMAND_TIMEOUT_S = 10\n")
    (folder / "incident.md").write_text("brief\n")
    try:
        done = subprocess.run(
            [
                sys.executable,
                str(night.FAKE_TIRION),
                "--prompt",
                "@incident.md",
                "--cd",
                str(folder),
            ],
            cwd=folder,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert "COMMAND_TIMEOUT_S = 1\n" in (folder / "robot_code" / "drive.py").read_text()
    finally:
        shutil.rmtree(folder.parent, ignore_errors=True)


def test_the_analyst_side_sources_do_not_mention_the_spec_folder() -> None:
    crew = Path(__file__).resolve().parents[1] / "crew"
    for name in ("analyst.py", "evidence.py", "fixer.py", "tirion_cli.py"):
        text = (crew / name).read_text(encoding="utf-8")
        assert (
            "night-shift-replay" not in text and "spec_dir" not in text and "crew.spec" not in text
        )


@pytest.fixture(scope="module")
def shift(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from robot_code.controller import make_controller  # noqa: PLC0415
    from simulator.config import SimConfig  # noqa: PLC0415
    from simulator.engine import simulate  # noqa: PLC0415
    from simulator.telemetry import write_parquet  # noqa: PLC0415

    path = tmp_path_factory.mktemp("shift") / "incident_99.parquet"
    write_parquet(simulate(SimConfig(1, 300, robot_count=20), make_controller), path, 5)
    return path


def test_the_holdout_incidents_and_a_missing_tirion_home_stop_the_run(tmp_path: Path) -> None:
    (tmp_path / "profile.json").write_text("{}")
    cfg = NightConfig(
        out=tmp_path / "n", work_root=tmp_path / "w", spec_dir=tmp_path / "s",
        profile=tmp_path / "profile.json", dry_run=True,
    )  # fmt: skip
    arrivals = [
        Arrival(f"incident_{n:02d}", Path(f"x{n}.parquet"), "incident", 0) for n in (8, 9, 12)
    ]
    assert night.preflight(cfg, arrivals) == [
        "incident_09 is a holdout incident",
        "incident_12 is a holdout incident",
    ]
    real = NightConfig(**{**cfg.__dict__, "dry_run": False, "tirion_home": tmp_path / "none"})
    problems = night.preflight(real, arrivals[:1])
    assert any("no settings in the tirion home" in p for p in problems)
    assert any("no replay spec" in p for p in problems)


def test_the_launcher_gives_the_workflow_its_own_tirion_home(tmp_path: Path) -> None:
    cfg = NightConfig(
        out=tmp_path, work_root=tmp_path, spec_dir=tmp_path, profile=tmp_path / "p.json",
        tirion_home=tmp_path / "home",
    )  # fmt: skip
    assert night.Launcher(cfg).env["TIRION_HOME"] == str(tmp_path / "home")
    plain = night.Launcher(NightConfig(**{**cfg.__dict__, "tirion_home": None}))
    assert plain.env.get("TIRION_HOME") != str(tmp_path / "home")


def test_the_status_report_reads_the_log_without_changing_it(tmp_path: Path) -> None:
    run = tmp_path / "night_2030-01-01"
    log = NightLog(run / "log.jsonl")
    log.event("night_started", budget_usd=20.0)
    for name in ("a", "b", "c", "d"):
        log.event("arrived", incident=name, kind="incident")
    log.event("clean", incident="a")
    log.event("flagged", incident="b")
    log.event("workflow_started", incident="b")
    log.event("workflow_started", incident="c")
    log.event("workflow_finished", incident="c", outcome="fix accepted")
    log.event("not_attempted", incident="d", reason="budget")
    before = (run / "log.jsonl").read_bytes()
    text = night_status.report(run)
    assert "running; started" in text and "hash chain intact" in text and "of $20.00" in text
    for line in ("a              clean", "b              running", "c              fix accepted",
                 "d              not attempted: budget"):  # fmt: skip
        assert line in text
    log.event("night_finished")
    assert "finished; started" in night_status.report(run)
    assert before in (run / "log.jsonl").read_bytes()


def test_the_status_command_picks_the_newest_real_night(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("night_2030-01-01", "night_2030-01-02", "night_2030-01-03_dry"):
        NightLog(tmp_path / "runs" / name / "log.jsonl").event("night_started", budget_usd=1.0)
    assert night_status.latest(tmp_path / "runs").name == "night_2030-01-02"
    monkeypatch.setattr(night_status.codebase, "REPO", tmp_path)
    night_status.main([])
    assert "night_2030-01-02" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no night run"):
        night_status.latest(tmp_path / "nowhere")


def test_run_one_still_has_no_spec_path_in_its_analyst_step() -> None:
    source = Path(run_one.__file__).read_text(encoding="utf-8")
    analyse = source[source.index("def _analyse") : source.index("def _fix")]
    assert "spec" not in analyse
