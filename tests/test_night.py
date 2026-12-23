"""The night runner, driven by fake scans, fake workflows and a fake clock."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from crew import codebase, night
from crew.night import Arrival, NightConfig, NightLog, run_night, spend, verify_log


class FakeJob:
    """A command that finishes after ``polls`` polls and then runs ``on_done``."""

    def __init__(self, polls: int, code: int = 0, output: str = "", done: Callable | None = None):
        self.left, self.code, self.text, self.done = polls, code, output, done

    def poll(self) -> int | None:
        if self.left > 0:
            self.left -= 1
            return None
        if self.done:
            self.done()
        return self.code

    def output(self) -> str:
        return self.text

    def error(self) -> str:
        return "boom"


class FakeLauncher:
    """Scans report what ``flagged`` says; workflows cost ``cost`` dollars each."""

    def __init__(self, cfg: NightConfig, flagged: dict[str, float], cost: float = 1.0) -> None:
        self.cfg, self.flagged, self.cost = cfg, flagged, cost
        self.started: list[str] = []
        self.active: set[str] = set()
        self.most_at_once = 0
        self.crashes: dict[str, int] = {}
        self.down: set[str] = set()  # incidents whose workflow reports the provider unusable
        self.probes = 0
        self.heal_after = 1  # the provider comes back on this many checks

    def probe(self) -> bool:
        self.probes += 1
        if self.probes >= self.heal_after:
            self.down.clear()
            return True
        return False

    def scan(self, arrival: Arrival) -> FakeJob:
        report = {"flagged": arrival.name in self.flagged}
        report["fleet_minutes_lost_above_usual"] = self.flagged.get(arrival.name, 0.0)
        return FakeJob(1, output="noise\n" + json.dumps(report))

    def workflow(self, arrival: Arrival) -> FakeJob:
        name = arrival.name
        self.started.append(name)
        self.active.add(name)
        self.most_at_once = max(self.most_at_once, len(self.active))

        def finish() -> None:
            self.active.discard(name)
            out = self.cfg.runs / name
            out.mkdir(parents=True, exist_ok=True)
            if name in self.down:  # no model work happened, so no cost either
                (out / night.NOT_ATTEMPTED).write_text(json.dumps({"reason": "provider down"}))
                (out / "omega_done.json").write_text("{}")
                summary = {
                    "outcome": "not attempted: provider down",
                    "reason_detail": PLAN_GONE_MESSAGE,
                    "model_cost_usd": None,
                    "total_seconds": 20.0,
                }
                (out / "summary.json").write_text(json.dumps(summary))
                return
            meta = {"meta": {"usage": {"cost_usd": self.cost}}}
            (out / "analysis.json").write_text(json.dumps(meta))
            summary = {"outcome": "fix accepted", "cause": "code_bug", "model_cost_usd": self.cost}
            (out / "summary.json").write_text(
                json.dumps({**summary, "total_seconds": 90.0, "steps": FIXER_STEPS})
            )

        if self.crashes.get(name, 0) > 0:
            self.crashes[name] -= 1
            return FakeJob(1, code=1, done=lambda: self.active.discard(name))
        return FakeJob(2, done=finish)


# What a real run's summary records for a Fixer attempt: the events Omega traced for the subagent
# it launched, kept by crew.run_one alongside that step's seconds and cost.
FIXER_STEPS = [
    {"step": "analyst", "seconds": 99.6, "skipped": False, "cost_usd": 0.0118},
    {
        "step": "fixer_1",
        "seconds": 76.0,
        "skipped": False,
        "cost_usd": 0.1041,
        "omega_events": [
            {"kind": "subagent.started", "status": None, "exitCode": None},
            {"kind": "subagent.finished", "status": "succeeded", "exitCode": 0},
        ],
    },
]

PLAN_GONE_MESSAGE = (
    "provider unusable after 1 attempt(s), exit code 1: error: This Claude plan is unavailable."
)


def _config(tmp_path: Path, **changes: Any) -> NightConfig:
    base = {
        "out": tmp_path / "night", "work_root": tmp_path / "work", "spec_dir": tmp_path / "specs",
        "profile": tmp_path / "profile.json", "poll_s": 60.0,
        "provider_wait_s": 120.0, "hard_stop_s": 86400.0,
    }  # fmt: skip
    return NightConfig(**{**base, **changes})


def _arrivals(names: str, at_s: float = 0.0) -> list[Arrival]:
    return [Arrival(n, Path(f"data/{n}.parquet"), "incident", at_s) for n in names.split()]


def _night(cfg: NightConfig, launcher: FakeLauncher, arrivals: list[Arrival]) -> dict[str, Any]:
    clock = {"t": 0.0}

    def sleep(seconds: float) -> None:
        clock["t"] += seconds

    log = NightLog(cfg.out / "log.jsonl")
    return run_night(cfg, launcher, arrivals, log, clock=lambda: clock["t"], sleep=sleep)


def test_the_schedule_alternates_two_incidents_and_a_healthy_shift() -> None:
    incidents = [Path(f"i{n}.parquet") for n in range(4)]
    healthy = [Path(f"h{n}.parquet") for n in range(2)]
    plan = night.build_schedule(incidents, healthy, 1800, 3)
    assert [a.name for a in plan] == ["i0", "i1", "h0", "i2", "i3", "h1"]
    assert [a.at_s for a in plan] == [0, 1800, 3600, 5400, 7200, 9000]
    assert [a.kind for a in plan][:3] == ["incident", "incident", "healthy"]
    assert len(night.build_schedule(incidents, [], 1800, 6)) == 4  # the pool runs out first
    assert len(night.build_schedule(incidents, healthy, 1800, 1)) == 2  # the night ends first


def test_the_log_is_chained_and_tampering_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    log = NightLog(path)
    log.event("one", a=1)
    log.event("two")
    assert verify_log(path) == (True, 2)
    NightLog(path).event("three")  # a restarted runner carries on the chain
    assert verify_log(path) == (True, 3)
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0].replace('"a": 1', '"a": 2'), *lines[1:]]) + "\n")
    assert verify_log(path)[0] is False


def test_spend_adds_up_the_saved_costs(tmp_path: Path) -> None:
    for name, cost in (("a", 0.5), ("b", 0.25)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "analysis.json").write_text(
            json.dumps({"meta": {"usage": {"cost_usd": cost}}})
        )
    (tmp_path / "a" / "fix_1_meta.json").write_text(json.dumps({"usage": {"cost_usd": 1.0}}))
    (tmp_path / "b" / "fix_1_meta.json").write_text(json.dumps({"usage": {"cost_usd": None}}))
    assert spend(tmp_path) == 1.75


def test_flagged_shifts_run_two_at_a_time_worst_first(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    flagged = {"a": 10.0, "b": 50.0, "c": 30.0, "d": 20.0, "e": 40.0}
    launcher = FakeLauncher(cfg, flagged, cost=1.0)
    results = _night(cfg, launcher, _arrivals("a b c d e quiet"))
    assert launcher.started == ["b", "e", "c", "d", "a"] and launcher.most_at_once == 2
    assert results["quiet"]["status"] == "clean" and results["b"]["status"] == "fix accepted"
    assert results["b"]["minutes_lost_above_usual"] == 50.0 and spend(cfg.runs) == 5.0
    events = [
        json.loads(line)["event"] for line in (cfg.out / "log.jsonl").read_text().splitlines()
    ]
    assert events[0] == "night_started" and events[-1] == "night_finished"
    assert verify_log(cfg.out / "log.jsonl")[0]


def test_the_night_log_names_every_subagent_the_fixer_ran(tmp_path: Path) -> None:
    """The Fixer's Tirion call is an Omega subagent, and the log says how each one ended.

    The events live in the attempt's own ``fix_<n>_meta.json`` as well, but the night log is the
    file that has to show what the runner did without anyone opening an incident folder.
    """
    cfg = _config(tmp_path)
    results = _night(cfg, FakeLauncher(cfg, {"a": 10.0}), _arrivals("a"))
    assert results["a"]["status"] == "fix accepted"
    finished = [
        json.loads(line)
        for line in (cfg.out / "log.jsonl").read_text().splitlines()
        if json.loads(line)["event"] == "workflow_finished"
    ]
    assert [(e["kind"], e["status"], e["step"]) for e in finished[0]["subagent_events"]] == [
        ("subagent.started", None, "fixer_1"),
        ("subagent.finished", "succeeded", "fixer_1"),
    ]
    assert verify_log(cfg.out / "log.jsonl")[0]  # the added field is inside the hash chain
    assert night.subagent_events({"outcome": "clean"}) == []  # a night with no attempt at all


def test_the_budget_cap_stops_new_work_and_marks_the_rest(tmp_path: Path) -> None:
    cfg = _config(tmp_path, budget_usd=5.0)
    launcher = FakeLauncher(cfg, {n: 1.0 for n in "abcd"}, cost=3.0)
    results = _night(cfg, launcher, _arrivals("a b c d"))
    assert launcher.started == ["a", "b"]  # $6 spent by two: over the cap
    assert results["c"]["status"] == "not attempted: budget"
    assert (cfg.out / night.STOP_FLAG).exists()
    assert json.loads((cfg.runs / "d" / "not_attempted.json").read_text())["reason"] == "budget"
    text = (cfg.out / "log.jsonl").read_text()
    assert "budget_reached" in text and text.count('"event": "not_attempted"') == 2


def test_a_workflow_is_only_started_if_its_worst_case_still_fits(tmp_path: Path) -> None:
    cfg = _config(tmp_path, budget_usd=5.2)  # room for two reserves; a third would not fit
    launcher = FakeLauncher(cfg, {n: 1.0 for n in "abc"}, cost=1.5)
    results = _night(cfg, launcher, _arrivals("a b c"))
    assert launcher.started == ["a", "b"] and results["c"]["status"] == "not attempted: budget"
    assert spend(cfg.runs) == 3.0 and not (cfg.out / night.STOP_FLAG).exists()


def test_a_second_workflow_waits_while_memory_is_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path)
    launcher = FakeLauncher(cfg, {"a": 5.0, "b": 1.0})
    free = [night.MIN_FREE_MB - 1]
    monkeypatch.setattr(night, "available_mb", lambda: free[0])
    results = _night(cfg, launcher, _arrivals("a b"))
    assert launcher.most_at_once == 1  # never two at once while memory was short
    assert results["a"]["status"] == "fix accepted" and results["b"]["status"] == "fix accepted"
    text = (cfg.out / "log.jsonl").read_text()
    assert '"event": "memory"' in text and '"waiting": true' in text

    free[0] = night.MIN_FREE_MB + 500  # with room again, two run side by side
    roomy = _config(tmp_path, out=tmp_path / "roomy")
    plenty = FakeLauncher(roomy, {"a": 5.0, "b": 1.0})
    _night(roomy, plenty, _arrivals("a b"))
    assert plenty.most_at_once == 2
    monkeypatch.setattr(night, "available_mb", lambda: None)  # unknowable: do not block
    unknown = _config(tmp_path, out=tmp_path / "unknown")
    both = FakeLauncher(unknown, {"a": 5.0, "b": 1.0})
    _night(unknown, both, _arrivals("a b"))
    assert both.most_at_once == 2


def test_the_machines_free_memory_is_read_from_proc(tmp_path: Path) -> None:
    free = night.available_mb()
    assert free is None or free > 0


def test_a_crashed_workflow_is_restarted_up_to_twice(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    launcher = FakeLauncher(cfg, {"a": 1.0, "b": 1.0})
    launcher.crashes = {"a": 2, "b": 3}
    results = _night(cfg, launcher, _arrivals("a b"))
    assert results["a"]["status"] == "fix accepted" and launcher.started.count("a") == 3
    assert results["b"]["status"] == "workflow failed" and launcher.started.count("b") == 3


def test_a_broken_result_for_one_incident_does_not_end_the_night(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    launcher = FakeLauncher(cfg, {"a": 5.0, "b": 1.0})
    normal = launcher.workflow

    def workflow(arrival: Arrival) -> FakeJob:
        job = normal(arrival)
        if arrival.name == "a":
            job.done = None  # exits 0 without writing summary.json
        return job

    launcher.workflow = workflow  # type: ignore[method-assign]
    results = _night(cfg, launcher, _arrivals("a b"))
    assert results["a"]["status"] == "workflow failed"
    assert "FileNotFoundError" in results["a"]["error_reason"]
    assert results["b"]["status"] == "fix accepted"  # the later incident still ran
    assert '"event": "runner_error"' in (cfg.out / "log.jsonl").read_text()


def test_a_scan_with_no_output_is_recorded_and_the_night_goes_on(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    launcher = FakeLauncher(cfg, {"b": 1.0})
    quiet = launcher.scan
    launcher.scan = lambda a: FakeJob(0, output="") if a.name == "a" else quiet(a)  # type: ignore[method-assign]
    results = _night(cfg, launcher, _arrivals("a b"))
    assert results["a"]["status"] == "scan failed" and results["a"]["error_reason"]
    assert results["b"]["status"] == "fix accepted"


def test_a_workflow_that_recorded_why_it_stopped_is_not_restarted(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    launcher = FakeLauncher(cfg, {"a": 1.0})
    launcher.crashes = {"a": 3}
    (cfg.runs / "a").mkdir(parents=True)
    (cfg.runs / "a" / night.NOT_ATTEMPTED).write_text(json.dumps({"reason": "provider down"}))
    results = _night(cfg, launcher, _arrivals("a"))
    assert launcher.started == ["a"]  # no restarts: the step already said why it stopped
    assert results["a"]["status"] == "workflow failed" and results["a"]["error_reason"] == "boom"


def test_the_morning_summary_shows_each_failures_reason(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    plan_gone = "error: This Claude plan is unavailable. Check the session's provider."
    results = {
        "a": {"kind": "incident", "arrived_s": 0, "status": "workflow failed", "flagged": True,
              "error_reason": plan_gone},
        "b": {"kind": "incident", "arrived_s": 1800, "status": "fix accepted", "flagged": True},
    }  # fmt: skip
    NightLog(cfg.out / "log.jsonl").event("night_started", budget_usd=20.0)
    text = night.write_summary(cfg, results, cfg.out / "log.jsonl").read_text()
    assert "| Reason |" in text and plan_gone in text
    assert "- Failed: a (each failure's reason is in the table)" in text
    assert "| - |" in text  # a shift that did not fail has no reason
    long = {**results, "c": {**results["a"], "error_reason": "x" * 500}}
    cell = night._reason(long["c"])
    assert cell.startswith("x") and cell.endswith("…") and len(cell) == night.REASON_CHARS


def test_a_failed_scan_is_recorded_and_the_night_goes_on(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    launcher = FakeLauncher(cfg, {"b": 1.0})
    scan = launcher.scan
    launcher.scan = lambda a: FakeJob(0, code=2) if a.name == "a" else scan(a)  # type: ignore[method-assign]
    results = _night(cfg, launcher, _arrivals("a b"))
    assert results["a"]["status"] == "scan failed" and results["b"]["status"] == "fix accepted"


def test_the_runner_stays_up_for_the_whole_window_with_nothing_left_to_do(tmp_path: Path) -> None:
    """The 2026-12-22 run stopped after 5h26m because its queue emptied; it must not again."""
    cfg = _config(tmp_path, hours=6.0, poll_s=300.0)  # a six-hour window, polled every 5 minutes
    launcher = FakeLauncher(cfg, {"a": 5.0})
    clock = {"t": 0.0}

    def sleep(seconds: float) -> None:
        clock["t"] += seconds

    log = NightLog(cfg.out / "log.jsonl")
    results = run_night(cfg, launcher, _arrivals("a"), log, clock=lambda: clock["t"], sleep=sleep)
    assert results["a"]["status"] == "fix accepted"  # the only work finished early
    events = [json.loads(line) for line in (cfg.out / "log.jsonl").read_text().splitlines()]
    done = next(e for e in events if e["event"] == "night_finished")
    assert done["elapsed_s"] >= 6 * 3600  # at or after --hours, not when the queue emptied
    beats = [e for e in events if e["event"] == "heartbeat"]
    assert len(beats) == 23  # every quarter of an hour, up to the end of the window
    assert [b["elapsed_s"] for b in beats[:3]] == [900, 1800, 2700]
    assert beats[-1]["elapsed_s"] == 20700  # the last quarter-hour mark inside the window
    assert beats[-1]["queued"] == 0 and beats[-1]["running"] == 0
    assert beats[-1]["window_s"] == 21600 and beats[-1]["spent_usd"] == 1.0
    assert events.index(done) > events.index(beats[-1])  # the heartbeats come first


def test_the_window_is_cut_short_by_the_hard_stop(tmp_path: Path) -> None:
    cfg = _config(tmp_path, hours=6.0, poll_s=300.0, hard_stop_s=1800.0)
    launcher = FakeLauncher(cfg, {})
    results = _night(cfg, launcher, _arrivals("quiet"))
    assert results["quiet"]["status"] == "clean"
    events = [json.loads(line) for line in (cfg.out / "log.jsonl").read_text().splitlines()]
    done = next(e for e in events if e["event"] == "night_finished")
    assert 1800 <= done["elapsed_s"] < 6 * 3600  # the hard stop fell first


def test_a_healthy_shift_comes_round_again_to_fill_the_window() -> None:
    incidents = [Path("i0.parquet")]
    healthy = [Path("h0.parquet"), Path("h1.parquet")]
    plan = night.build_schedule(incidents, healthy, 1800, 3)
    assert [a.name for a in plan] == ["i0", "h0", "h1", "h0_r2", "h1_r2", "h0_r3"]
    assert [a.kind for a in plan] == ["incident", *["healthy"] * 5]  # only healthy shifts repeat
    assert [a.path.name for a in plan][3:] == ["h0.parquet", "h1.parquet", "h0.parquet"]
    assert len({a.name for a in plan}) == len(plan)  # every arrival keeps its own folder
    assert night.build_schedule(incidents, [], 1800, 3) == [
        Arrival("i0", incidents[0], "incident", 0)
    ]


def test_nothing_new_starts_after_the_hard_stop(tmp_path: Path) -> None:
    cfg = _config(tmp_path, hard_stop_s=36.0, poll_s=100.0)  # the stop falls inside the first poll
    launcher = FakeLauncher(cfg, {"a": 1.0})
    results = _night(cfg, launcher, _arrivals("a"))
    assert launcher.started == [] and results["a"]["status"] == "not attempted: out of time"


def test_the_hard_stop_is_the_next_half_past_nine_in_the_morning() -> None:
    evening = datetime(2026, 12, 21, 19, 30, tzinfo=UTC)
    assert night.seconds_until_hard_stop(evening) == 14 * 3600
    small_hours = datetime(2026, 12, 22, 3, 0, tzinfo=UTC)
    assert night.seconds_until_hard_stop(small_hours) == 6.5 * 3600
    just_after = datetime(2026, 12, 22, 9, 31, tzinfo=UTC)  # tomorrow's, not a stop in the past
    assert night.seconds_until_hard_stop(just_after) == 24 * 3600 - 60


def test_a_provider_that_goes_down_pauses_the_night_and_the_incident_is_retried(
    tmp_path: Path,
) -> None:
    cfg = _config(tmp_path, provider_wait_s=120.0, poll_s=60.0)
    launcher = FakeLauncher(cfg, {"a": 50.0, "b": 10.0})
    launcher.down = {"b"}  # the provider goes down while the second incident is being fixed
    results = _night(cfg, launcher, _arrivals("a b", at_s=0.0))
    assert launcher.probes == 1  # one small check call brought it back
    assert results["a"]["status"] == "fix accepted"
    assert results["b"]["status"] == "fix accepted"  # retried after the provider came back
    assert launcher.started.count("b") == 2 and launcher.started[0] == "a"  # costliest first
    events = [json.loads(line) for line in (cfg.out / "log.jsonl").read_text().splitlines()]
    names = [e["event"] for e in events]
    assert "provider_paused" in names and "provider_resumed" in names and "requeued" in names
    assert "not_attempted" not in names  # a down provider is not the incident's fault
    paused = next(e for e in events if e["event"] == "provider_paused")
    assert paused["message"] == PLAN_GONE_MESSAGE and paused["incident"] == "b"
    # While paused the incident waits in the queue, and its own record is cleared for the retry.
    assert not (cfg.runs / "b" / night.NOT_ATTEMPTED).exists()
    assert not (cfg.runs / "b" / "omega_done.json").exists()


def test_no_model_work_starts_while_the_provider_is_down(tmp_path: Path) -> None:
    cfg = _config(tmp_path, provider_wait_s=600.0, poll_s=60.0)
    launcher = FakeLauncher(cfg, {"a": 50.0, "b": 10.0, "c": 5.0})
    launcher.down = {"a"}
    launcher.heal_after = 3  # two checks say it is still down, the third brings it back
    results = _night(cfg, launcher, _arrivals("a b c", at_s=0.0))
    assert launcher.probes == 3
    order = launcher.started
    assert order[0] == "a" and order.count("a") == 2
    # b and c only start once the provider is back, so after a's retry was queued again.
    assert set(order[1:]) == {"a", "b", "c"} and all(
        r["status"] == "fix accepted" for r in results.values()
    )
    text = (cfg.out / "log.jsonl").read_text()
    assert text.count('"event": "provider_still_down"') == 2


def test_a_provider_still_down_at_the_hard_stop_leaves_the_queue_not_attempted(
    tmp_path: Path,
) -> None:
    cfg = _config(tmp_path, provider_wait_s=120.0, poll_s=60.0, hard_stop_s=600.0)
    launcher = FakeLauncher(cfg, {"a": 50.0, "b": 10.0})
    launcher.down = {"a", "b"}
    launcher.heal_after = 99  # it never comes back tonight
    results = _night(cfg, launcher, _arrivals("a b", at_s=0.0))
    for name in ("a", "b"):
        assert results[name]["status"] == "not attempted: provider down"
        assert results[name]["error_reason"] == PLAN_GONE_MESSAGE
        saved = json.loads((cfg.runs / name / night.NOT_ATTEMPTED).read_text())
        assert saved["reason"] == "provider down" and saved["detail"] == PLAN_GONE_MESSAGE


def test_the_morning_summary_lists_every_provider_pause(tmp_path: Path) -> None:
    cfg = _config(tmp_path, provider_wait_s=120.0, poll_s=60.0)
    launcher = FakeLauncher(cfg, {"a": 10.0})
    launcher.down = {"a"}
    results = _night(cfg, launcher, _arrivals("a"))
    log = cfg.out / "log.jsonl"
    pauses = night.pauses_from_log(log)
    assert len(pauses) == 1 and pauses[0]["end"] >= pauses[0]["start"]
    assert pauses[0]["message"] == PLAN_GONE_MESSAGE
    text = night.write_summary(cfg, results, log).read_text()
    assert "- Provider pauses: 1" in text and "| Paused at | Back at | Provider's message |" in text
    assert PLAN_GONE_MESSAGE in text and "still down at the hard stop" not in text
    NightLog(log).event("provider_paused", message="gone again")  # a pause with no end yet
    assert "still down at the hard stop" in night.write_summary(cfg, results, log).read_text()


def test_a_probe_that_raises_counts_as_still_down(tmp_path: Path) -> None:
    cfg = _config(tmp_path, provider_wait_s=120.0, poll_s=60.0, hard_stop_s=400.0)
    launcher = FakeLauncher(cfg, {"a": 10.0})
    launcher.down = {"a"}

    def boom() -> bool:
        raise OSError("tirion is not on PATH")

    launcher.probe = boom  # type: ignore[method-assign]
    results = _night(cfg, launcher, _arrivals("a"))
    assert results["a"]["status"] == "not attempted: provider down"
    assert '"event": "provider_probe_error"' in (cfg.out / "log.jsonl").read_text()


def test_the_morning_summary_names_every_shift(tmp_path: Path) -> None:
    cfg = _config(tmp_path, budget_usd=5.0)
    launcher = FakeLauncher(cfg, {"a": 3.0, "b": 2.0, "c": 1.0}, cost=3.0)
    results = _night(cfg, launcher, _arrivals("a b c quiet"))
    results["a"]["needs_human"] = True
    text = night.write_summary(cfg, results, cfg.out / "log.jsonl").read_text()
    assert "Shifts arrived: 4; flagged: 3; fixes accepted: 2" in text
    assert "Flagged for a human (partial fixes): a" in text and "Not attempted: c" in text
    assert "hash chain intact" in text and "$6.00 of $5.00" in text and "| quiet |" in text


def test_the_scorecard_counts_diagnoses_and_starts_every_type_at_shadow(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    results = {
        "a": {"kind": "incident", "arrived_s": 0, "status": "fix accepted", "flagged": True,
              "cause": "code_bug"},
        "b": {"kind": "incident", "arrived_s": 1800, "status": "no fix attempted (worn_part)",
              "flagged": True, "cause": "worn_part"},
        "c": {"kind": "incident", "arrived_s": 3600, "status": "fix accepted", "flagged": True,
              "cause": "code_bug"},
    }  # fmt: skip
    lines = night.scorecard(results)
    assert "Every fix tonight waits for human approval." in lines
    assert "| code_bug | 2 | - | shadow |" in lines
    assert "| worn_part | 1 | - | shadow |" in lines
    assert "| false_alarm | 0 | - | shadow |" in lines
    assert set(night.TRUST_LEVELS.values()) == {"shadow"}
    NightLog(cfg.out / "log.jsonl").event("night_started", budget_usd=20.0)
    text = night.write_summary(cfg, results, cfg.out / "log.jsonl").read_text()
    assert "## Trust scorecard" in text and "| code_bug | 2 | - | shadow |" in text
    assert "Correct is filled in tomorrow from the answer key." in text


def test_the_holdout_incidents_arrive_only_when_the_run_says_so(tmp_path: Path) -> None:
    (tmp_path / "profile.json").write_text("{}")
    arrivals = _arrivals("incident_07 incident_09 incident_12")
    strict = _config(tmp_path, dry_run=True)
    assert night.preflight(strict, arrivals) == [
        "incident_09 is a holdout incident",
        "incident_12 is a holdout incident",
    ]
    tonight = _config(tmp_path, dry_run=True, allow_holdout=True)
    assert night.preflight(tonight, arrivals) == []
    held = [Arrival("h", Path("data/holdout/day_01.parquet"), "healthy", 0)]
    assert night.preflight(tonight, held)  # the holdout healthy days stay off limits


def test_the_real_run_is_checked_before_it_starts(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    arrivals = _arrivals("incident_01") + [
        Arrival("h", Path("data/holdout/h.parquet"), "healthy", 0)
    ]
    problems = night.preflight(cfg, arrivals)
    assert any("no Watcher profile" in p for p in problems)
    assert any("no replay spec" in p and "incident_01" in p for p in problems)
    assert any("holdout" in p for p in problems)
    ready = _config(tmp_path, dry_run=True)
    (tmp_path / "profile.json").write_text("{}")
    assert night.preflight(ready, arrivals[:1]) == []


def test_the_command_line_builds_a_night_and_writes_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(codebase, "REPO", tmp_path / "repo")
    for name in ("data/incidents/incident_01.parquet", "data/seeds/shift_11.parquet"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    (tmp_path / "profile.json").write_text("{}")
    seen: dict[str, Any] = {}

    def fake_run(cfg: NightConfig, launcher: Any, arrivals: list[Arrival], log: NightLog) -> Any:
        seen.update(cfg=cfg, arrivals=arrivals, launcher=launcher)
        log.event("night_started")
        return {a.name: {"kind": a.kind, "arrived_s": a.at_s, "status": "clean"} for a in arrivals}

    monkeypatch.setattr(night, "run_night", fake_run)
    args = ["--dry-run", "--date", "2030-01-02", "--profile", "profile.json", "--hours", "1"]
    night.main([*args, "--healthy", "data/seeds/*.parquet", "--interval-min", "5"])
    cfg = seen["cfg"]
    assert cfg.out.name == "night_2030-01-02_dry" and cfg.interval_s == 300 and cfg.dry_run
    names = [a.name for a in seen["arrivals"]]
    assert names[:3] == ["incident_01", "shift_11", "shift_11_r2"]  # the window is filled
    assert len(names) == 12 and len(set(names)) == 12  # one hour at five-minute intervals
    assert "--dry-run" in seen["launcher"].common
    assert "night_2030-01-02_dry/morning_summary.md" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no Watcher profile"):
        night.main([*args[:-4], "--profile", "none.json"])


def test_the_launcher_starts_the_scan_and_the_workflow_as_subprocesses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[tuple[list[str], dict[str, str]]] = []

    class Proc:
        def poll(self) -> int:
            return 0

    def popen(command: list[str], **kwargs: Any) -> Proc:
        started.append((command, kwargs["env"]))
        return Proc()

    monkeypatch.setattr(night.subprocess, "Popen", popen)
    cfg = _config(tmp_path, dry_run=True, tirion_bin="/fake/tirion")
    launcher = night.Launcher(cfg)
    arrival = Arrival("incident_01", tmp_path / "incident_01.parquet", "incident", 0)
    scan, workflow = launcher.scan(arrival), launcher.workflow(arrival)
    assert scan.poll() == 0 and workflow.output() == "" and workflow.error() == ""
    (scan_cmd, _), (flow_cmd, env) = started
    assert scan_cmd[-len(launcher.common) - 2 :][:2] == ["watch", str(arrival.path)]
    assert flow_cmd[0] == "node" and flow_cmd[-1] == str(cfg.runs / "incident_01")
    assert env["TIRION_BIN"] == "/fake/tirion" and env[night.STOP_FLAG_ENV].endswith(
        night.STOP_FLAG
    )
    assert "--dry-run" in json.loads(env["CREW_STAGED_ARGS"])
