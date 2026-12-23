"""The night runner: shifts arrive on a schedule, the Watcher scans each, flagged ones are fixed.

    python -m crew.night --hours 6 --interval-min 30 --budget 20

A shift file "arrives" every interval (it is linked into an inbox). The Watcher scans it. A
flagged shift joins a queue, ordered by the minutes lost above usual (worst first), and at most
two Omega workflows run at once. Spending is read from the saved step costs: when it reaches the
cap, new model work stops. Everything the runner does goes into a timestamped, hash-chained log.

When a model call fails because the provider is unusable, the incident is put back on the queue
and all model work pauses. After the wait the runner makes one small check call; it carries on
once that works. Arrivals and their Watcher scans keep their schedule throughout. Arrivals stop
after the window, queued incidents may run on, and whatever is still queued at the hard stop
(09:30 local) is "not attempted: provider down".
"""

import argparse
import hashlib
import heapq
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from crew import checker, codebase, tirion_home
from crew.profile import PROFILE_PATH
from crew.staged import NOT_ATTEMPTED, STOP_FLAG_ENV, clear_provider_down
from crew.tirion_cli import binary, short_error
from simulator.safepath import cli_path

WORKFLOW = codebase.REPO / "crew" / "omega" / "incident_workflow.mjs"
FAKE_TIRION = codebase.REPO / "crew" / "fake_tirion.py"
OMEGA_CORE = Path.home() / "omega-examples" / "packages" / "core" / "dist" / "index.js"
RESERVE_USD = 2.5  # the most one incident has cost so far is about $2.1
MIN_FREE_MB = 700  # a workflow's replay needs about 1 GB; do not start one into a full machine
REASON_CHARS = 160  # how much of a failure's reason the morning summary's table shows
MAX_RESTARTS = 2
HEARTBEAT_S = 900.0  # a quarter of an hour: proof the runner is alive with nothing to do
PROVIDER_WAIT_S = 3600.0  # an hour between probes while the provider is unusable
HARD_STOP_HOUR = 9.5  # 09:30 local: whatever is still queued then is not attempted
PROBE_TIMEOUT_S = 300
STOP_FLAG = "STOP_MODEL_CALLS"
HOLDOUT_INCIDENTS = ("incident_09", "incident_10", "incident_11", "incident_12")  # never tuned on
# Every problem type starts at shadow: the crew only proposes, a human decides.
TRUST_LEVELS = {"code_bug": "shadow", "worn_part": "shadow", "false_alarm": "shadow"}
APPROVAL_LINE = "Every fix tonight waits for human approval."
DRY_RUN_FAKE_TIRION = {
    "FAKE_TIRION_SLEEP": "4",
    "FAKE_TIRION_CAUSES": "code_bug,code_bug,worn_part,false_alarm",
    "FAKE_TIRION_DOWN_SOURCES": "incident_03",
}


@dataclass(frozen=True)
class Arrival:
    """A shift file that turns up at ``at_s`` seconds into the night."""

    name: str
    path: Path
    kind: str  # "incident" or "healthy"
    at_s: float


@dataclass(frozen=True)
class NightConfig:
    """Everything that shapes one night."""

    out: Path
    work_root: Path
    spec_dir: Path
    profile: Path
    hours: float = 6.0
    interval_s: float = 1800.0
    budget_usd: float = 20.0
    max_parallel: int = 2
    poll_s: float = 5.0
    code_ref: str = codebase.CODE_REF
    dry_run: bool = False
    tirion_bin: str | None = None
    tirion_home: Path | None = None  # the nested tirion's own home; None uses the user's
    allow_holdout: bool = False  # the holdout incidents are off limits unless a run says otherwise
    provider_wait_s: float = PROVIDER_WAIT_S
    hard_stop_s: float | None = None  # None: work it out from the wall clock at the start

    @property
    def runs(self) -> Path:
        """Where each incident's steps are saved."""
        return self.out / "incidents"


def build_schedule(
    incidents: Sequence[Path], healthy: Sequence[Path], interval_s: float, hours: float
) -> list[Arrival]:
    """Two incidents, then a healthy shift, and so on, one arrival per interval.

    Once the incidents run out the healthy shifts come round again, so the Watcher keeps
    scanning on its normal schedule for the whole window.
    """
    count = math.ceil(hours * 3600 / interval_s)
    order: list[tuple[str, Path]] = []
    i = h = 0
    while len(order) < count and (i < len(incidents) or h < len(healthy)):
        for _ in range(2):
            if i < len(incidents) and len(order) < count:
                order.append(("incident", incidents[i]))
                i += 1
        if h < len(healthy) and len(order) < count:
            order.append(("healthy", healthy[h]))
            h += 1
    fill = 0
    while len(order) < count and healthy:  # fill the rest of the window with healthy shifts
        order.append(("healthy", healthy[fill % len(healthy)]))
        fill += 1
    seen: Counter[str] = Counter()
    arrivals = []
    for n, (kind, path) in enumerate(order):
        seen[path.stem] += 1
        again = seen[path.stem]
        name = path.stem if again == 1 else f"{path.stem}_r{again}"
        arrivals.append(Arrival(name, path, kind, n * interval_s))
    return arrivals


def seconds_until_hard_stop(now: datetime, hour: float = HARD_STOP_HOUR) -> float:
    """Seconds from ``now`` to the next local time of day ``hour`` (9.5 means 09:30)."""
    stop = now.replace(hour=int(hour), minute=round((hour % 1) * 60), second=0, microsecond=0)
    if stop <= now:
        stop += timedelta(days=1)
    return (stop - now).total_seconds()


def _digest(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()[:16]


class NightLog:
    """An append-only JSON-lines log. Each record carries the hash of the line before it."""

    def __init__(self, path: Path, clock: Callable[[], datetime] | None = None) -> None:
        self.path = path
        self.clock = clock or (lambda: datetime.now(UTC))
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        self.last = _digest(lines[-1]) if lines else "genesis"
        self.count = len(lines)

    def event(self, name: str, **data: Any) -> None:
        """Append one record."""
        record = {"t": self.clock().isoformat(timespec="seconds"), "seq": self.count}
        record |= {"event": name, **data, "prev": self.last}
        line = json.dumps(record, sort_keys=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        self.last, self.count = _digest(line), self.count + 1


def verify_log(path: Path) -> tuple[bool, int]:
    """True if every record's ``prev`` is the hash of the line before it."""
    last, lines = "genesis", path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if json.loads(line)["prev"] != last:
            return False, len(lines)
        last = _digest(line)
    return True, len(lines)


def _cost_in(path: Path, keys: tuple[str, ...]) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in keys:
        data = data.get(key, {})
    return float(data.get("cost_usd") or 0.0)


def spend(runs: Path) -> float:
    """Model cost so far, from the costs each finished step saved."""
    total = sum(_cost_in(p, ("meta", "usage")) for p in runs.glob("*/analysis.json"))
    total += sum(_cost_in(p, ("usage",)) for p in runs.glob("*/fix_*_meta.json"))
    return round(total, 6)


class Job(Protocol):
    """A running command."""

    def poll(self) -> int | None:
        """Exit code, or None while it runs."""

    def output(self) -> str:
        """What it printed so far."""

    def error(self) -> str:
        """The end of what it wrote to stderr."""


class ProcJob:
    """A subprocess whose output goes to files, so a full pipe can never block it."""

    def __init__(self, command: list[str], env: dict[str, str], cwd: Path, stem: Path) -> None:
        stem.parent.mkdir(parents=True, exist_ok=True)
        self._out, self._err = stem.with_suffix(".out"), stem.with_suffix(".err")
        with self._out.open("w") as out, self._err.open("w") as err:
            self._proc = subprocess.Popen(
                command, cwd=cwd, env=env, stdout=out, stderr=err, start_new_session=True
            )

    def poll(self) -> int | None:
        """Exit code, or None while it runs."""
        return self._proc.poll()

    def output(self) -> str:
        """What it printed."""
        return self._out.read_text(encoding="utf-8")

    def error(self) -> str:
        """The last 400 characters of stderr."""
        return self._err.read_text(encoding="utf-8")[-400:]


class Launcher:
    """Starts the Watcher scan and the Omega workflow for a shift."""

    def __init__(self, cfg: NightConfig) -> None:
        self.cfg = cfg
        common = [
            "--runs", str(cfg.runs), "--work-root", str(cfg.work_root),
            "--spec-dir", str(cfg.spec_dir), "--profile", str(cfg.profile),
            "--code-ref", cfg.code_ref,
        ]  # fmt: skip
        self.common = [*common, "--dry-run"] if cfg.dry_run else common
        self.env = {
            **os.environ,
            "PYTHON_BIN": sys.executable,
            "CREW_STAGED_ARGS": json.dumps(self.common),
            STOP_FLAG_ENV: str(cfg.out / STOP_FLAG),
            "OMEGA_CORE": str(OMEGA_CORE),
        }
        if cfg.tirion_bin:
            self.env["TIRION_BIN"] = cfg.tirion_bin
        if cfg.tirion_home:
            self.env["TIRION_HOME"] = str(cfg.tirion_home)
        if cfg.dry_run:  # what the rehearsal's fake tirion does; kept out of os.environ
            for name, value in DRY_RUN_FAKE_TIRION.items():
                self.env.setdefault(name, value)

    def _stem(self, arrival: Arrival, what: str) -> Path:
        return self.cfg.out / "jobs" / f"{arrival.name}.{what}"

    def scan(self, arrival: Arrival) -> Job:
        """``python -m crew.staged watch``."""
        command = [sys.executable, "-B", "-m", "crew.staged", "watch", str(arrival.path)]
        return ProcJob(
            [*command, *self.common], self.env, codebase.REPO, self._stem(arrival, "scan")
        )

    def workflow(self, arrival: Arrival) -> Job:
        """The Omega workflow; a restart resumes from its saved checkpoint."""
        command = ["node", str(WORKFLOW), str(arrival.path), str(self.cfg.runs / arrival.name)]
        return ProcJob(command, self.env, codebase.REPO, self._stem(arrival, "workflow"))

    def probe(self) -> bool:
        """One small model call: True when the provider works again."""
        command = [sys.executable, "-B", "-m", "crew.tirion_home", "check", "--role", "analyst"]
        if self.cfg.tirion_home:
            command += ["--home", str(self.cfg.tirion_home)]
        done = subprocess.run(
            command,
            cwd=codebase.REPO,
            env=self.env,
            capture_output=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
        return done.returncode == 0


def available_mb() -> int | None:
    """Memory this machine could still hand out, or None where that is not knowable."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        return None
    return None


def subagent_events(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """What Omega reported about each subagent it ran for this incident, step by step.

    A Fixer attempt is launched as an Omega subagent, and the attempt's own record keeps the
    events Omega traced (``subagent.started``, the terminal event, and the status and exit code it
    carries). Repeating them here puts them in the night's own log, which is the file that has to
    show what the runner did without anyone opening an incident folder.
    """
    return [
        {"step": step["step"], **event}
        for step in summary.get("steps", [])
        for event in step.get("omega_events") or []
    ]


def _mark_not_attempted(cfg: NightConfig, name: str, reason: str, detail: str = "") -> None:
    out = cfg.runs / name
    out.mkdir(parents=True, exist_ok=True)
    record = {"reason": reason, "step": "queue", "detail": detail}
    (out / NOT_ATTEMPTED).write_text(json.dumps(record) + "\n")


class Night:
    """The state of one night, advanced by ``tick``."""

    def __init__(
        self,
        cfg: NightConfig,
        launcher: Any,
        arrivals: list[Arrival],
        log: NightLog,
        hard_stop_s: float = float("inf"),
    ):
        self.cfg, self.launcher, self.log = cfg, launcher, log
        self.hard_stop_s = hard_stop_s
        self.paused: dict[str, Any] | None = None  # set while the provider is unusable
        self.pending = list(arrivals)
        self.by_name = {a.name: a for a in arrivals}
        self.results: dict[str, dict[str, Any]] = {
            a.name: {"kind": a.kind, "arrived_s": a.at_s, "status": "waiting"} for a in arrivals
        }
        self.scans: dict[str, Job] = {}
        self.queue: list[tuple[float, int, str]] = []
        self.running: dict[str, Job] = {}
        self.restarts: dict[str, int] = {}
        self.waiting_for_memory = False
        self.stopped = False
        self._seq = 0
        self._now_s = 0.0

    @property
    def busy(self) -> bool:
        """True while anything is left to do."""
        return bool(self.pending or self.scans or self.queue or self.running)

    def tick(self, now_s: float) -> None:
        """Do whatever is due at ``now_s`` seconds into the night."""
        self._now_s = now_s
        self._arrivals(now_s)
        self._scans()  # arrivals and their Watcher scans keep their schedule while paused
        self._probe_provider(now_s)
        spent = spend(self.cfg.runs)
        if not self.stopped and spent >= self.cfg.budget_usd:
            self.stopped = True
            (self.cfg.out / STOP_FLAG).write_text("budget reached\n")
            self.log.event("budget_reached", spent_usd=spent, cap_usd=self.cfg.budget_usd)
        self._dispatch(spent, out_of_time=now_s >= self.hard_stop_s)
        self._finished()

    def _arrivals(self, now_s: float) -> None:
        while self.pending and self.pending[0].at_s <= now_s:
            arrival = self.pending.pop(0)
            self.log.event(
                "arrived", incident=arrival.name, kind=arrival.kind, file=str(arrival.path)
            )
            self.scans[arrival.name] = self.launcher.scan(arrival)
            self.results[arrival.name]["status"] = "scanning"

    def _guard(self, name: str, what: str, work: Callable[[], None]) -> None:
        """Do one incident's bookkeeping. Trouble with one incident must never end the night."""
        try:
            work()
        except Exception as error:  # the type name leads, so a long path cannot crowd it out
            reason = f"{type(error).__name__}: {short_error(str(error))}"
            self.results[name].update(status=f"{what} failed", error_reason=reason)
            self.log.event("runner_error", incident=name, step=what, error=reason)

    def _scans(self) -> None:
        for name, job in list(self.scans.items()):
            code = job.poll()
            if code is None:
                continue
            del self.scans[name]
            self._guard(name, "scan", lambda n=name, j=job, c=code: self._scanned(n, j, c))

    def _scanned(self, name: str, job: Job, code: int) -> None:
        """Record what the Watcher found, and queue the shift if it was flagged."""
        if code != 0:
            reason = short_error(job.error())
            self.results[name].update(status="scan failed", error_reason=reason)
            self.log.event("scan_failed", incident=name, exit_code=code, error=reason)
            return
        report = json.loads(job.output().strip().splitlines()[-1])
        self.results[name]["flagged"] = report["flagged"]
        if not report["flagged"]:
            self.results[name]["status"] = "clean"
            self.log.event("clean", incident=name)
            return
        lost = float(report.get("fleet_minutes_lost_above_usual") or 0.0)
        heapq.heappush(self.queue, (-lost, self._seq, name))
        self._seq += 1
        self.results[name].update(status="queued", minutes_lost_above_usual=lost)
        self.log.event("flagged", incident=name, minutes_lost_above_usual=lost)

    def _pause_provider(self, name: str, message: str, now_s: float) -> None:
        """Stop all model work, and try the provider again after the wait."""
        if self.paused is not None:
            self.paused["probe_at"] = min(self.paused["probe_at"], now_s + self.cfg.provider_wait_s)
            return
        self.paused = {
            "message": message,
            "started_s": now_s,
            "probe_at": now_s + self.cfg.provider_wait_s,
        }
        self.log.event(
            "provider_paused", incident=name, message=message, wait_s=self.cfg.provider_wait_s
        )

    def _probe_provider(self, now_s: float) -> None:
        """When a pause is due a check, make one small call and carry on if it worked."""
        if self.paused is None or now_s < self.paused["probe_at"]:
            return
        try:
            back = bool(self.launcher.probe())
        except Exception as error:
            self.log.event(
                "provider_probe_error", error=short_error(f"{type(error).__name__}: {error}")
            )
            back = False
        if back:
            self.log.event("provider_resumed", paused_s=round(now_s - self.paused["started_s"]))
            self.paused = None
            return
        self.paused["probe_at"] = now_s + self.cfg.provider_wait_s
        self.log.event("provider_still_down", wait_s=self.cfg.provider_wait_s)

    def _dispatch(self, spent: float, *, out_of_time: bool) -> None:
        if out_of_time:
            self._give_up(*self._stop_reason())
            return
        if self.paused is not None:
            return  # no model work at all while the provider is unusable
        while self.queue and len(self.running) < self.cfg.max_parallel:
            affordable = spent + RESERVE_USD * (len(self.running) + 1) <= self.cfg.budget_usd
            if self.stopped or (not affordable and not self.running):
                self._give_up("budget")
            elif not affordable:
                return  # wait for a running workflow to finish and show its real cost
            elif self.running and self._short_of_memory():
                return  # one more replay now would push the machine into swap or an OOM kill
            else:
                _, _, name = heapq.heappop(self.queue)
                self.running[name] = self.launcher.workflow(self.by_name[name])
                self.results[name]["status"] = "running"
                self.log.event("workflow_started", incident=name, spent_usd=spent)
        if self.queue and self.stopped:
            self._give_up("budget")

    def _stop_reason(self) -> tuple[str, str]:
        if self.paused is not None:
            return "provider down", str(self.paused["message"])
        return "out of time", ""

    def _short_of_memory(self) -> bool:
        """True while the machine has too little free memory to take another workflow."""
        free = available_mb()
        short = free is not None and free < MIN_FREE_MB
        if short != self.waiting_for_memory:  # log the change, not every poll
            self.waiting_for_memory = short
            self.log.event("memory", free_mb=free, waiting=short, floor_mb=MIN_FREE_MB)
        return short

    def _give_up(self, reason: str, detail: str = "") -> None:
        while self.queue:
            _, _, name = heapq.heappop(self.queue)
            _mark_not_attempted(self.cfg, name, reason, detail)
            self.results[name].update(
                status=f"not attempted: {reason}", error_reason=detail or None
            )
            self.log.event("not_attempted", incident=name, reason=reason, detail=detail)

    def _finished(self) -> None:
        for name, job in list(self.running.items()):
            code = job.poll()
            if code is None:
                continue
            del self.running[name]
            self._guard(name, "workflow", lambda n=name, j=job, c=code: self._ended(n, j, c))

    def _ended(self, name: str, job: Job, code: int) -> None:
        """Record a finished workflow, or restart one that crashed for an unrecorded reason."""
        if code == 0:
            summary = json.loads((self.cfg.runs / name / "summary.json").read_text("utf-8"))
            if str(summary["outcome"]).startswith("not attempted: provider down"):
                self._requeue(name, str(summary.get("reason_detail") or "provider down"))
                return
            self.results[name].update(
                status=summary["outcome"],
                cause=summary.get("cause"),
                needs_human=summary.get("needs_human", False),
                model_cost_usd=summary["model_cost_usd"],
                seconds=summary["total_seconds"],
                error_reason=summary.get("reason_detail") or None,
            )
            self.log.event(
                "workflow_finished",
                incident=name,
                outcome=summary["outcome"],
                subagent_events=subagent_events(summary),
            )
            return
        reason = short_error(job.error())
        # A step that already wrote down why it stopped has nothing to gain from a restart.
        recorded = (self.cfg.runs / name / NOT_ATTEMPTED).exists()
        if not recorded and self.restarts.get(name, 0) < MAX_RESTARTS:
            self.restarts[name] = self.restarts.get(name, 0) + 1
            self.log.event("workflow_crashed_restarting", incident=name, error=reason)
            self.running[name] = self.launcher.workflow(self.by_name[name])
            return
        self.results[name].update(status="workflow failed", error_reason=reason)
        self.log.event("workflow_failed", incident=name, error=reason)

    def wind_up(self, now_s: float) -> None:
        """The last pass, at the hard stop: nothing more can start, so record what is left."""
        self._now_s = now_s
        self._scans()  # a scan that has just finished still gets its verdict written down
        self._give_up(*self._stop_reason())

    def _requeue(self, name: str, message: str) -> None:
        """The provider, not this incident, is at fault: put it back and pause the model work."""
        out = self.cfg.runs / name
        for leftover in ("omega_done.json", "omega_checkpoint.json"):
            (out / leftover).unlink(missing_ok=True)  # so the workflow runs again from its start
        cleared = clear_provider_down(out)  # and so the refused steps are actually redone
        lost = float(self.results[name].get("minutes_lost_above_usual") or 0.0)
        heapq.heappush(self.queue, (-lost, self._seq, name))
        self._seq += 1
        self.results[name].update(status="queued (provider down)", error_reason=message)
        self.log.event(
            "requeued", incident=name, reason="provider down", detail=message, redo=cleared
        )
        self._pause_provider(name, message, self._now_s)


def run_night(
    cfg: NightConfig,
    launcher: Any,
    arrivals: list[Arrival],
    log: NightLog,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, dict[str, Any]]:
    """Run the night and return the result of each arrival.

    The runner stays up for the whole ``cfg.hours`` window even with nothing left to do: the
    Watcher keeps scanning the arrivals that are still to come and a heartbeat is logged every
    quarter of an hour. Work queued by the end of the window may run on until the hard stop,
    which also cuts the window short if it falls first.
    """
    started = clock()
    (cfg.out / STOP_FLAG).unlink(missing_ok=True)
    hard_stop_s = cfg.hard_stop_s
    if hard_stop_s is None:  # metadata only: the simulation never reads a clock
        hard_stop_s = seconds_until_hard_stop(datetime.now().astimezone())
    log.event(
        "night_started", arrivals=len(arrivals), hours=cfg.hours, budget_usd=cfg.budget_usd,
        max_parallel=cfg.max_parallel, dry_run=cfg.dry_run, argv=sys.argv, pid=os.getpid(),
        stdin_is_tty=sys.stdin.isatty(), hard_stop_s=round(hard_stop_s),
        provider_wait_s=cfg.provider_wait_s,
    )  # fmt: skip
    night = Night(cfg, launcher, arrivals, log, hard_stop_s)
    window_s = cfg.hours * 3600
    beat_at = HEARTBEAT_S
    now_s = clock() - started
    while (night.busy or now_s < window_s) and now_s < hard_stop_s:
        night.tick(now_s)
        if now_s >= beat_at:
            log.event(
                "heartbeat",
                elapsed_s=round(now_s),
                window_s=round(window_s),
                to_arrive=len(night.pending),
                scanning=len(night.scans),
                queued=len(night.queue),
                running=len(night.running),
                spent_usd=spend(cfg.runs),
            )
            beat_at += HEARTBEAT_S * (1 + (now_s - beat_at) // HEARTBEAT_S)
        sleep(cfg.poll_s)
        now_s = clock() - started
    night.wind_up(now_s)
    log.event("night_finished", spent_usd=spend(cfg.runs), elapsed_s=round(now_s))
    return night.results


def pauses_from_log(path: Path) -> list[dict[str, str]]:
    """Every provider pause the log recorded, with its start, its end and the provider's words."""
    found: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["event"] == "provider_paused":
            found.append(
                {"start": record["t"], "end": "", "message": str(record.get("message") or "")}
            )
        elif record["event"] == "provider_resumed" and found:
            found[-1]["end"] = record["t"]
    return found


def _pause_lines(pauses: list[dict[str, str]]) -> list[str]:
    if not pauses:
        return ["- Provider pauses: none"]
    return [
        f"- Provider pauses: {len(pauses)}",
        "",
        "| Paused at | Back at | Provider's message |",
        "| --- | --- | --- |",
        *(
            f"| {p['start']} | {p['end'] or 'still down at the hard stop'} "
            f"| {p['message'][:REASON_CHARS] or '-'} |"
            for p in pauses
        ),
    ]


def _reason(result: dict[str, Any]) -> str:
    """One table cell: why this shift failed or was not attempted, kept to one line."""
    text = str(result.get("error_reason") or "").strip()
    if not text:
        return "-"
    return text if len(text) <= REASON_CHARS else text[: REASON_CHARS - 1] + "…"


def write_summary(cfg: NightConfig, results: dict[str, dict[str, Any]], log_path: Path) -> Path:
    """The morning summary, in Markdown."""
    ok, events = verify_log(log_path)
    flagged = [n for n, r in results.items() if r.get("flagged")]
    fixed = [n for n in flagged if str(results[n]["status"]).startswith("fix accepted")]
    human = [n for n in flagged if results[n].get("needs_human")]
    skipped = [n for n in flagged if str(results[n]["status"]).startswith("not attempted")]
    broken = [n for n, r in results.items() if "failed" in str(r["status"])]
    rows = [
        f"| {n} | {r['kind']} | {int(r['arrived_s'] // 60)} min | {r.get('flagged', '-')} "
        f"| {r.get('cause') or '-'} | {r['status']} | {r.get('model_cost_usd') or '-'} "
        f"| {_reason(r)} |"
        for n, r in results.items()
    ]
    lines = [
        f"# Night summary {cfg.out.name}",
        "",
        f"- Shifts arrived: {len(results)}; flagged: {len(flagged)}; fixes accepted: {len(fixed)}",
        f"- Flagged for a human (partial fixes): {', '.join(human) or 'none'}",
        f"- Not attempted: {', '.join(skipped) or 'none'}",
        f"- Failed: {', '.join(broken) or 'none'} (each failure's reason is in the table)",
        f"- Model spend: ${spend(cfg.runs):.2f} of ${cfg.budget_usd:.2f} (tirion's estimate)",
        f"- Log: {events} events, hash chain {'intact' if ok else 'BROKEN'}; `{log_path.name}`",
        *_pause_lines(pauses_from_log(log_path)),
        "",
        "| Shift | Kind | Arrived | Flagged | Cause | Outcome | Model cost USD | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
        *scorecard(results),
        "",
        "The log lists every action the runner took and no input from a person. It is evidence,",
        "not proof: it cannot show that nobody restarted the machine or edited a file.",
    ]
    path = cfg.out / "morning_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _real_run_problems(cfg: NightConfig, arrivals: Sequence[Arrival]) -> list[str]:
    problems = []
    if not OMEGA_CORE.is_file():
        problems.append(f"Omega is not built at {OMEGA_CORE}")
    for program in ("node", binary()):
        if shutil.which(program) is None:
            problems.append(f"{program} is not on PATH")
    if cfg.tirion_home and not tirion_home.settings_file(cfg.tirion_home).is_file():
        problems.append(f"no settings in the tirion home {cfg.tirion_home}")
    try:
        checker.verify_frozen()
    except RuntimeError as error:
        problems.append(str(error))
    problems += [
        f"no replay spec {cfg.spec_dir / (a.name + '.json')}"
        for a in arrivals
        if a.kind == "incident" and not (cfg.spec_dir / f"{a.name}.json").is_file()
    ]
    return problems


def preflight(cfg: NightConfig, arrivals: Sequence[Arrival]) -> list[str]:
    """Reasons the real run could not work; empty when it is ready."""
    problems = []
    if not cfg.profile.is_file():
        problems.append(f"no Watcher profile at {cfg.profile}")
    if not cfg.dry_run:
        problems += _real_run_problems(cfg, arrivals)
    problems += [f"{a.path} is in the holdout set" for a in arrivals if "holdout" in a.path.parts]
    if not cfg.allow_holdout:
        problems += [
            f"{a.name} is a holdout incident" for a in arrivals if a.name in HOLDOUT_INCIDENTS
        ]
    return problems


def scorecard(results: dict[str, dict[str, Any]]) -> list[str]:
    """The trust table: how many of each problem type were diagnosed, and at what level."""
    counts = Counter(str(r["cause"]) for r in results.values() if r.get("cause"))
    return [
        "## Trust scorecard",
        "",
        APPROVAL_LINE,
        "",
        "| Problem type | Diagnoses | Correct | Level |",
        "| --- | --- | --- | --- |",
        *(
            f"| {kind} | {counts.get(kind, 0)} | - | {level} |"
            for kind, level in TRUST_LEVELS.items()
        ),
        "",
        "Correct is filled in tomorrow from the answer key.",
    ]


def _expand(patterns: Sequence[str]) -> list[Path]:
    return [p for pattern in patterns for p in sorted(Path().glob(pattern))]


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Run the overnight loop.")
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--interval-min", type=float, default=30.0)
    parser.add_argument("--budget", type=float, default=20.0)
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument(
        "--incidents", nargs="+", default=["data/incidents/incident_0[1-8].parquet"]
    )
    parser.add_argument("--healthy", nargs="+", default=["data/seeds/*.parquet"])
    parser.add_argument("--profile", type=cli_path, default=PROFILE_PATH)
    parser.add_argument("--spec-dir", type=cli_path, default=Path.home() / "night-shift-replay")
    parser.add_argument("--dry-run", action="store_true", help="fake tirion, fake replays")
    parser.add_argument(
        "--provider-wait-min",
        type=float,
        default=PROVIDER_WAIT_S / 60,
        help="minutes to wait before checking an unusable provider again",
    )
    parser.add_argument(
        "--allow-holdout-incidents",
        action="store_true",
        help="let incidents 09-12 arrive; they are off limits by default",
    )
    args = parser.parse_args(argv)
    out = codebase.REPO / "runs" / f"night_{args.date}{'_dry' if args.dry_run else ''}"
    work = out / "work" if args.dry_run else Path.home() / "night-shift-work" / f"night_{args.date}"
    cfg = NightConfig(
        out=out,
        work_root=work,
        spec_dir=out / "specs" if args.dry_run else args.spec_dir,
        profile=args.profile,
        hours=args.hours,
        interval_s=args.interval_min * 60,
        budget_usd=args.budget,
        max_parallel=args.max_parallel,
        poll_s=2.0 if args.dry_run else 10.0,
        dry_run=args.dry_run,
        tirion_bin=str(FAKE_TIRION) if args.dry_run else None,
        tirion_home=None if args.dry_run else tirion_home.ensure(),
        allow_holdout=args.allow_holdout_incidents,
        provider_wait_s=args.provider_wait_min * 60,
    )
    arrivals = build_schedule(
        _expand(args.incidents), _expand(args.healthy), cfg.interval_s, cfg.hours
    )
    problems = preflight(cfg, arrivals)
    if problems:
        sys.exit("not ready:\n  " + "\n  ".join(problems))
    log = NightLog(out / "log.jsonl")
    results = run_night(cfg, Launcher(cfg), arrivals, log)
    print(f"wrote {write_summary(cfg, results, out / 'log.jsonl')}")


if __name__ == "__main__":
    main()
