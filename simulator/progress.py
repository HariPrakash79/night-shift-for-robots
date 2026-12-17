"""Progress line and stall limit for long runs. Real time is only displayed, never simulated."""

import time
from collections.abc import MutableSequence
from typing import TextIO

import numpy as np

STALL_TICKS = 300  # five simulated minutes
PRINT_EVERY_S = 1.0


class StalledRunError(RuntimeError):
    """No robot moved for the whole stall limit."""


class Board:
    """What each zone has done so far, in plain buffers that processes can share."""

    def __init__(self, ticks: int, moved: MutableSequence[int], done: MutableSequence[int]) -> None:
        self.ticks = ticks
        self.moved = moved  # one byte per (zone, tick)
        self.done = done  # ticks completed per zone

    @classmethod
    def local(cls, ticks: int, zones: int) -> "Board":
        """A board for a single process."""
        return cls(ticks, bytearray(ticks * zones), [0] * zones)

    def report(self, zone: int, tick: int, moved: bool) -> None:
        """Record one finished tick of one zone."""
        self.moved[zone * self.ticks + tick] = moved
        self.done[zone] = tick + 1


class Watch:
    """Reads a board, prints progress and raises when the fleet stands still."""

    def __init__(self, board: Board, stall_limit: int | None, out: TextIO | None) -> None:
        self._board = board
        self._stall_limit = stall_limit
        self._out = out
        self._moved = np.frombuffer(board.moved, np.uint8).reshape(len(board.done), board.ticks)
        self._checked = 0
        self._still = 0
        self._started = time.monotonic()
        self._printed = self._started

    def poll(self, final: bool = False) -> None:
        """Check every tick that all zones have finished since the last call."""
        reached = min(self._board.done)
        self._check_stall(reached)
        now = time.monotonic()
        if self._out is not None and (final or now - self._printed >= PRINT_EVERY_S):
            self._printed = now
            self._print(reached, now - self._started, "\n" if final else "")

    def _check_stall(self, reached: int) -> None:
        if self._stall_limit is None:
            return
        any_moved = self._moved[:, self._checked : reached].any(axis=0)
        for tick, moved in enumerate(any_moved.tolist(), start=self._checked):
            self._still = 0 if moved else self._still + 1
            if self._still >= self._stall_limit:
                raise StalledRunError(
                    f"no robot moved from t={tick - self._still + 1}s to t={tick}s"
                )
        self._checked = reached

    def _print(self, reached: int, real_s: float, end: str) -> None:
        left = "?" if not reached else f"{real_s * (self._board.ticks - reached) / reached:.0f} s"
        print(
            f"\rsimulated {_clock(reached)} of {_clock(self._board.ticks)} | "
            f"real {real_s:.0f} s | about {left} left   ",
            end=end,
            file=self._out,
            flush=True,
        )


def _clock(seconds: int) -> str:
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
