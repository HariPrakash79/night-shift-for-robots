"""CLI: learn what is normal from healthy shifts.

    python -m crew.profile data/baseline/ --out runs/watcher_profile.json

Every limit comes from healthy data alone: each healthy day is scored against the
other days, and the limit sits a fixed margin above the worst healthy score.
"""

import argparse
import json
import multiprocessing
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from crew.features import METRICS, WINDOW_S, features, load
from simulator.safepath import cli_path

PROFILE_PATH = Path("runs/watcher_profile.json")
MARGIN = 1.2
MIN_LIMIT = 4.0
# Smallest spread that matters, per metric, so near-constant numbers cannot explode.
FLOORS = np.array([1.0, 1.0, 1.0, 0.02, 0.5, 2.0, 0.02])
SIGNS = np.array(list(METRICS.values()), dtype=float)[:, None, None]
MAD_TO_STD = 1.4826


@dataclass(frozen=True)
class Profile:
    """Arrays are (metrics, robots, windows) for ``own`` and (metrics, windows) otherwise."""

    window_s: int
    own: np.ndarray
    own_scale: np.ndarray
    peer_scale: np.ndarray
    limit: np.ndarray
    fleet_limit: np.ndarray

    def save(self, path: Path) -> None:
        """Write as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            name: value.round(5).tolist() if isinstance(value, np.ndarray) else value
            for name, value in asdict(self).items()
        }
        path.write_text(json.dumps(data) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> "Profile":
        """Load a saved profile."""
        data = json.loads(path.read_text(encoding="utf-8"))
        window_s = data.pop("window_s")
        return cls(window_s, **{name: np.array(value) for name, value in data.items()})


def compare(values: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Change against each robot's own history, and the fleet's typical change."""
    delta = values - own
    return delta, np.nanmedian(delta, axis=1, keepdims=True)


def scores(
    delta: np.ndarray, fleet: np.ndarray, own_scale: np.ndarray, peer_scale: np.ndarray
) -> np.ndarray:
    """High only if a robot is worse than its own history AND than its peers."""
    against_own = SIGNS * delta / own_scale[:, None, :]
    against_peers = SIGNS * (delta - fleet) / peer_scale[:, None, :]
    return np.minimum(against_own, against_peers)


def _own_history(days: np.ndarray) -> np.ndarray:
    """Median over days; robots with no sample borrow the fleet's median."""
    own = np.nanmedian(days, axis=0)
    return np.where(np.isnan(own), np.nanmedian(own, axis=1, keepdims=True), own)


def _pooled(per_window: np.ndarray, how) -> np.ndarray:
    """Reduce (days, metrics, robots, windows): hourly windows together, shift apart."""
    hourly = how(per_window[..., :-1], (0, 2, 3))
    shift = how(per_window[..., -1:], (0, 2, 3))
    return np.column_stack([np.repeat(hourly[:, None], per_window.shape[3] - 1, 1), shift])


def _spread(residuals: np.ndarray) -> np.ndarray:
    median_abs = _pooled(np.abs(residuals), lambda a, axis: np.nanmedian(a, axis=axis))
    return np.fmax(MAD_TO_STD * median_abs, FLOORS[:, None])


def learn(days: np.ndarray, window_s: int = WINDOW_S) -> Profile:
    """``days`` is (days, metrics, robots, windows) of healthy features."""
    if len(days) < 3:
        raise ValueError("need at least 3 healthy days")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # windows with no docking visit
        changes = [
            compare(day, _own_history(np.delete(days, index, axis=0)))
            for index, day in enumerate(days)
        ]
        delta = np.stack([change for change, _ in changes])
        fleet = np.stack([typical for _, typical in changes])
        own_scale = _spread(delta)
        peer_scale = _spread(delta - fleet)
        healthy = np.stack([scores(d, f, own_scale, peer_scale) for d, f in changes])
        worst = _pooled(healthy, lambda a, axis: np.nanmax(a, axis=axis))
        worst_fleet = _pooled(SIGNS * fleet, lambda a, axis: np.nanmax(a, axis=axis))
        return Profile(
            window_s,
            _own_history(days),
            own_scale,
            peer_scale,
            np.fmax(MARGIN * worst, MIN_LIMIT),
            np.fmax(MARGIN * worst_fleet, FLOORS[:, None]),
        )


def _day_features(path: Path) -> np.ndarray:
    return features(load(path))


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Learn normal ranges from healthy shifts.")
    parser.add_argument("healthy", type=cli_path, help="folder of healthy Parquet files")
    parser.add_argument("--out", type=cli_path, default=PROFILE_PATH)
    parser.add_argument("--workers", type=int, default=3, help="each needs about 1 GB")
    args = parser.parse_args(argv)
    paths = sorted(args.healthy.glob("*.parquet"))
    if len(paths) < 3:
        parser.error("need at least 3 healthy Parquet files")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, context) as pool:
        days = []
        for path, day in zip(paths, pool.map(_day_features, paths), strict=True):
            days.append(day)
            print(f"read {path}", flush=True)
    learn(np.stack(days)).save(args.out)
    print(f"wrote {args.out} from {len(paths)} healthy shifts")


if __name__ == "__main__":
    main()
