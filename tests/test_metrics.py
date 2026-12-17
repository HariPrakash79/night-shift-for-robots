"""Minutes lost against hand-made telemetry."""

import pandas as pd

from simulator.metrics import minutes_lost, task_table


def _frame(rows: list[tuple[int, int, int, int | None, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["time", "x", "y", "task_id", "task_state"]).assign(
        robot_id=0
    )


def _task(wait: int) -> pd.DataFrame:
    """Pick at (3, 0) and drop at (5, 0), waiting ``wait`` extra ticks on the way."""
    states = [((1, 0), "to_pick")] * (1 + wait)
    states += [((2, 0), "to_pick"), ((3, 0), "to_pick")]
    states += [((3, 0), "picking")] * 8
    states += [((4, 0), "to_drop"), ((5, 0), "to_drop")]
    states += [((5, 0), "dropping")] * 4 + [((5, 0), "done")]
    return _frame([(t, x, y, 1, state) for t, ((x, y), state) in enumerate(states)])


def test_a_direct_task_loses_nothing_and_delay_counts() -> None:
    assert task_table(_task(0))["overrun"].tolist() == [0]
    assert task_table(_task(30))["overrun"].tolist() == [30]
    assert minutes_lost(_task(60))[0] == 1.0


def test_unfinished_tasks_count_the_time_beyond_the_distance_covered() -> None:
    stuck_before_pick = _task(0).iloc[:1]
    assert task_table(stuck_before_pick)["overrun"].tolist() == [0]
    locked_at_pick = _frame([(t, 3, 0, 1, "to_pick") for t in range(100)])
    assert task_table(locked_at_pick)["overrun"].tolist() == [99]
    after_pick = _task(0).iloc[:13]
    assert task_table(after_pick)["overrun"].tolist() == [0]


def test_only_the_extra_backing_out_ticks_count() -> None:
    rows = [(t, 2, 0, None, "backing_out") for t in range(61)]
    assert minutes_lost(_frame(rows))[0] == 1.0
