"""Drive command settings."""

from simulator.interface import HEADINGS, Move

COMMAND_TIMEOUT_S = 10


def quarter_turns(move: Move, heading: int) -> int | None:
    """Turns needed from ``heading`` to drive in direction ``move``; None to stay."""
    if move is Move.WAIT:
        return None
    return (HEADINGS.index(move) - heading) % len(HEADINGS)
