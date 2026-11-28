"""Seal on the one-shot holdout (2026-05-11 .. 2026-11-09).

Any code path that reads holdout labels must call `check()` first. It raises
`HoldoutSealed` unless the caller is inside `unseal(...)`, which only the final
pre-registered test (`acc_run.py final_ev`, non-dry) and the post-holdout refit
stages (after `holdout_done.json` exists) may open.

    with holdout_guard.unseal("final_ev h=5"):
        ho = holdout_rows(df)
"""

from __future__ import annotations

import contextlib
import threading

import pandas as pd

HOLD_START = pd.Timestamp("2026-05-11")
HOLD_END = pd.Timestamp("2026-11-09")

_state = threading.local()


class HoldoutSealed(RuntimeError):
    pass


def is_open() -> bool:
    return bool(getattr(_state, "reason", None))


@contextlib.contextmanager
def unseal(reason: str):
    """Open the seal for the duration of the block. reason is printed for the log."""
    if not reason:
        raise ValueError("unseal needs a reason")
    prev = getattr(_state, "reason", None)
    _state.reason = reason
    print(f"[holdout_guard] seal opened: {reason}", flush=True)
    try:
        yield
    finally:
        _state.reason = prev


def check(what: str = "holdout labels") -> None:
    if not is_open():
        raise HoldoutSealed(f"refusing to read {what}: the holdout {HOLD_START.date()}..{HOLD_END.date()} is sealed. "
                            "Only the pre-registered final test (acc_run.py final_ev) may open it.")


def overlaps(dates) -> bool:
    d = pd.to_datetime(pd.Series(dates))
    return bool(((d >= HOLD_START) & (d <= HOLD_END)).any())


def assert_outside(dates, what: str = "rows") -> None:
    """Raise if any label date falls inside the holdout window (unless unsealed)."""
    if overlaps(dates):
        check(what)
