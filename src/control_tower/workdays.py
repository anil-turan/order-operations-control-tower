"""Working-day helpers (Monday to Friday, no bank holidays)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _day(ts) -> np.datetime64:
    return np.datetime64(pd.Timestamp(ts).date(), "D")


def add_workdays(ts, n: int) -> pd.Timestamp:
    """Move ``n`` working days from ``ts``. A weekend start rolls forward to Monday first."""
    return pd.Timestamp(np.busday_offset(_day(ts), int(n), roll="forward"))


def workdays_between(start, end) -> int:
    """Working days in [start, end)."""
    return int(np.busday_count(_day(start), _day(end)))


def week_start(ts) -> pd.Timestamp:
    """Monday of the week that contains ``ts``."""
    ts = pd.Timestamp(ts).normalize()
    return ts - pd.Timedelta(days=ts.weekday())


def workdays_left_in_week(ts) -> int:
    """Working days after ``ts`` up to and including Friday of the same week."""
    friday = week_start(ts) + pd.Timedelta(days=4)
    ts = pd.Timestamp(ts).normalize()
    if ts >= friday:
        return 0
    return workdays_between(ts + pd.Timedelta(days=1), friday + pd.Timedelta(days=1))
