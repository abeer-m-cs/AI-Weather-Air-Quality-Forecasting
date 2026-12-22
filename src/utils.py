"""Small time helpers. All timestamps in this project are naive UTC."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def floor_hour(ts) -> pd.Timestamp:
    return pd.Timestamp(ts).floor("h")


def from_unix(sec: int | float) -> pd.Timestamp:
    return pd.Timestamp(datetime.fromtimestamp(sec, tz=timezone.utc).replace(tzinfo=None))


def to_unix(ts) -> int:
    return int(pd.Timestamp(ts).tz_localize("UTC").timestamp())


def local_str(ts, fmt: str = "%a %H:%M") -> str:
    """Format a naive-UTC timestamp in the configured display timezone."""
    from zoneinfo import ZoneInfo

    from src import config

    t = pd.Timestamp(ts)
    try:
        return t.tz_localize("UTC").tz_convert(ZoneInfo(config.TIMEZONE)).strftime(fmt)
    except Exception:  # noqa: BLE001  (unknown timezone name)
        return t.strftime(fmt) + " UTC"
