"""Batch rarely-needed Feature Store writes so Hopsworks runs far fewer jobs.

Every insert into a Hopsworks stream feature group starts a Spark 'materialization' job, and the free plan only
has a small monthly compute budget. The hourly run used to start about 11 of them. Log-like tables (agent call
log, failure log, drift log, agent decisions, forecast ledger, agent state) are kept in small local files and
written to Hopsworks together every DEFER_FLUSH_EVERY_H hours. The hourly GitHub workflow keeps the files between
runs with actions/cache. Only used when DEFER_WRITES=1 (the hourly workflow); training/backfill write immediately.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import config
from src.utils import utcnow

DEFER_TABLES = ("agent_call_log", "failure_log", "drift_log", "agent_decisions", "forecast_ledger", "agent_state")


def pending_dir() -> Path:
    d = Path(config.DATA_DIR) / "pending"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _meta_path() -> Path:
    return pending_dir() / "_meta.json"


def _read_meta() -> dict:
    try:
        return json.loads(_meta_path().read_text())
    except Exception:  # noqa: BLE001
        return {}


def enabled() -> bool:
    return config.DEFER_WRITES and config.DEFER_FLUSH_EVERY_H > 0


def should_defer(table: str) -> bool:
    return enabled() and table in DEFER_TABLES


def add(table: str, df: pd.DataFrame) -> None:
    p = pending_dir() / f"{table}.parquet"
    if p.exists():
        df = pd.concat([pd.read_parquet(p), df], ignore_index=True)
    df.to_parquet(p, index=False)
    meta = _read_meta()
    if not meta.get("first_deferred_at"):
        meta["first_deferred_at"] = utcnow().isoformat()
        _meta_path().write_text(json.dumps(meta))


def read_pending(table: str) -> pd.DataFrame:
    p = pending_dir() / f"{table}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def due(force: bool = False) -> bool:
    first = _read_meta().get("first_deferred_at")
    if not first:
        return False
    if force:
        return True
    age_h = (utcnow() - pd.Timestamp(first).to_pydatetime().replace(tzinfo=None)).total_seconds() / 3600
    return age_h >= config.DEFER_FLUSH_EVERY_H - 0.25  # a little slack: cron runs drift by minutes


def flush(write_fn, force: bool = False) -> dict[str, int]:
    """Write every pending table with write_fn(table, df) when due; keeps the files of tables that fail."""
    if not due(force):
        return {}
    counts = {}
    for table in DEFER_TABLES:
        p = pending_dir() / f"{table}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        try:
            write_fn(table, df)
        except Exception as e:  # noqa: BLE001
            print(f"[deferred] writing '{table}' failed ({type(e).__name__}); will retry next run")
            continue
        p.unlink()
        counts[table] = len(df)
    # always leave a meta file, so the cache saved after this run never holds rows that were already written
    left = any((pending_dir() / f"{t}.parquet").exists() for t in DEFER_TABLES)
    _meta_path().write_text(json.dumps({"first_deferred_at": _read_meta().get("first_deferred_at") if left else None}))
    return counts
