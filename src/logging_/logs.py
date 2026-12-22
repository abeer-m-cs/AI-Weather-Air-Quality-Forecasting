"""In-memory log buffer flushed to the Feature Store at the end of each run.

Buffering keeps Hopsworks inserts to one per table per run instead of one per log line.
Tables: agent_call_log, failure_log, drift_log, agent_decisions (all in the Feature Store).
"""
from __future__ import annotations

import uuid
from collections import defaultdict

import pandas as pd

from src.utils import utcnow

_ID_COL = {"agent_call_log": "call_id", "failure_log": "failure_id",
           "drift_log": "drift_id", "agent_decisions": "decision_id"}
_BUFFER: dict[str, list[dict]] = defaultdict(list)


def new_id() -> str:
    return uuid.uuid4().hex


def log(table: str, **row) -> str:
    """Add a row to a log table. Returns the row id."""
    rid = row.pop(_ID_COL[table], None) or new_id()
    row = {_ID_COL[table]: rid, "ts": utcnow(), **row}
    _BUFFER[table].append(row)
    return rid


def log_failure(agent: str, error_type: str, message: str, call_id: str = "", fallback_used: str = "") -> str:
    return log("failure_log", agent=agent, error_type=error_type, error_message=str(message)[:2000],
               call_id=call_id, fallback_used=fallback_used)


def log_decision(run_id: str, agent: str, decision: str, detail: str = "") -> str:
    return log("agent_decisions", run_id=run_id, agent=agent, decision=decision, detail=str(detail)[:2000])


def pending(table: str) -> list[dict]:
    return list(_BUFFER[table])


def flush(store=None) -> dict[str, int]:
    """Write every buffered table to the store and clear the buffer."""
    from src.store import get_store

    store = store or get_store()
    counts = {}
    for table, rows in list(_BUFFER.items()):
        if not rows:
            continue
        store.write(table, pd.DataFrame(rows), wait=False)
        counts[table] = len(rows)
    _BUFFER.clear()
    return counts


def clear() -> None:
    _BUFFER.clear()
