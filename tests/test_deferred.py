"""Batched (deferred) Feature Store writes: fewer Hopsworks jobs per hourly run."""
import pandas as pd
import pytest

from src import config, deferred
from src.store import HopsworksStore


@pytest.fixture
def hs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DEFER_WRITES", True)
    monkeypatch.setattr(config, "DEFER_FLUSH_EVERY_H", 6)
    s = HopsworksStore.__new__(HopsworksStore)  # no Hopsworks login
    s.sent = []
    s._write_now = lambda name, df, wait=True: s.sent.append((name, len(df)))
    s._read_remote = lambda name: pd.DataFrame()
    return s


def _row(i=0):
    return pd.DataFrame([{"drift_id": f"d{i}", "ts": pd.Timestamp("2026-12-28 10:00")}])


def test_log_tables_wait_and_other_tables_go_straight_through(hs):
    hs.write("drift_log", _row())
    hs.write("features", pd.DataFrame({"ts": [pd.Timestamp("2026-12-28")], "x": [1.0]}))
    assert hs.sent == [("features", 1)]                       # drift_log was kept back
    assert not hs.read("drift_log").empty                      # but is still visible to readers
    assert hs.flush_deferred() == {}                           # not due yet (just started)


def test_flush_when_due_or_forced_writes_everything_once(hs):
    hs.write("drift_log", _row(1))
    hs.write("drift_log", _row(2))
    hs.write("failure_log", pd.DataFrame([{"failure_id": "f", "ts": pd.Timestamp("2026-12-28")}]))
    assert hs.flush_deferred(force=True) == {"drift_log": 2, "failure_log": 1}
    assert ("drift_log", 2) in hs.sent
    assert hs.flush_deferred(force=True) == {}                 # nothing left, no duplicate writes
    assert hs.read("drift_log").empty


def test_flush_after_interval(hs, monkeypatch):
    hs.write("drift_log", _row())
    meta = deferred._read_meta()
    meta["first_deferred_at"] = (pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(hours=7)).isoformat()
    deferred._meta_path().write_text(__import__("json").dumps(meta))
    assert hs.flush_deferred() == {"drift_log": 1}


def test_failed_write_is_kept_for_next_run(hs):
    hs.write("drift_log", _row())

    def boom(name, df, wait=True):
        raise RuntimeError("frozen")
    hs._write_now = boom
    assert hs.flush_deferred(force=True) == {}
    assert not deferred.read_pending("drift_log").empty        # still there, retried next time


def test_disabled_by_default(hs, monkeypatch):
    monkeypatch.setattr(config, "DEFER_WRITES", False)
    hs.write("drift_log", _row())
    assert hs.sent == [("drift_log", 1)]
