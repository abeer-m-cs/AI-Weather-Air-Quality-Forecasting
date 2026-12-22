"""Forecast Ledger: every forecast ever issued, plus the agent state saved between runs."""
from __future__ import annotations

import json

import pandas as pd

from src.utils import utcnow

DEFAULT_STATE = {"run_count": 0, "last_run": None, "last_alert_signature": "", "last_alerts": [],
                 "last_report_at": None, "last_training_trigger": None, "last_model_versions": {}}


def load_state(store) -> dict:
    df = store.read("agent_state")
    state = dict(DEFAULT_STATE)
    if not df.empty:
        latest = df.sort_values("saved_at").iloc[-1]
        state.update(json.loads(latest["state_json"]))
    return state


def save_state(store, state: dict) -> None:
    now = utcnow()
    state = {**state, "last_run": now.isoformat()}
    store.write("agent_state", pd.DataFrame([{
        "state_id": now.strftime("%Y%m%d%H%M%S%f"), "saved_at": now, "state_json": json.dumps(state, default=str)}]),
        wait=False)


def log_forecasts(store, fc: pd.DataFrame) -> None:
    led = fc.copy()
    led["forecast_id"] = (led["issued_at"].dt.strftime("%Y%m%d%H%M%S") + "_" +
                          led["target_time"].dt.strftime("%Y%m%d%H") + "_" + led["metric"])
    store.write("forecast_ledger", led, wait=False)
