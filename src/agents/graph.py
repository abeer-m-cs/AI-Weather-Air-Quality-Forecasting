"""LangGraph graph: four agents as nodes sharing one state that is persisted in the Forecast Ledger.

    START -> forecast -> alert -> (report if new alert / daily) -> drift -> (trigger_training) -> END
"""
from __future__ import annotations

import uuid
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents import ledger
from src.agents.alert import alert_node
from src.agents.drift import drift_node, trigger_training_node
from src.agents.forecast import forecast_node
from src.agents.report import report_due, report_node
from src.logging_ import logs
from src.logging_.logs import log_decision, log_failure
from src.store import get_store
from src.utils import utcnow


class AgentState(TypedDict, total=False):
    run_id: str
    issued_at: str
    trigger: str
    forecasts: list
    model_versions: dict
    alerts: list
    new_alert: bool
    report: dict
    drift_events: list
    need_training: bool
    ledger: dict
    errors: list


def _safe(name: str, fn):
    """A failing agent must not stop the graph: log it and carry on."""
    def wrapped(state: AgentState) -> dict:
        try:
            return fn(state)
        except Exception as e:  # noqa: BLE001
            log_failure(f"{name}_agent", type(e).__name__, str(e), fallback_used="node_skipped")
            log_decision(state["run_id"], name, "node_failed", f"{type(e).__name__}: {e}")
            return {"errors": state.get("errors", []) + [f"{name}: {e}"]}
    return wrapped


def _after_forecast(state: AgentState) -> str:
    return "alert" if state.get("forecasts") else "drift"


def _after_alert(state: AgentState) -> str:
    due, why = report_due(state)
    log_decision(state["run_id"], "report", "scheduled" if due else "skipped", why)
    return "report" if due else "drift"


def _after_drift(state: AgentState) -> str:
    return "trigger_training" if state.get("need_training") else END


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("forecast", _safe("forecast", forecast_node))
    g.add_node("alert", _safe("alert", alert_node))
    g.add_node("report", _safe("report", report_node))
    g.add_node("drift", _safe("drift", drift_node))
    g.add_node("trigger_training", _safe("trigger_training", trigger_training_node))
    g.add_edge(START, "forecast")
    g.add_conditional_edges("forecast", _after_forecast, {"alert": "alert", "drift": "drift"})
    g.add_conditional_edges("alert", _after_alert, {"report": "report", "drift": "drift"})
    g.add_edge("report", "drift")
    g.add_conditional_edges("drift", _after_drift, {"trigger_training": "trigger_training", END: END})
    g.add_edge("trigger_training", END)
    return g.compile()


def run_agents(trigger: str = "hourly", store=None) -> dict:
    """One full agent run. State is loaded from and saved to the Forecast Ledger; logs are flushed at the end."""
    store = store or get_store()
    state0: AgentState = {"run_id": uuid.uuid4().hex[:12], "issued_at": utcnow().replace(microsecond=0).isoformat(),
                          "trigger": trigger, "ledger": ledger.load_state(store), "errors": []}
    final = state0
    try:
        final = build_graph().invoke(state0)
    finally:
        led = dict(final.get("ledger") or state0["ledger"])
        led["run_count"] = int(led.get("run_count", 0)) + 1
        led["last_model_versions"] = final.get("model_versions", led.get("last_model_versions", {}))
        ledger.save_state(store, led)
        counts = logs.flush(store)
        counts.update({f"batched:{k}": v for k, v in store.flush_deferred().items()})
    return {"run_id": state0["run_id"], "n_forecasts": len(final.get("forecasts", [])),
            "alerts": [(a["metric"], a["label"]) for a in final.get("alerts", [])],
            "report": final.get("report", {}).get("source"), "need_training": final.get("need_training", False),
            "errors": final.get("errors", []), "logged": counts}
