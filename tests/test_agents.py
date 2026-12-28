import json

import numpy as np
import pandas as pd

from src import config
from src.agents import alert, llm, report
from src.agents.drift import _is_drift, data_drift, model_drift
from src.drift_utils import build_reference
from src.logging_ import logs


def _fc(**over):
    t0 = pd.Timestamp("2025-06-01 01:00")
    rows = []
    base = {"aqi": 60, "temp_c": 25, "precip_mm": 0, "rain_prob": 0.1, "humidity": 50, "uv_index": 2,
            "wind_speed": 3, "wind_dir": 90}
    base.update(over)
    for h in range(24):
        for m, v in base.items():
            rows.append({"target_time": str(t0 + pd.Timedelta(hours=h)), "metric": m, "forecast": v})
    return rows


def test_alert_rules_cover_all_metrics():
    fc = _fc(aqi=180, temp_c=41, precip_mm=9, rain_prob=0.9, humidity=95, uv_index=12, wind_speed=18)
    metrics = {a["metric"] for a in alert.evaluate_rules(fc, "2025-06-01T00:00:00")}
    assert {"aqi", "temp_c", "precip_mm", "rain_prob", "humidity", "uv_index", "wind_speed"} <= metrics
    assert alert.evaluate_rules(_fc(), "2025-06-01T00:00:00") == []


def test_alert_picks_highest_level_and_audiences():
    a = alert.evaluate_rules(_fc(aqi=160), "2025-06-01T00:00:00")[0]
    assert a["level"] == 2 and "general" in a["audiences"]
    b = alert.evaluate_rules(_fc(aqi=120), "2025-06-01T00:00:00")[0]
    assert b["audiences"] == "sensitive"


def test_llm_no_key_logs_and_falls_back(store):
    alerts = alert.evaluate_rules(_fc(aqi=160, uv_index=9), "2025-06-01T00:00:00")
    alert.write_texts(alerts)
    assert all(a["text_source"] == "template" and a["text_general"] for a in alerts)
    assert logs.pending("agent_call_log")[0]["status"] == "skipped_no_api_key"
    assert logs.pending("failure_log")[0]["fallback_used"] == "template_alert_text"


def test_llm_success_retry_and_fallback(store, monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    alerts = alert.evaluate_rules(_fc(aqi=160), "2025-06-01T00:00:00")
    good = json.dumps({"alerts": [{"metric": "aqi", "general": "G text", "sensitive": "S text", "workers": "W text"}]})
    monkeypatch.setattr(llm, "_complete", lambda *a, **k: good)
    alert.write_texts(alerts)
    assert alerts[0]["text_source"] == "llm" and alerts[0]["text_general"] == "G text"
    assert logs.pending("agent_call_log")[-1]["status"] == "ok"

    # first model fails, second succeeds -> still LLM output, one failure logged
    logs.clear()
    calls = {"n": 0}

    def flaky(model, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("boom")
        return good
    monkeypatch.setattr(llm, "_complete", flaky)
    res = llm.call_llm("alert_agent", "s", "p")
    assert res.ok and [r["status"] for r in logs.pending("agent_call_log")] == ["error", "ok"]
    assert len(logs.pending("failure_log")) == 1

    # both models return garbage -> template fallback and 2 failures logged
    logs.clear()
    monkeypatch.setattr(llm, "_complete", lambda *a, **k: "not json at all")
    alert.write_texts(alerts)
    assert alerts[0]["text_source"] == "template"
    fails = logs.pending("failure_log")
    assert [f["error_type"] for f in fails] == ["invalid_json", "invalid_json"]
    assert fails[-1]["fallback_used"] == "template_alert_text"


def test_report_template_always_works():
    facts = report.summarise(_fc(temp_c=30))
    out = report.template_report(facts, alert.evaluate_rules(_fc(uv_index=9), "2025-06-01T00:00:00"))
    assert out["headline"] and "UV" in out["body"]


def test_data_drift_needs_psi_and_ks():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({c: rng.normal(20, 3, 2000) for c in ["aqi", "temp_c", "humidity", "uv_index",
                          "wind_speed", "precip_mm", "is_rain", "wind_dir_sin", "wind_dir_cos"]})
    ref = build_reference(train)
    now = pd.Timestamp("2025-06-10")
    ts = pd.date_range(now - pd.Timedelta(days=7), now, freq="h")
    same = pd.DataFrame({c: rng.normal(20, 3, len(ts)) for c in train.columns}).assign(ts=ts)
    assert not any(_is_drift(c) for c in data_drift(same, ref, now))
    shifted = same.assign(temp_c=same.temp_c + 10)
    drifted = [c["metric"] for c in data_drift(shifted, ref, now) if _is_drift(c)]
    assert drifted == ["temp_c"]


def test_model_drift_ratio(store):
    now = pd.Timestamp("2025-06-10 12:00")
    ts = pd.date_range(now - pd.Timedelta(hours=30), now, freq="h")
    feats = pd.DataFrame({"ts": ts, "aqi": 100.0, "temp_c": 20.0, "precip_mm": 0.0, "is_rain": 0, "humidity": 50.0,
                          "uv_index": 1.0, "wind_speed": 3.0, "wind_dir_sin": 0.0, "wind_dir_cos": 1.0})
    ledger = pd.DataFrame({"metric": "aqi", "target_time": ts, "issued_at": ts - pd.Timedelta(hours=24),
                           "forecast": 160.0})  # error 60 vs validation MAE 10 -> ratio 6
    class S:  # minimal store stub
        def model_metrics(self, t):
            return {"rmse": 12.0, "mae": 10.0}
    out = model_drift(feats, ledger, S(), now)
    assert out and out[0]["metric"] == "aqi" and abs(out[0]["score"] - 6.0) < 1e-6 and _is_drift(out[0])


def test_seasonal_reference_ignores_normal_seasonal_change():
    import numpy as np, pandas as pd
    from src.agents.drift import seasonal_reference, data_drift
    ts = pd.date_range("2023-01-01", "2026-12-18", freq="h")
    temp = 26 + 8 * np.sin(2 * np.pi * (ts.dayofyear - 110) / 365) + np.random.default_rng(1).normal(0, 1, len(ts))
    feats = pd.DataFrame({"ts": ts, "temp_c": temp, "was_imputed": False})
    now = ts[-1]
    from src.drift_utils import build_reference
    whole = build_reference(feats, ["temp_c"])
    live_whole = data_drift(feats, whole, now)[0]["score"]
    ref, note = seasonal_reference(feats, now, whole)
    live_seasonal = data_drift(feats, ref, now)[0]["score"]
    assert "same-season" in note
    assert live_whole > 0.25 > live_seasonal


def test_llm_discovers_models_when_configured_names_are_retired(monkeypatch):
    from src import config
    from src.agents import llm
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    monkeypatch.setattr(llm, "_list_models", lambda: ["whisper-large-v3", "llama-3.1-8b-instant-new", "llama-3.3-70b-v9"])
    seen = []

    def fake(model, system, prompt, max_tokens, temperature):
        seen.append(model)
        if model in (config.GROQ_MODEL, config.GROQ_FALLBACK_MODEL):
            raise RuntimeError("Error code: 404 - model_not_found")
        return "hello"
    monkeypatch.setattr(llm, "_complete", fake)
    r = llm.call_llm("report_agent", "s", "p")
    assert r.ok and r.model == "llama-3.3-70b-v9" and "whisper-large-v3" not in seen


def test_same_alert_is_not_reissued_within_12h(monkeypatch):
    from src.store import LocalStore, reset_store
    import tempfile
    from pathlib import Path
    store = LocalStore(Path(tempfile.mkdtemp()))
    reset_store(store)
    monkeypatch.setattr(alert, "write_texts", lambda al: [a.update(text_general="t", text_source="template") for a in al])
    fc = _fc(uv_index=9)
    st = {"run_id": "r1", "issued_at": "2025-06-01T00:00:00", "forecasts": fc, "ledger": {}}
    out = alert.alert_node(st)
    assert out["new_alert"] and len(store.read("alerts")) >= 1
    n = len(store.read("alerts"))
    gone = alert.alert_node({**st, "run_id": "r2", "forecasts": _fc(), "ledger": out["ledger"]})   # hazard disappears
    back = alert.alert_node({**st, "run_id": "r3", "ledger": gone["ledger"]})                       # and comes back
    assert not back["new_alert"] and len(store.read("alerts")) == n
