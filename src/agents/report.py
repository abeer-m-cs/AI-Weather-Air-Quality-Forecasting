"""Weather Report Agent: one news-style report from the forecasts and alerts.

Runs daily and whenever a new alert appears. LLM first (Groq, then the smaller fallback model), then a
deterministic template, so a report is always produced.
"""
from __future__ import annotations

import json

import pandas as pd

from src import config
from src.agents.alert import UNITS, wide
from src.agents.llm import call_llm
from src.logging_.logs import log_decision
from src.store import get_store
from src.utils import local_str, utcnow

COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def compass(deg: float) -> str:
    return COMPASS[int((deg % 360) / 22.5 + 0.5) % 16]


def summarise(forecasts: list[dict]) -> dict:
    w = wide(forecasts)
    out = {}
    for m in w.columns:
        if m == "wind_dir":
            continue
        s = w[m]
        out[m] = {"min": round(float(s.min()), 1), "max": round(float(s.max()), 1), "mean": round(float(s.mean()), 1),
                  "peak_time": local_str(s.idxmax())}
    out["rain_prob"] = {k: (round(v * 100) if isinstance(v, float) else v) for k, v in out.get("rain_prob", {}).items()}
    if "wind_dir" in w:
        out["wind_dir"] = {"typical": compass(float(w["wind_dir"].median()))}
    return out


def template_report(facts: dict, alerts: list[dict]) -> dict:
    t, a, r, u, wd = (facts.get(k, {}) for k in ("temp_c", "aqi", "rain_prob", "uv_index", "wind_speed"))
    p = facts.get("precip_mm", {})
    if alerts:
        top = alerts[0]
        headline = f"{top['level_name']}: {top['label']} expected in {config.CITY}"
    else:
        headline = f"{config.CITY}: no weather or air-quality hazards expected in the next 24 hours"
    parts = [f"Over the next 24 hours temperatures in {config.CITY} will range from {t.get('min')} to {t.get('max')}°C, "
             f"with humidity averaging {facts.get('humidity', {}).get('mean')}%."]
    parts.append(f"The chance of rain peaks at {r.get('max')}% around {r.get('peak_time')}, with up to "
                 f"{p.get('max')} mm/h of precipitation." if r.get("max", 0) >= 30 else
                 "Rain is unlikely for most of the period.")
    parts.append(f"Air quality is forecast between AQI {a.get('min')} and {a.get('max')}, and the UV index reaches "
                 f"{u.get('max')} around {u.get('peak_time')}.")
    parts.append(f"Winds will be mostly from the {facts.get('wind_dir', {}).get('typical', 'variable')} at up to "
                 f"{wd.get('max')} m/s.")
    for al in alerts:
        parts.append(f"{al['level_name']}: {al['label']} ({al['metric'].replace('_', ' ')}), peaking at "
                     f"{al['peak_value']}{UNITS.get(al['metric'], '')} around {local_str(al['peak_time'])}.")
    return {"headline": headline, "body": " ".join(parts)}


def _validate(d) -> bool:
    return isinstance(d, dict) and all(isinstance(d.get(k), str) and d[k].strip() for k in ("headline", "body"))


def report_due(state: dict) -> tuple[bool, str]:
    if state.get("new_alert"):
        return True, "new_alert"
    last = state["ledger"].get("last_report_at")
    if state.get("trigger") in ("daily", "manual"):
        return True, state["trigger"]
    if not last:
        return True, "first_report"
    if (utcnow() - pd.Timestamp(last).to_pydatetime()).total_seconds() >= 24 * 3600:
        return True, "daily_due"
    return False, "not_due"


def report_node(state: dict) -> dict:
    store, run_id, led = get_store(), state["run_id"], dict(state["ledger"])
    facts, alerts = summarise(state["forecasts"]), state.get("alerts", [])
    sys_p = ("You are a news weather presenter. Write factual, calm, readable copy for the general public. "
             "Use only the numbers given; never invent figures. Reply with JSON only.")
    prompt = (f"City: {config.CITY}. Time zone: {config.TIMEZONE}.\nForecast summary for the next 24 hours (JSON):\n"
              f"{json.dumps(facts)}\nActive alerts:\n"
              + ("\n".join(f"- {a['level_name']}: {a['label']} ({a['metric']}), peak {a['peak_value']}"
                           f"{UNITS.get(a['metric'], '')} at {local_str(a['peak_time'])}" for a in alerts) or "none")
              + '\n\nReturn {"headline": "<max 14 words>", "body": "<news-style report, 90-150 words, '
                'mention temperature, rain, air quality, UV, wind and every alert>"}')
    res = call_llm("report_agent", sys_p, prompt, expect_json=True, validator=_validate,
                   fallback_name="template_report", max_tokens=700, temperature=0.5)
    if res.ok:
        report, source = {"headline": res.data["headline"].strip(), "body": res.data["body"].strip()}, "llm"
    else:
        report, source = template_report(facts, alerts), "template"
    now = utcnow()
    row = {"report_id": now.strftime("%Y%m%d%H%M%S"), "issued_at": now, **report, "source": source,
           "n_alerts": len(alerts), "model": res.model if res.ok else "template"}
    store.write("reports", pd.DataFrame([row]), wait=False)
    log_decision(run_id, "report", f"report_{source}", f"trigger={report_due(state)[1]} headline={report['headline'][:120]}")
    led["last_report_at"] = now.isoformat()
    return {"report": {**report, "source": source}, "ledger": led}
