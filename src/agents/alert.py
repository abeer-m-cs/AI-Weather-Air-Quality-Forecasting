"""Alert Agent.

Hazard detection is 100% rule-based (ALERT_RULES in config.py, all six metrics). The LLM is only used to
phrase the message for three audiences; if it fails, validated templates are used instead.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config
from src.agents.llm import call_llm
from src.logging_.logs import log_decision
from src.store import get_store
from src.utils import local_str, utcnow

ALL_AUD = ("general", "sensitive", "workers")
UNITS = {"aqi": "", "temp_c": "°C", "precip_mm": " mm/h", "rain_prob": "%", "humidity": "%", "uv_index": "",
         "wind_speed": " m/s", "heat_index": "°C"}
ADVICE = {
    "aqi": {"general": "Limit long outdoor exertion and keep windows closed.",
            "sensitive": "Stay indoors where possible, keep medication at hand and consider a mask outdoors.",
            "workers": "Reduce heavy outdoor work, take breaks indoors and wear an N95/FFP2 mask."},
    "temp_c": {"general": "Dress for the temperature and check on neighbours.",
               "sensitive": "Avoid prolonged exposure; the elderly, infants and chronically ill are most at risk.",
               "workers": "Schedule demanding tasks for cooler hours and take regular breaks with water or warmth."},
    "heat_index": {"general": "Drink water often and avoid the midday sun.",
                   "sensitive": "Stay in cool, ventilated spaces; seek help for dizziness or confusion.",
                   "workers": "Use shade and rest breaks, hydrate every 20 minutes and watch colleagues for heat stress."},
    "precip_mm": {"general": "Carry rain gear and allow extra travel time.",
                  "sensitive": "Take care on wet surfaces.",
                  "workers": "Secure equipment and avoid exposed or low-lying work areas."},
    "rain_prob": {"general": "Rain is likely; carry an umbrella.", "sensitive": "", "workers": "Plan outdoor tasks around showers."},
    "humidity": {"general": "", "sensitive": "Very dry or very humid air can aggravate breathing problems; keep fluids up.", "workers": ""},
    "uv_index": {"general": "Use SPF 30+, a hat and sunglasses; seek shade at midday.",
                 "sensitive": "Keep children and fair-skinned people out of direct midday sun.",
                 "workers": "Cover up, reapply sunscreen every 2 hours and shade work areas."},
    "wind_speed": {"general": "Secure loose objects and take care when driving.",
                   "sensitive": "Stay indoors during the strongest gusts.",
                   "workers": "Avoid working at height or with cranes and scaffolding; secure loose materials."},
}


def heat_index_c(t_c: pd.Series, rh: pd.Series) -> pd.Series:
    """Rothfusz regression (NWS) for T >= 27 C, otherwise the air temperature."""
    t = t_c * 9 / 5 + 32
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh - 6.83783e-3 * t ** 2
          - 5.481717e-2 * rh ** 2 + 1.22874e-3 * t ** 2 * rh + 8.5282e-4 * t * rh ** 2 - 1.99e-6 * t ** 2 * rh ** 2)
    return pd.Series(np.where(t_c >= 27, (hi - 32) * 5 / 9, t_c), index=t_c.index)


def wide(forecasts: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(forecasts)
    df["target_time"] = pd.to_datetime(df["target_time"])
    return df.pivot(index="target_time", columns="metric", values="forecast").sort_index()


def evaluate_rules(forecasts: list[dict], issued_at: str) -> list[dict]:
    w = wide(forecasts)
    series = {m: w[m] for m in config.ALERT_RULES if m in w}
    if {"temp_c", "humidity"} <= set(w.columns):
        series["heat_index"] = heat_index_c(w["temp_c"], w["humidity"])
    rules = {**config.ALERT_RULES, "heat_index": [("ge", t, l, lab, a) for t, l, lab, a in config.HEAT_INDEX_RULES]}
    alerts = []
    for metric, s in series.items():
        best = None
        for op, thr, level, label, aud in rules[metric]:
            mask = (s >= thr) if op == "ge" else (s <= thr)
            if mask.any():
                rank = (level, thr if op == "ge" else -thr)
                if best is None or rank > best[0]:
                    best = (rank, op, thr, level, label, aud, mask)
        if best is None:
            continue
        _, op, thr, level, label, aud, mask = best
        peak_time = s[mask].idxmax() if op == "ge" else s[mask].idxmin()
        peak = float(s[peak_time]) * (100 if metric == "rain_prob" else 1)
        alerts.append({
            "alert_id": f"{pd.Timestamp(issued_at):%Y%m%d%H%M%S}_{metric}", "issued_at": str(issued_at),
            "metric": metric, "label": label, "level": level, "level_name": config.LEVEL_NAMES[level],
            "threshold": float(thr), "op": op, "peak_value": round(peak, 2), "peak_time": str(peak_time),
            "start_time": str(s[mask].index.min()), "end_time": str(s[mask].index.max()), "audiences": ",".join(aud)})
    return sorted(alerts, key=lambda a: -a["level"])


def _fact(a: dict) -> str:
    u = UNITS.get(a["metric"], "")
    return (f"{a['label']} ({a['level_name']}): {a['metric']} peaks at {a['peak_value']}{u} around "
            f"{local_str(a['peak_time'])}; affected window {local_str(a['start_time'])} to {local_str(a['end_time'])}")


def template_text(a: dict, audience: str) -> str:
    if audience not in a["audiences"].split(","):
        return ""
    advice = ADVICE.get(a["metric"], {}).get(audience, "")
    return f"{_fact(a)}. {advice}".strip()


ALERT_REISSUE_H = 12


def _validate(data) -> bool:
    return (isinstance(data, dict) and isinstance(data.get("alerts"), list) and
            all(isinstance(x, dict) and isinstance(x.get("metric"), str) for x in data["alerts"]))


def write_texts(alerts: list[dict]) -> None:
    """Fill text_general / text_sensitive / text_workers (LLM first, template fallback)."""
    llm = {}
    sys_p = ("You write short public-safety weather and air-quality alerts. Use plain language, no jargon, no "
             "emojis, and never invent numbers. Reply with JSON only.")
    prompt = (f"City: {config.CITY}\nFacts (use only these):\n" + "\n".join(f"- [{a['metric']}] {_fact(a)}. "
              f"Audiences: {a['audiences']}" for a in alerts) +
              '\n\nReturn {"alerts":[{"metric":"<metric key>","general":"...","sensitive":"...","workers":"..."}]}. '
              "Each text is at most 35 words and gives one concrete action for that audience (general public, "
              "sensitive groups such as children, elderly and people with heart or lung conditions, outdoor "
              'workers). Use "" for an audience not listed for that alert.')
    res = call_llm("alert_agent", sys_p, prompt, expect_json=True, validator=_validate,
                   fallback_name="template_alert_text", max_tokens=900)
    if res.ok:
        llm = {x["metric"]: x for x in res.data["alerts"]}
    for a in alerts:
        used_llm, used_tpl = False, False
        for aud in ALL_AUD:
            text = ""
            if aud in a["audiences"].split(","):
                cand = llm.get(a["metric"], {}).get(aud)
                if isinstance(cand, str) and cand.strip():
                    text, used_llm = cand.strip(), True
                else:
                    text, used_tpl = template_text(a, aud), True
            a[f"text_{aud}"] = text
        a["text_source"] = "llm+template" if used_llm and used_tpl else "llm" if used_llm else "template"


def alert_node(state: dict) -> dict:
    store, run_id, led = get_store(), state["run_id"], dict(state["ledger"])
    alerts = evaluate_rules(state["forecasts"], state["issued_at"])
    signature = "|".join(sorted(f"{a['metric']}:{a['level']}:{a['label']}" for a in alerts))
    # the same hazard (e.g. High UV) is not announced again for ALERT_REISSUE_H hours, even if it drops out of the
    # 24 h window and comes back: this stops a hazard hovering around a threshold from flooding the alert history
    now = utcnow()
    times = {k: v for k, v in led.get("alert_times", {}).items()
             if (now - pd.Timestamp(v).to_pydatetime().replace(tzinfo=None)).total_seconds() < 48 * 3600}
    fresh = [a for a in alerts if f"{a['metric']}:{a['label']}" not in times or
             (now - pd.Timestamp(times[f"{a['metric']}:{a['label']}"]).to_pydatetime().replace(tzinfo=None))
             .total_seconds() >= ALERT_REISSUE_H * 3600]
    new_alert = bool(fresh) and signature != led.get("last_alert_signature", "")
    if new_alert:
        write_texts(alerts)
        store.write("alerts", pd.DataFrame([a for a in alerts if a in fresh]), wait=False)
        times.update({f"{a['metric']}:{a['label']}": now.isoformat() for a in fresh})
    elif alerts:  # same hazards as the previous run: reuse their wording, no new LLM call
        old = {(x["metric"], x["label"]): x for x in led.get("last_alerts", [])}
        for a in alerts:
            prev = old.get((a["metric"], a["label"]), {})
            for aud in ALL_AUD:
                a[f"text_{aud}"] = prev.get(f"text_{aud}") or template_text(a, aud)
            a["text_source"] = "reused"
    log_decision(run_id, "alert", "new_alert" if new_alert else ("unchanged" if alerts else "no_hazard"),
                 f"{len(alerts)} hazard(s): {signature or 'none'}")
    led.update({"last_alert_signature": signature, "last_alerts": alerts, "alert_times": times})
    return {"alerts": alerts, "new_alert": new_alert, "ledger": led}
