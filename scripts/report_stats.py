"""Compute the numbers for the report from the logs.   python -m scripts.report_stats [--out stats.md]

Sections: data sources, LLM call performance, failures, alert quality (precision of issued alerts vs. what was observed),
drift events, realised forecast error, and model comparison.
"""
import argparse

import numpy as np
import pandas as pd

from scripts._common import logs  # noqa: F401  (path setup)
from src import config
from src.store import get_store


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False) if len(df) else "_no data yet_"


def llm_section(calls, fails):
    if calls.empty:
        return "_no LLM calls logged yet_"
    calls["ok"] = calls["status"].eq("ok")
    g = calls.groupby("agent").agg(calls=("ok", "size"), success_rate=("ok", "mean"),
                                   p50_ms=("latency_ms", "median"), p95_ms=("latency_ms", lambda s: s.quantile(0.95)))
    g["success_rate"] = (100 * g["success_rate"]).round(1)
    out = md(g.round(0).reset_index())
    if not fails.empty:
        out += "\n\nFailures by type:\n\n" + md(fails.groupby(["agent", "error_type"]).size().rename("count").reset_index())
        out += "\n\nFallbacks used:\n\n" + md(fails.groupby("fallback_used").size().rename("count").reset_index())
    return out


def alert_quality(alerts, feats):
    if alerts.empty:
        return "_no alerts yet_"
    obs_col = {"aqi": "aqi", "temp_c": "temp_c", "precip_mm": "precip_mm", "rain_prob": "is_rain",
               "humidity": "humidity", "uv_index": "uv_index", "wind_speed": "wind_speed"}
    feats = feats.set_index(pd.to_datetime(feats["ts"]))
    rows = []
    for _, a in alerts.iterrows():
        col = obs_col.get(a["metric"])
        end = pd.Timestamp(a["end_time"])
        if col is None or end > feats.index.max():
            continue  # heat index has no observation column; window not finished yet
        w = feats.loc[pd.Timestamp(a["start_time"]):end, col]
        thr = 0.5 if a["metric"] == "rain_prob" else a["threshold"]
        hit = bool((w >= thr).any() if a["op"] == "ge" else (w <= thr).any())
        rows.append({"metric": a["metric"], "level": a["level_name"], "hit": hit})
    if not rows:
        return "_alert windows have not elapsed yet_"
    df = pd.DataFrame(rows)
    g = df.groupby("metric").agg(alerts=("hit", "size"), confirmed=("hit", "sum"))
    g["precision_%"] = (100 * g["confirmed"] / g["alerts"]).round(1)
    total = f"\n\nOverall precision: {100 * df['hit'].mean():.1f}% of {len(df)} evaluated alerts " \
            "(an alert counts as confirmed if the threshold was actually crossed in its window)."
    return md(g.reset_index()) + total


def realised_error(ledger, feats):
    if ledger.empty:
        return "_no forecasts yet_"
    obs_col = {"aqi": "aqi", "temp_c": "temp_c", "precip_mm": "precip_mm", "rain_prob": "is_rain",
               "humidity": "humidity", "uv_index": "uv_index", "wind_speed": "wind_speed"}
    ledger["target_time"] = pd.to_datetime(ledger["target_time"])
    ledger["issued_at"] = pd.to_datetime(ledger["issued_at"])
    first = ledger.sort_values("issued_at").groupby(["metric", "target_time"], as_index=False).first()
    obs = feats.set_index(pd.to_datetime(feats["ts"]))
    rows = []
    for m, col in obs_col.items():
        s = first[first.metric == m].set_index("target_time")
        s = s[s.index.isin(obs.index)]
        if len(s):
            e = (s["forecast"] - obs.loc[s.index, col]).abs()
            rows.append({"metric": m, "n": len(s), "mae": round(e.mean(), 3)})
    return md(pd.DataFrame(rows))


def source_section(raw):
    if raw.empty:
        return "_no raw observations yet_"
    cols = ["source_weather", "source_uv_pp", "source_aqi"]
    share = pd.DataFrame({c: raw[c].value_counts(normalize=True).mul(100).round(1) for c in cols if c in raw}).fillna(0)
    out = "Share of hours (%) by source (`source_uv_pp` = UV index and precipitation probability):\n\n" + md(
        share.reset_index().rename(columns={"index": "source"}))
    rows = []
    for c in ["temp_c", "humidity", "wind_speed", "wind_dir", "precip_mm"]:
        if f"{c}_ow" in raw:
            d = (raw[c] - raw[f"{c}_ow"]).dropna()
            if len(d) >= 3:
                rows.append({"field": c, "n": len(d), "mean_diff (Open-Meteo - OpenWeather)": round(d.mean(), 3),
                             "mean_abs_diff": round(d.abs().mean(), 3)})
    for c in ["aqi_ow", "aqi_aqicn"]:
        if c in raw:
            d = (raw["aqi"] - raw[c]).dropna()
            if len(d) >= 3:
                rows.append({"field": f"aqi vs {c}", "n": len(d), "mean_diff (Open-Meteo - OpenWeather)": round(d.mean(), 3),
                             "mean_abs_diff": round(d.abs().mean(), 3)})
    if rows:
        out += ("\n\nOptional cross-checks (hours where OpenWeather / AQICN keys were set). Shows how far the "
                "Open-Meteo values are from independent sources:\n\n" + md(pd.DataFrame(rows)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    s = get_store()
    calls, fails, drift = s.read("agent_call_log"), s.read("failure_log"), s.read("drift_log")
    parts = [f"# Report statistics ({config.CITY})\n",
             "## Data sources used\n\n" + source_section(s.read("raw_observations")),
             "## LLM calls\n\n" + llm_section(calls, fails),
             "## Alert quality\n\n" + alert_quality(s.read("alerts"), s.read("features")),
             "## Realised forecast error (first 24h-ahead forecast per target time)\n\n"
             + realised_error(s.read("forecast_ledger"), s.read("features"))]
    if not drift.empty:
        ev = drift[drift["drifted"].astype(bool)]
        parts.append("## Drift\n\n" + f"{len(drift)} checks, {len(ev)} threshold crossings.\n\n"
                     + md(ev.groupby(["metric", "drift_type"]).agg(events=("score", "size"), max_score=("score", "max"))
                          .round(3).reset_index()))
    mm = s.read("model_metrics")
    if not mm.empty:
        last = mm[mm["run_id"] == mm.sort_values("trained_at").iloc[-1]["run_id"]]
        parts.append("## Latest model comparison (validation)\n\n" + md(
            last[["target", "model", "family", "rmse", "mae", "r2", "baseline_rmse", "is_champion"]].round(3)))
    text = "\n\n".join(parts)
    print(text)
    if a.out:
        open(a.out, "w").write(text)


if __name__ == "__main__":
    main()
