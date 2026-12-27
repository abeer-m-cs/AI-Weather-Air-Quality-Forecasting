"""Streamlit dashboard. Reads everything from the Feature Store (never calls APIs or models directly).

Local:  streamlit run dashboard/app.py
Cloud:  set HOPSWORKS_API_KEY, HOPSWORKS_PROJECT, CITY, LAT, LON, TIMEZONE in the app's Secrets.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

# Streamlit Cloud secrets -> environment, before src.config is imported
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float)):
            os.environ.setdefault(_k, str(_v))
except Exception:  # noqa: BLE001  (no secrets file when running locally)
    pass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from src import config, eda
from src.store import get_store

st.set_page_config(page_title=f"{config.CITY} 24h Forecast", page_icon="🌤️", layout="wide")


# ---- look & feel: "Arabian Sea" palette (also set in .streamlit/config.toml) ----
SEA = ["#22D3C5", "#FF7A66", "#F4C77B", "#5AA9E6", "#A78BFA", "#9BE564", "#F472B6", "#94A3B8"]
pio.templates["arabian_sea"] = go.layout.Template(layout=dict(
    colorway=SEA, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,38,56,0.55)",
    font=dict(color="#E6F4F7"), title=dict(font=dict(size=16, color="#E6F4F7")),
    xaxis=dict(gridcolor="rgba(230,244,247,0.08)", zerolinecolor="rgba(230,244,247,0.15)"),
    yaxis=dict(gridcolor="rgba(230,244,247,0.08)", zerolinecolor="rgba(230,244,247,0.15)"),
    legend=dict(bgcolor="rgba(0,0,0,0)")))
pio.templates.default = "arabian_sea"
_plotly_chart = st.plotly_chart
st.plotly_chart = lambda fig, *a, **k: _plotly_chart(fig, *a, **{"theme": None, **k})  # keep our colours

st.markdown("""
<style>
.hero{background:linear-gradient(120deg,#0B3C5D 0%,#0E6E7E 55%,#22D3C5 100%);border-radius:18px;
      padding:26px 32px;margin-bottom:14px;border:1px solid rgba(34,211,197,.35);
      box-shadow:0 8px 28px rgba(0,0,0,.35)}
.hero h1{margin:0;padding:0;font-size:2.1rem;color:#fff;letter-spacing:.3px}
.hero p{margin:6px 0 0;color:#D7F5F2;font-size:1rem}
div[data-testid="stMetric"]{background:#0D2638;border:1px solid rgba(34,211,197,.25);
      border-left:4px solid #FF7A66;border-radius:12px;padding:10px 14px}
button[data-baseweb="tab"][aria-selected="true"]{color:#22D3C5!important}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def store():
    return get_store()


@st.cache_data(ttl=300, show_spinner=False)
def load(name: str) -> pd.DataFrame:
    df = store().read(name)
    for c in df.columns:
        if c.endswith("_time") or c in ("ts", "issued_at", "trained_at", "saved_at"):
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def to_local(s: pd.Series) -> pd.Series:
    try:
        return s.dt.tz_localize("UTC").dt.tz_convert(config.TIMEZONE).dt.tz_localize(None)
    except Exception:  # noqa: BLE001
        return s


def empty(msg: str):
    st.info(msg)


COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
LEVEL_FN = {1: st.info, 2: st.warning, 3: st.error}

st.markdown(f'<div class="hero"><h1>🌊 {config.CITY} · Sky &amp; Air</h1>'
            "<p>24-hour forecast of weather and air quality, refreshed every hour by four AI agents</p></div>",
            unsafe_allow_html=True)
st.caption(f"Times shown in {config.TIMEZONE}. Data: [Open-Meteo.com](https://open-meteo.com/) weather (historical weather, "
           "historical forecast) and air quality (US AQI; air quality data from CAMS, Copernicus Atmosphere Monitoring "
           f"Service), CC BY 4.0 · Feature Store: {config.STORE_BACKEND} · forecasts refresh hourly.")
tabs = st.tabs(["Forecast & report", "Agent activity", "EDA", "Explainability", "Drift & failures", "Models"])

# ---------------------------------------------------------------- Forecast & report
with tabs[0]:
    fc, rep = load("forecasts"), load("reports")
    if rep.empty:
        empty("No weather report yet. The Report Agent runs daily and after each new alert.")
    else:
        r = rep.sort_values("issued_at").iloc[-1]
        st.subheader(r["headline"])
        st.write(r["body"])
        st.caption(f"Written {to_local(pd.Series([r['issued_at']])).iloc[0]:%a %d %b %H:%M} · source: "
                   f"{'LLM (' + str(r.get('model', '')) + ')' if r['source'] == 'llm' else 'template fallback'}")
    st.divider()
    if fc.empty:
        empty("No forecasts yet. Run the feature pipeline and the agents.")
    else:
        fc = fc[fc["target_time"] > pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(hours=1)]
        fc = fc.sort_values("issued_at").groupby(["metric", "target_time"], as_index=False).last()
        fc["local_time"] = to_local(fc["target_time"])
        wide = fc.pivot(index="local_time", columns="metric", values="forecast")
        k = st.columns(4)
        if "temp_c" in wide:
            k[0].metric("Temperature", f"{wide['temp_c'].iloc[-1]:.1f} °C",
                        f"range {wide['temp_c'].min():.0f} to {wide['temp_c'].max():.0f}", delta_color="off")
        if "aqi" in wide:
            k[1].metric("AQI (peak)", f"{wide['aqi'].max():.0f}", f"mean {wide['aqi'].mean():.0f}", delta_color="off")
        if "rain_prob" in wide:
            k[2].metric("Rain chance (peak)", f"{100 * wide['rain_prob'].max():.0f} %",
                        f"up to {wide['precip_mm'].max():.1f} mm/h", delta_color="off")
        if "wind_speed" in wide:
            d = COMPASS[int((wide["wind_dir"].median() % 360) / 22.5 + 0.5) % 16] if "wind_dir" in wide else ""
            k[3].metric("Wind (peak)", f"{wide['wind_speed'].max():.1f} m/s", f"mostly {d}", delta_color="off")
        cols = st.columns(2)
        for i, m in enumerate(config.LEDGER_METRICS):
            if m not in wide:
                continue
            y = wide[m] * 100 if m == "rain_prob" else wide[m]
            fig = go.Figure(go.Scatter(x=wide.index, y=y, mode="lines+markers" if m == "wind_dir" else "lines",
                                       line=dict(width=2)))
            fig.update_layout(title=config.METRIC_LABELS[m] if m != "rain_prob" else "Rain probability (%)",
                              height=260, margin=dict(l=10, r=10, t=40, b=10))
            if m == "wind_dir":
                fig.update_yaxes(range=[0, 360], dtick=90)
            cols[i % 2].plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- Agent activity
with tabs[1]:
    state = load("agent_state")
    alerts_now = []
    if not state.empty:
        s = json.loads(state.sort_values("saved_at").iloc[-1]["state_json"])
        alerts_now = s.get("last_alerts", [])
        st.caption(f"Agent runs so far: {s.get('run_count', 0)} · last run {s.get('last_run', 'n/a')} UTC")
    st.subheader("Active alerts")
    if not alerts_now:
        st.success("No hazards in the next 24 hours.")
    for a in alerts_now:
        LEVEL_FN[a["level"]](f"**{a['level_name']}: {a['label']}** ({a['metric'].replace('_', ' ')}), peak "
                             f"{a['peak_value']} · text source: {a.get('text_source', '')}")
        c = st.columns(3)
        for col, (aud, title) in zip(c, [("general", "General public"), ("sensitive", "Sensitive groups"),
                                          ("workers", "Outdoor workers")]):
            col.markdown(f"**{title}**")
            col.write(a.get(f"text_{aud}") or "_Not affected_")
    st.subheader("Alert history")
    ah = load("alerts")
    if ah.empty:
        empty("No alerts written yet.")
    else:
        st.dataframe(ah.sort_values("issued_at", ascending=False)[
            ["issued_at", "metric", "label", "level_name", "peak_value", "audiences", "text_source"]],
            width="stretch", hide_index=True)
    st.subheader("Agent decisions")
    dec = load("agent_decisions")
    if dec.empty:
        empty("No decisions logged yet.")
    else:
        st.dataframe(dec.sort_values("ts", ascending=False).head(200)[["ts", "agent", "decision", "detail"]],
                     width="stretch", hide_index=True)
    st.subheader("LLM call log")
    calls = load("agent_call_log")
    if calls.empty:
        empty("No LLM calls logged yet.")
    else:
        c = st.columns(4)
        c[0].metric("Calls", len(calls))
        c[1].metric("Success rate", f"{100 * calls['status'].eq('ok').mean():.0f} %")
        c[2].metric("Median latency", f"{calls['latency_ms'].median():.0f} ms")
        c[3].metric("Failed calls", int((calls["status"] != "ok").sum()))
        st.dataframe(calls.sort_values("ts", ascending=False).head(100)[
            ["ts", "agent", "model", "status", "latency_ms", "prompt", "response"]],
            width="stretch", hide_index=True)

# ---------------------------------------------------------------- EDA
with tabs[2]:
    feats, raw = load("features"), load("raw_observations")
    if feats.empty:
        empty("No features yet. Run the backfill.")
    else:
        feats = eda.with_wind_dir(feats)
        raw = eda.with_wind_dir(raw) if not raw.empty else None
        label = st.selectbox("Metric", list(eda.EDA_METRICS))
        col = eda.EDA_METRICS[label]
        st.dataframe(eda.summary(feats, col, raw).round(3).to_frame("value").T, width="stretch")
        a, b = st.columns(2)
        ts_fig = px.line(feats, x="ts", y=col, title=f"{label} over time")
        imp = feats[feats["was_imputed"].astype(bool)]
        ts_fig.add_trace(go.Scatter(x=imp["ts"], y=imp[col], mode="markers", name="imputed hour",
                                    marker=dict(color="#FF7A66", size=4)))
        a.plotly_chart(ts_fig, width="stretch")
        b.plotly_chart(px.histogram(feats, x=col, nbins=40, title="Distribution"), width="stretch")
        a, b = st.columns(2)
        hp = eda.hourly_profile(feats, col)
        a.plotly_chart(px.line(hp, x="hour", y="mean", error_y="std", title="Average by hour of day (UTC)"),
                       width="stretch")
        ac = eda.acf(feats[col])
        b.plotly_chart(px.bar(x=list(range(len(ac))), y=ac, title="Autocorrelation (lag in hours)",
                              labels={"x": "lag (h)", "y": "ACF"}), width="stretch")
        a, b = st.columns(2)
        a.plotly_chart(px.imshow(eda.correlation(feats), text_auto=".2f", title="Correlation between metrics",
                                 color_continuous_scale="RdBu_r", zmin=-1, zmax=1), width="stretch")
        p = eda.adf_pvalue(feats[col])
        b.markdown(f"**Stationarity (ADF test):** p = {p:.3f} → "
                   f"{'stationary' if p < 0.05 else 'non-stationary (trend/seasonality present)'}")
        b.markdown("Strong daily seasonality (see hour-of-day profile and the lag-24 ACF peak) is why the models use "
                   "lag-24, hour-of-day features and a 24 h seasonal term in SARIMAX.")

# ---------------------------------------------------------------- Explainability
with tabs[3]:
    ex = load("explanations")
    if ex.empty:
        empty("No explanations yet. They are produced by the training pipeline.")
    else:
        st.caption("Explanations are for the Random Forest trained for each target.")
        t = st.selectbox("Target", sorted(ex["target"].unique()))
        e = ex[(ex["target"] == t) & (ex["trained_at"] == ex[ex["target"] == t]["trained_at"].max())]
        a, b = st.columns(2)
        sh = e[e["method"] == "shap"].sort_values("value")
        a.plotly_chart(px.bar(sh, x="value", y="feature", orientation="h",
                              title="SHAP: mean |impact| on the 24h-ahead forecast"), width="stretch")
        li = e[e["method"] == "lime"].sort_values("value")
        li = li.assign(effect=np.where(li["value"] >= 0, "raises forecast", "lowers forecast"))
        b.plotly_chart(px.bar(li, x="value", y="feature", orientation="h", color="effect",
                              title="LIME: why the latest forecast is what it is"), width="stretch")

# ---------------------------------------------------------------- Drift & failures
with tabs[4]:
    dl = load("drift_log")
    st.subheader("Drift")
    if dl.empty:
        empty("No drift checks logged yet.")
    else:
        dtype = st.radio("Drift type", ["data", "model"], horizontal=True)
        d = dl[dl["drift_type"] == dtype].sort_values("ts")
        thr = d["threshold"].iloc[-1] if len(d) else None
        fig = px.line(d, x="ts", y="score", color="metric",
                      title="PSI (data drift)" if dtype == "data" else "Recent MAE / validation MAE (model drift)")
        if thr is not None:
            fig.add_hline(y=thr, line_dash="dash", annotation_text=f"threshold {thr}")
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Drift events** (threshold crossed)")
        ev = dl[dl["drifted"].astype(bool)].sort_values("ts", ascending=False)
        st.dataframe(ev[["ts", "metric", "drift_type", "score", "threshold", "action", "detail"]]
                     if len(ev) else pd.DataFrame({"status": ["no drift events"]}),
                     width="stretch", hide_index=True)
    st.subheader("Failed agent calls")
    fl = load("failure_log")
    if fl.empty:
        st.success("No failures logged.")
    else:
        st.dataframe(fl.sort_values("ts", ascending=False)[
            ["ts", "agent", "error_type", "error_message", "fallback_used"]], width="stretch", hide_index=True)

# ---------------------------------------------------------------- Models
with tabs[5]:
    mm = load("model_metrics")
    if mm.empty:
        empty("No training runs yet.")
    else:
        last = mm[mm["run_id"] == mm.sort_values("trained_at").iloc[-1]["run_id"]].copy()
        st.caption(f"Latest training run: {last['trained_at'].iloc[0]} ({last['reason'].iloc[0]}). Validation = most "
                   "recent 20% of the data; every model is compared with the naive 24h baseline.")
        last["vs_baseline_%"] = (100 * (1 - last["rmse"] / last["baseline_rmse"])).round(1)
        st.dataframe(last[["target", "model", "family", "rmse", "mae", "r2", "vs_baseline_%", "is_champion",
                           "registered"]].round(3), width="stretch", hide_index=True)
        t = st.selectbox("Compare models for", sorted(last["target"].unique()))
        st.plotly_chart(px.bar(last[last["target"] == t], x="model", y="rmse", color="family",
                               title=f"Validation RMSE: {t}"), width="stretch")
