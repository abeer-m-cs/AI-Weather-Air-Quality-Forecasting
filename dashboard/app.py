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

st.set_page_config(page_title=f"{config.CITY} Weather & Air Quality", page_icon=str(Path(__file__).with_name("favicon.png")),
                   layout="wide")


# ---- look & feel: "Indigo Pop" palette (CSS and cards live in dashboard/theme_ui.py, theme colours in .streamlit/config.toml)
import theme_ui as ui  # noqa: E402

pio.templates["indigo_pop"] = go.layout.Template(layout=dict(
    colorway=ui.PALETTE, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=ui.INK, family="Poppins, sans-serif"), title=dict(font=dict(size=15, color=ui.INK)),
    xaxis=dict(gridcolor="rgba(255,255,255,.09)", zerolinecolor="rgba(255,255,255,.15)"),
    yaxis=dict(gridcolor="rgba(255,255,255,.09)", zerolinecolor="rgba(255,255,255,.15)"),
    legend=dict(bgcolor="rgba(0,0,0,0)")))
pio.templates.default = "indigo_pop"
_plotly_chart = st.plotly_chart
st.plotly_chart = lambda fig, *a, **k: _plotly_chart(fig, *a, **{"theme": None, **k})  # keep our colours

st.markdown(ui.CSS, unsafe_allow_html=True)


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

_rep0 = load("reports")
_upd = "waiting for the first forecast"
if not _rep0.empty:
    _upd = f"{to_local(pd.Series([_rep0.sort_values('issued_at').iloc[-1]['issued_at']])).iloc[0]:%a %d %b, %H:%M} ({config.TIMEZONE})"
st.markdown(ui.hero(f"{config.CITY} Weather & Air Quality Forecast",
                    "Temperature, rain, humidity, UV, wind and air quality for the next 24 hours, updated every hour", _upd),
            unsafe_allow_html=True)
tabs = st.tabs(["Forecast & report", "Agent activity", "EDA", "Explainability", "Drift & failures", "Models"])

# ---------------------------------------------------------------- Forecast & report
def best_window(wide: pd.DataFrame, hours: int = 2):
    """Best `hours`-long stretch between 06:00 and 21:00: low AQI, low UV, no rain, light wind."""
    need = {"aqi", "uv_index"} & set(wide.columns)
    if not need:
        return None
    day = wide[(wide.index.hour >= 6) & (wide.index.hour <= 20)]
    if len(day) < hours:
        return None
    score = (day["aqi"] / 50 if "aqi" in day else 0) + (day["uv_index"] / 3 if "uv_index" in day else 0) \
        + (day["rain_prob"] * 4 if "rain_prob" in day else 0) + (day["wind_speed"].clip(lower=8) / 10 - 0.8 if "wind_speed" in day else 0)
    roll = score.rolling(hours).mean().dropna()
    if roll.empty:
        return None
    end = roll.idxmin()
    start = end - pd.Timedelta(hours=hours - 1)
    seg = day.loc[start:end]
    return start, end, seg


with tabs[0]:
    fc, rep = load("forecasts"), load("reports")
    if rep.empty:
        empty("No weather report yet. The Report Agent runs daily and after each new alert.")
    else:
        r = rep.sort_values("issued_at").iloc[-1]
        src = f"LLM · {r.get('model', '')}" if r["source"] == "llm" else "template fallback"
        when = f"{to_local(pd.Series([r['issued_at']])).iloc[0]:%a %d %b %H:%M}"
        import html as _h
        st.markdown(f'<div class="brief"><h3>{_h.escape(str(r["headline"]))}</h3><p>{_h.escape(str(r["body"]))}</p>'
                    f'<div class="meta"><span>Written by the Weather Report Agent</span><span>{when}</span>'
                    f'<span>{_h.escape(src)}</span></div></div>', unsafe_allow_html=True)
    if fc.empty:
        empty("No forecasts yet. Run the feature pipeline and the agents.")
    else:
        fc = fc[fc["target_time"] > pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(hours=1)]
        fc = fc.sort_values("issued_at").groupby(["metric", "target_time"], as_index=False).last()
        fc["local_time"] = to_local(fc["target_time"])
        wide = fc.pivot(index="local_time", columns="metric", values="forecast").sort_index()
        has = set(wide.columns)
        hi_ = None
        if {"temp_c", "humidity"} <= has:
            from src.agents.alert import heat_index_c
            hi_ = heat_index_c(wide["temp_c"], wide["humidity"])

        # ---- derived numbers
        pen = 0.0
        if "aqi" in has: pen += float(wide["aqi"].mean()) / 40
        if "uv_index" in has: pen += float(wide["uv_index"].max()) / 3.5
        if "rain_prob" in has: pen += float(wide["rain_prob"].max()) * 2
        if hi_ is not None: pen += max(0.0, float(hi_.max()) - 32) / 2 + max(0.0, 12 - float(wide["temp_c"].max())) / 3
        comfort = max(0.0, min(10.0, 10 - pen))
        cname, ccol = ("Great", ui.MINT) if comfort >= 7.5 else ("Okay", ui.YEL) if comfort >= 5 else ("Poor", ui.PINK)

        # ---- infographic row: rings, striped bars, radar
        st.markdown(ui.section("Your day at a glance"), unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1.25, 1, 1.1])
        rings = []
        if "rain_prob" in has: rings.append((100 * float(wide["rain_prob"].max()), ui.CYAN, "Peak chance of rain", None))
        if "humidity" in has: rings.append((float(wide["humidity"].mean()), ui.LAV, "Average humidity", None))
        rings.append((comfort * 10, ui.PINK, f"Outdoor comfort: {cname}", f"{comfort:.1f}/10"))
        if "aqi" in has: rings.append((100 * float((wide["aqi"] <= 100).mean()), ui.MINT, "Hours with good or moderate air", None))
        c1.markdown(ui.rings_panel("Today in four numbers", rings), unsafe_allow_html=True)
        if "aqi" in has:
            n = len(wide)
            cats = [("Good (0-50)", 0, 50, ui.MINT), ("Moderate (51-100)", 50, 100, ui.YEL),
                    ("Unhealthy for sensitive (101-150)", 100, 150, ui.CORAL), ("Unhealthy or worse (151+)", 150, 10**6, ui.PINK)]
            items = []
            for lab, lo, hi, col in cats:
                k = int(((wide["aqi"] > lo) & (wide["aqi"] <= hi)).sum()) if lo else int((wide["aqi"] <= hi).sum())
                items.append((lab, 100 * k / n, col, f"{k} h"))
            c2.markdown(ui.stripe_bars("Air quality across the day", items), unsafe_allow_html=True)
        axes, day_v, night_v = [], [], []
        hrs = wide.index.hour
        dmask, nmask = (hrs >= 6) & (hrs < 18), ~((hrs >= 6) & (hrs < 18))
        for key, lab, scale in [("aqi", "Smog", 200), ("uv_index", "UV", 11), ("rain_prob", "Rain chance", 1),
                                ("humidity", "Humidity", 100), ("wind_speed", "Wind", 10), ("temp_c", "Heat", 45)]:
            if key in has:
                axes.append(lab)
                day_v.append(min(100.0, 100 * float(wide.loc[dmask, key].mean() if dmask.any() else 0) / scale))
                night_v.append(min(100.0, 100 * float(wide.loc[nmask, key].mean() if nmask.any() else 0) / scale))
        if len(axes) >= 3:
            c3.plotly_chart(ui.radar(axes, [("Daytime (06-18)", day_v, ui.PINK), ("Night", night_v, ui.CYAN)], "Day versus night"), width="stretch")

        # ---- metric cards
        st.markdown(ui.section("The numbers"), unsafe_allow_html=True)
        cards, d = [], 0.0
        if "aqi" in has:
            pk = float(wide["aqi"].max()); name, col = ui.aqi_cat(pk)
            cards.append(ui.card("Air quality (AQI)", f"{pk:.0f}", "peak", f"average {wide['aqi'].mean():.0f} · worst at {wide['aqi'].idxmax():%H:%M}",
                                 f'<div class="gauge"><b style="left:{min(100, 100 * pk / 300):.1f}%"></b></div>', col, ui.chip(name, col), d)); d += .05
        if "temp_c" in has:
            t = wide["temp_c"]
            cards.append(ui.card("Temperature", f"{t.iloc[0]:.0f}", "°C", f"low {t.min():.0f}° · high {t.max():.0f}° (at {t.idxmax():%H:%M})", ui.spark(t, ui.PINK), ui.PINK, "", d)); d += .05
        if hi_ is not None:
            cards.append(ui.card("Feels like", f"{hi_.iloc[0]:.0f}", "°C", f"warmest feel {hi_.max():.0f}° at {hi_.idxmax():%H:%M}", ui.spark(hi_, ui.YEL), ui.YEL, "", d)); d += .05
        if "uv_index" in has:
            pk = float(wide["uv_index"].max()); name, col = ui.uv_cat(pk)
            cards.append(ui.card("UV index", f"{pk:.1f}", "peak", f"strongest at {wide['uv_index'].idxmax():%H:%M}", ui.spark(wide["uv_index"], col), col, ui.chip(name, col), d)); d += .05
        if "rain_prob" in has:
            mm = float(wide["precip_mm"].max()) if "precip_mm" in has else 0.0
            cards.append(ui.card_with_visual("Rain", ui.ring(100 * float(wide["rain_prob"].max()), ui.CYAN), f"{mm:.1f}", "mm/h", "heaviest hour<br>ring = peak chance", ui.CYAN, d)); d += .05
        if "humidity" in has:
            h = wide["humidity"]
            cards.append(ui.card("Humidity", f"{h.mean():.0f}", "%", f"between {h.min():.0f}% and {h.max():.0f}%", f'<div class="bar" style="--c:{ui.LAV}"><b style="width:{h.mean():.0f}%"></b></div>', ui.LAV, "", d)); d += .05
        if "wind_speed" in has:
            dr = float(wide["wind_dir"].median() % 360) if "wind_dir" in has else 0.0
            cards.append(ui.card_with_visual("Wind", ui.compass(dr), f"{wide['wind_speed'].max():.1f}", "m/s", f"from the {COMPASS[int(dr / 22.5 + 0.5) % 16]}<br>average {wide['wind_speed'].mean():.1f}", ui.MINT, d)); d += .05
        cards.append(ui.card("Outdoor comfort", f"{comfort:.1f}", "/ 10", "air, sun, rain and heat combined",
                             f'<div class="bar" style="--c:{ccol}"><b style="width:{comfort * 10:.0f}%"></b></div>', ccol, ui.chip(cname, ccol), d))
        st.markdown('<div class="grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

        # ---- hour strip + timeline
        if "aqi" in has:
            labs = [f"{t:%H}" for t in wide.index]
            cols_ = [ui.aqi_cat(v)[1] for v in wide["aqi"]]
            st.markdown('<div class="panel"><h4>Air quality hour by hour (AQI)</h4>'
                        + ui.hour_strip(labs, list(wide["aqi"]), cols_, [f"{v:.0f}" for v in wide["aqi"]])
                        + '<div class="meta" style="margin-top:10px">' + "".join(f'<span style="border-left:10px solid {c}">{n}</span>' for n, c in
                        [("Good", ui.MINT), ("Moderate", ui.YEL), ("Unhealthy for sensitive", ui.CORAL), ("Unhealthy", ui.PINK), ("Very unhealthy", ui.LAV)])
                        + "</div></div>", unsafe_allow_html=True)
        ev = []
        if "temp_c" in has: ev.append((wide["temp_c"].idxmax(), "Warmest", f"{wide['temp_c'].max():.0f} °C", ui.PINK))
        if "uv_index" in has and wide["uv_index"].max() > 0: ev.append((wide["uv_index"].idxmax(), "UV peak", f"index {wide['uv_index'].max():.1f}", ui.YEL))
        if "aqi" in has: ev.append((wide["aqi"].idxmax(), "Worst air", f"AQI {wide['aqi'].max():.0f}", ui.CORAL))
        if "wind_speed" in has: ev.append((wide["wind_speed"].idxmax(), "Windiest", f"{wide['wind_speed'].max():.1f} m/s", ui.MINT))
        if "rain_prob" in has and wide["rain_prob"].max() >= .2: ev.append((wide["rain_prob"].idxmax(), "Rain risk", f"{100 * wide['rain_prob'].max():.0f}% chance", ui.CYAN))
        bw = best_window(wide)
        if bw: ev.append((bw[0], "Best time outside", f"until {(bw[1] + pd.Timedelta(hours=1)):%H:%M}", ui.LAV))
        if ev:
            ev = sorted(ev, key=lambda e: e[0])
            st.markdown("<div style='height:14px'></div>" + ui.timeline([(f"{t:%H:%M}", ti, de, co) for t, ti, de, co in ev]), unsafe_allow_html=True)

        # ---- charts
        st.markdown(ui.section("Hour by hour"), unsafe_allow_html=True)
        AQI_BANDS = [(0, 50, ui.MINT), (50, 100, ui.YEL), (100, 150, ui.CORAL), (150, 200, ui.PINK), (200, 300, ui.LAV)]
        UV_BANDS = [(0, 3, ui.MINT), (3, 6, ui.YEL), (6, 8, ui.CORAL), (8, 11, ui.PINK), (11, 16, ui.LAV)]
        x = wide.index
        figs = []
        if "temp_c" in has:
            ser = [("Temperature", wide["temp_c"], ui.PINK)] + ([("Feels like", hi_, ui.YEL)] if hi_ is not None else [])
            lo_ = min(float(wide["temp_c"].min()), float(hi_.min()) if hi_ is not None else 99)
            hi2 = max(float(wide["temp_c"].max()), float(hi_.max()) if hi_ is not None else -99)
            figs.append(ui.area(x, ser, "Temperature and feels-like (°C)", yrange=(float(np.floor(lo_ - 2)), float(np.ceil(hi2 + 2)))))
        if "aqi" in has:
            figs.append(ui.bars(x, wide["aqi"], [ui.aqi_cat(v)[1] for v in wide["aqi"]], "Air quality index (colour = health category)"))
        if "uv_index" in has:
            figs.append(ui.area(x, [("UV index", wide["uv_index"], ui.YEL)], "UV index", bands=UV_BANDS, yrange=(0, max(9.0, float(wide["uv_index"].max()) * 1.15))))
        if "rain_prob" in has:
            figs.append(ui.bars(x, 100 * wide["rain_prob"], [ui.CYAN] * len(x), "Chance of rain (%)", yrange=(0, 100)))
        if "humidity" in has:
            figs.append(ui.area(x, [("Humidity", wide["humidity"], ui.LAV)], "Relative humidity (%)", yrange=(0, 100)))
        if "wind_speed" in has:
            figs.append(ui.area(x, [("Wind speed", wide["wind_speed"], ui.MINT)], "Wind speed (m/s)", yrange=(0, max(5.0, float(wide["wind_speed"].max()) * 1.2))))
        if "precip_mm" in has:
            figs.append(ui.bars(x, wide["precip_mm"], [ui.PINK] * len(x), "Rainfall (mm/h)", fmt=".2f"))
        if "wind_dir" in has:
            wf = go.Figure(go.Scatter(x=x, y=wide["wind_dir"], mode="markers", marker=dict(color=ui.LAV, size=9, line=dict(color=ui.BG, width=1)),
                                      hovertemplate="%{y:.0f}°<extra></extra>"))
            ui.base_layout(wf, "Wind direction (° from north)")
            wf.update_yaxes(range=[0, 360], dtick=90)
            figs.append(wf)
        cols = st.columns(2)
        for i, f_ in enumerate(figs):
            cols[i % 2].plotly_chart(f_, width="stretch")

# ---------------------------------------------------------------- Agent activity
with tabs[1]:
    state = load("agent_state")
    alerts_now = []
    if not state.empty:
        s = json.loads(state.sort_values("saved_at").iloc[-1]["state_json"])
        alerts_now = s.get("last_alerts", [])
        st.caption(f"Agent runs so far: {s.get('run_count', 0)} · last run {s.get('last_run', 'n/a')} UTC")
    st.markdown(ui.section("Active alerts"), unsafe_allow_html=True)
    if not alerts_now:
        st.markdown(ui.ok_card("No hazards in the next 24 hours."), unsafe_allow_html=True)
    for a in alerts_now:
        lvl_col = {1: ui.YEL, 2: ui.CORAL, 3: ui.PINK}.get(a["level"], ui.CYAN)
        st.markdown(ui.alert_card(a["level_name"], a["label"], a["metric"].replace("_", " "), a["peak_value"], a.get("text_source", ""),
                                  [("General public", a.get("text_general")), ("Sensitive groups", a.get("text_sensitive")),
                                   ("Outdoor workers", a.get("text_workers"))], lvl_col), unsafe_allow_html=True)
    st.markdown(ui.section("Alert history"), unsafe_allow_html=True)
    ah = load("alerts")
    if ah.empty:
        empty("No alerts written yet.")
    else:
        st.dataframe(ah.sort_values("issued_at", ascending=False)[
            ["issued_at", "metric", "label", "level_name", "peak_value", "audiences", "text_source"]],
            width="stretch", hide_index=True)
    st.markdown(ui.section("Agent decisions"), unsafe_allow_html=True)
    dec = load("agent_decisions")
    if dec.empty:
        empty("No decisions logged yet.")
    else:
        st.dataframe(dec.sort_values("ts", ascending=False).head(200)[["ts", "agent", "decision", "detail"]],
                     width="stretch", hide_index=True)
    st.markdown(ui.section("LLM call log"), unsafe_allow_html=True)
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
                                 color_continuous_scale=[ui.CYAN, "#1E1E52", ui.PINK], zmin=-1, zmax=1), width="stretch")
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
    st.markdown(ui.section("Drift"), unsafe_allow_html=True)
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
    st.markdown(ui.section("Failed agent calls"), unsafe_allow_html=True)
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

st.markdown(f'<div class="foot">Times shown in {config.TIMEZONE} · weather and air-quality data from '
            '<a href="https://open-meteo.com/" style="color:#22D3C5">Open-Meteo.com</a> (CC BY 4.0; air quality from CAMS, Copernicus '
            f'Atmosphere Monitoring Service) · Feature Store: {config.STORE_BACKEND} · forecasts refresh hourly<br>'
            'Made with 💙 in Karachi · four LangGraph agents</div>', unsafe_allow_html=True)
