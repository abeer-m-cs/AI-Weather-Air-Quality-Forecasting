"""Assemble one record per hour.

Open-Meteo is the primary source for every metric (see src/ingest/openmeteo.py). OpenWeather and AQICN are
OPTIONAL cross-checks: if their keys are set, their live values are stored in separate `*_ow` / `aqi_aqicn`
columns (to measure how well the sources agree, and as a backup when Open-Meteo has a gap). Without keys the
pipeline needs no API key at all.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.aqi import compute_us_aqi

WEATHER = ["temp_c", "humidity", "wind_speed", "wind_dir", "precip_mm", "uv_index", "precip_prob"]
POLLUTANTS = ["pm2_5", "pm10", "o3", "no2", "so2", "co"]
OW_FIELDS = ["temp_c", "humidity", "wind_speed", "wind_dir", "precip_mm"]
CROSS = [f"{c}_ow" for c in OW_FIELDS] + ["aqi_ow", "aqi_aqicn"]
RAW_COLS = (["ts"] + WEATHER + POLLUTANTS + ["aqi"] + CROSS + ["source_weather", "source_uv_pp", "source_aqi"])


def _num(d: dict | None, key: str) -> float:
    v = (d or {}).get(key, np.nan)
    return np.nan if v is None else float(v)


def _with_aqi(rec: dict) -> None:
    """`aqi` is Open-Meteo's us_aqi; if it is missing but pollutants exist, compute the US AQI from them."""
    if pd.isna(rec["aqi"]) and any(not pd.isna(rec[p]) for p in POLLUTANTS):
        rec["aqi"] = float(compute_us_aqi(**{p: rec[p] for p in POLLUTANTS}))
        rec["source_aqi"] = "computed-from-open-meteo-pollutants"


def fuse_record(ts, om_weather: dict | None, om_aq: dict | None, ow: dict | None = None,
                aq: dict | None = None) -> dict:
    rec = {c: np.nan for c in RAW_COLS}
    rec["ts"] = pd.Timestamp(ts).floor("h")
    rec["source_weather"] = (om_weather or {}).get("source_weather", "none") if om_weather else "none"
    rec["source_uv_pp"] = (om_weather or {}).get("source_uv_pp", "none") if om_weather else "none"
    rec["source_aqi"] = "none"
    for c in WEATHER:
        rec[c] = _num(om_weather, c)
    for c in POLLUTANTS + ["aqi"]:
        rec[c] = _num(om_aq, c)
    if om_aq and not pd.isna(rec["aqi"]):
        rec["source_aqi"] = om_aq.get("source_aqi", "open-meteo-air-quality")
    _with_aqi(rec)
    for c in OW_FIELDS:                      # optional cross-check: OpenWeather
        rec[f"{c}_ow"] = _num(ow, c)
    if ow and any(not pd.isna(_num(ow, p)) for p in POLLUTANTS):
        rec["aqi_ow"] = float(compute_us_aqi(**{p: _num(ow, p) for p in POLLUTANTS}))
    rec["aqi_aqicn"] = _num(aq, "aqicn_aqi")  # optional cross-check: AQICN station
    return rec


def fuse_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Backfill rows (already merged weather + air quality from Open-Meteo, with source columns)."""
    out = df.copy()
    for c in RAW_COLS:
        if c not in out:
            out[c] = "none" if c.startswith("source_") else np.nan
    missing_aqi = out["aqi"].isna() & out[POLLUTANTS].notna().any(axis=1)
    if missing_aqi.any():
        out.loc[missing_aqi, "aqi"] = compute_us_aqi(**{p: out.loc[missing_aqi, p] for p in POLLUTANTS})
        out.loc[missing_aqi, "source_aqi"] = "computed-from-open-meteo-pollutants"
    for c in ("source_weather", "source_uv_pp", "source_aqi"):
        out[c] = out[c].fillna("none")
    return out[RAW_COLS]
