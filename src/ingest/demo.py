"""Deterministic synthetic hourly data used when DEMO_MODE=1 (no API keys needed).

Only for testing the pipeline end to end. Never use it for the real submission data.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from src.features.aqi import compute_us_aqi

EPOCH = pd.Timestamp("2022-01-01")
N = 24 * 365 * 6


def _ar1(rng, n, phi, sigma):
    return lfilter([1], [1, -phi], rng.normal(0, sigma, n))


@lru_cache(maxsize=1)
def _series() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range(EPOCH, periods=N, freq="h")
    h, doy = idx.hour.values, idx.dayofyear.values
    season = np.sin(2 * np.pi * (doy - 110) / 365)
    temp = 24 + 7 * season + 5 * np.sin(2 * np.pi * (h - 9) / 24) + _ar1(rng, N, 0.97, 0.5)
    hum = np.clip(62 - 1.6 * (temp - 24) + _ar1(rng, N, 0.95, 2.5), 8, 100)
    wind = np.abs(3.5 + 1.5 * np.sin(2 * np.pi * (h - 14) / 24) + _ar1(rng, N, 0.9, 0.5))
    wdir = (200 + 60 * np.sin(2 * np.pi * doy / 365) + 20 * _ar1(rng, N, 0.98, 1.0)) % 360
    uv = np.clip(9 * np.maximum(0, np.sin(np.pi * (h - 6) / 12)) * (0.75 + 0.25 * season)
                 * np.clip(1 - 0.012 * (hum - 40), 0.3, 1.2) + rng.normal(0, 0.3, N), 0, None)
    uv[(h < 6) | (h > 18)] = 0
    wet = _ar1(rng, N, 0.985, 1.0) + 0.02 * (hum - 60)
    precip = np.where(wet > 1.7, np.abs(rng.gamma(1.2, 1.5, N)), 0.0)
    pprob = np.clip(100 / (1 + np.exp(-(wet - 1.4) * 2.5)) + rng.normal(0, 4, N), 0, 100)
    pm25 = np.clip(30 + 25 * np.cos(2 * np.pi * (doy + 20) / 365) + 8 * np.sin(2 * np.pi * (h - 7) / 12)
                   + _ar1(rng, N, 0.985, 3.0) - 0.8 * wind - 3 * (precip > 0), 2, None)
    pm10 = pm25 * 1.6 + rng.normal(0, 4, N)
    df = pd.DataFrame({"ts": idx, "temp_c": temp, "humidity": hum, "wind_speed": wind, "wind_dir": wdir,
                       "uv_index": uv, "precip_mm": precip, "precip_prob": pprob, "pm2_5": pm25, "pm10": np.clip(pm10, 1, None),
                       "o3": np.clip(40 + 25 * np.sin(2 * np.pi * (h - 9) / 24) + rng.normal(0, 5, N), 1, None),
                       "no2": np.clip(25 + 10 * np.cos(2 * np.pi * (h - 8) / 12) + rng.normal(0, 4, N), 1, None),
                       "so2": np.clip(8 + rng.normal(0, 2, N), 0.5, None),
                       "co": np.clip(500 + 150 * np.cos(2 * np.pi * (h - 8) / 12) + rng.normal(0, 40, N), 50, None)})
    return df


def history(start, end, aqicn_from=None, gap_rate: float = 0.02, seed: int = 11) -> pd.DataFrame:
    """Synthetic Open-Meteo-style rows for [start, end] (weather + us_aqi + pollutants), with random gaps that
    mimic API downtime. `aqicn_from` adds the optional AQICN cross-check column from that date on."""
    start, end = pd.Timestamp(start).floor("h"), pd.Timestamp(end).floor("h")
    df = _series()
    df = df[(df.ts >= start) & (df.ts <= end)].copy().reset_index(drop=True)
    df["aqi"] = compute_us_aqi(pm2_5=df["pm2_5"], pm10=df["pm10"], o3=df["o3"], no2=df["no2"], so2=df["so2"], co=df["co"])
    rng = np.random.default_rng(seed)
    cols = [c for c in df.columns if c != "ts"]
    for s0 in np.flatnonzero(rng.random(len(df)) < gap_rate / 3):  # a few multi-hour outages
        df.loc[s0:s0 + rng.integers(1, 7), cols] = np.nan
    df["source_weather"], df["source_uv_pp"], df["source_aqi"] = "open-meteo-archive", "open-meteo-historical-forecast", "open-meteo-air-quality"
    df["aqi_aqicn"] = np.nan
    if aqicn_from is not None:
        m = df.ts >= pd.Timestamp(aqicn_from)
        df.loc[m, "aqi_aqicn"] = df.loc[m, "aqi"] * 1.05
    return df


def current(ts) -> tuple[dict, dict, dict, dict]:
    """(open-meteo weather, open-meteo air quality, openweather-like, aqicn-like) dicts for one hour."""
    row = history(ts, ts, gap_rate=0.0).iloc[0].to_dict()
    om_w = {k: row[k] for k in ["ts", "temp_c", "humidity", "wind_speed", "wind_dir", "precip_mm", "uv_index",
                                "precip_prob", "source_weather", "source_uv_pp"]}
    om_aq = {k: row[k] for k in ["ts", "aqi", "pm2_5", "pm10", "o3", "no2", "so2", "co", "source_aqi"]}
    ow = {k: row[k] for k in ["temp_c", "humidity", "wind_speed", "wind_dir", "precip_mm", "pm2_5", "pm10", "o3", "no2", "so2", "co"]}
    ow["temp_c"] += 0.2
    aq = {"ts": row["ts"], "aqicn_aqi": float(row["aqi"] * 1.05), "aqicn_station": "demo", "aqicn_stale": False}
    return om_w, om_aq, ow, aq
