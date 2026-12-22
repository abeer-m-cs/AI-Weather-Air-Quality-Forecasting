"""Imputation of missing hours (API downtime, sensor gaps).

Documented strategy, applied per column on a strict hourly grid:
  1. gap <= 3 h            -> forward-fill (value persists)
  2. gap <= 12 h, interior -> time-based linear interpolation
  3. longer gaps / edges   -> median of the same hour-of-day, then global median, then 0
Special cases:
  * uv_index: always the hour-of-day median (forward-filling daytime UV into the night would be wrong)
  * precip_mm: missing -> 0 (rain is sparse; zero is the conservative, unbiased fill)
  * wind direction: imputed through its sin/cos components, then converted back to degrees
  * AQI/temp/humidity/wind/precip: first filled from the optional cross-check sources (`*_ow`, `aqi_aqicn`) when available
Every imputed row is flagged (`was_imputed`, `n_imputed`) so models and the report can account for it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SHORT_GAP, MEDIUM_GAP = 3, 12
CORE = ["temp_c", "humidity", "wind_speed", "uv_index", "precip_prob", "aqi", "pm2_5", "pm10", "o3", "no2", "so2", "co",
        "wind_dir_sin", "wind_dir_cos"]
BOUNDS = {"humidity": (0, 100), "precip_prob": (0, 100), "uv_index": (0, 20), "wind_speed": (0, None), "aqi": (0, 500),
          "pm2_5": (0, None), "pm10": (0, None), "o3": (0, None), "no2": (0, None), "so2": (0, None),
          "co": (0, None), "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1)}


def _impute_series(s: pd.Series, hod_only: bool = False) -> tuple[pd.Series, dict]:
    isna = s.isna()
    counts = {"ffill": 0, "interpolate": 0, "hour_of_day": 0, "global_median": 0}
    if not isna.any():
        return s, counts
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    ffilled = s.ffill()
    interp = s.interpolate(method="time", limit_area="inside")
    hod = s.groupby(s.index.hour).median().reindex(s.index.hour).set_axis(s.index)
    gmed = s.median() if s.notna().any() else 0.0

    out = s.copy()
    for ts in s.index[isna]:
        if hod_only:
            v, m = hod[ts], "hour_of_day"
        elif run_len[ts] <= SHORT_GAP and not pd.isna(ffilled[ts]):
            v, m = ffilled[ts], "ffill"
        elif run_len[ts] <= MEDIUM_GAP and not pd.isna(interp[ts]):
            v, m = interp[ts], "interpolate"
        else:
            v, m = hod[ts], "hour_of_day"
        if pd.isna(v):
            v, m = gmed, "global_median"
        out[ts] = v
        counts[m] += 1
    return out, counts


def impute(raw: pd.DataFrame, end=None) -> tuple[pd.DataFrame, dict]:
    """Return (clean hourly frame indexed by ts, stats dict)."""
    df = raw.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.drop_duplicates("ts", keep="last").set_index("ts").sort_index()
    end = pd.Timestamp(end).floor("h") if end is not None else df.index.max()
    full = pd.date_range(df.index.min(), max(end, df.index.max()), freq="h", name="ts")
    df = df.reindex(full)

    if "precip_prob" not in df:
        df["precip_prob"] = np.nan
    for col, alt in [("aqi", "aqi_ow"), ("aqi", "aqi_aqicn"), ("temp_c", "temp_c_ow"), ("humidity", "humidity_ow"),
                     ("wind_speed", "wind_speed_ow"), ("wind_dir", "wind_dir_ow")]:  # optional cross-check sources
        if alt in df:
            df[col] = df[col].fillna(df[alt])
    if "precip_mm_ow" in df:
        df["precip_mm"] = df["precip_mm"].fillna(df["precip_mm_ow"])
    rad = np.deg2rad(df["wind_dir"])
    df["wind_dir_sin"], df["wind_dir_cos"] = np.sin(rad), np.cos(rad)

    cols = [c for c in CORE if c in df]
    missing = df[cols].isna()
    precip_missing = df["precip_mm"].isna()
    stats = {"rows": len(df), "missing_hours": int(missing.any(axis=1).sum()), "by_column": {}, "by_method": {}}
    for c in cols:
        df[c], counts = _impute_series(df[c], hod_only=(c == "uv_index"))
        stats["by_column"][c] = int(missing[c].sum())
        for m, n in counts.items():
            stats["by_method"][m] = stats["by_method"].get(m, 0) + n
    df["precip_mm"] = df["precip_mm"].fillna(0.0).clip(lower=0)
    stats["by_column"]["precip_mm"] = int(precip_missing.sum())
    stats["by_method"]["zero_fill"] = int(precip_missing.sum())

    for c, (lo, hi) in BOUNDS.items():
        if c in df:
            df[c] = df[c].clip(lower=lo, upper=hi)
    df["wind_dir"] = (np.degrees(np.arctan2(df["wind_dir_sin"], df["wind_dir_cos"])) % 360)
    df["is_rain"] = (df["precip_mm"] > 0.1).astype(int)
    flag = missing.any(axis=1) | precip_missing
    df["was_imputed"] = flag
    df["n_imputed"] = missing.sum(axis=1) + precip_missing.astype(int)
    stats["imputed_share"] = float(flag.mean())
    return df, stats
