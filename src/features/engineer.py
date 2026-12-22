"""Feature engineering and 24h-ahead target construction.

Input: clean, strictly hourly frame (output of impute). Output: one row per hour with
  * current values of the base series
  * time features: hour, day, month, day-of-week (+ cyclical sin/cos)
  * lags (1, 3, 6, 24 h), 3 h rate of change, rolling mean/std (6 h, 24 h)
  * targets target_<name> = value 24 rows (= 24 h) ahead. The newest 24 rows have NO target:
    they are used for forecasting only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

BASE_COLS = ["aqi", "temp_c", "humidity", "uv_index", "wind_speed", "precip_mm",
             "wind_dir_sin", "wind_dir_cos", "pm2_5", "pm10", "is_rain", "precip_prob"]
LAGS = [1, 3, 6, 24]
ROLL = [6, 24]
H = config.HORIZON_H


def build_features(clean: pd.DataFrame) -> pd.DataFrame:
    df = clean.sort_index()
    if len(df) > 1:
        steps = df.index.to_series().diff().dropna().unique()
        assert len(steps) == 1 and steps[0] == pd.Timedelta("1h"), "input must be a strict hourly grid"
    out = pd.DataFrame(index=df.index)
    for c in BASE_COLS:
        out[c] = df[c].astype(float)

    idx = df.index
    out["hour"], out["day"], out["month"], out["day_of_week"] = idx.hour, idx.day, idx.month, idx.dayofweek
    for name, val, period in [("hour", idx.hour, 24), ("dow", idx.dayofweek, 7), ("month", idx.month - 1, 12)]:
        out[f"{name}_sin"] = np.sin(2 * np.pi * val / period)
        out[f"{name}_cos"] = np.cos(2 * np.pi * val / period)

    feats = {}
    for c in BASE_COLS:
        s = df[c].astype(float)
        for L in LAGS:
            feats[f"{c}_lag{L}"] = s.shift(L)
        feats[f"{c}_roc3"] = s - s.shift(3)
        for w in ROLL:
            r = s.rolling(w, min_periods=w)
            feats[f"{c}_mean{w}h"] = r.mean()
            feats[f"{c}_std{w}h"] = r.std()
    out = pd.concat([out, pd.DataFrame(feats, index=idx)], axis=1)

    for name, spec in config.TARGETS.items():
        out[f"target_{name}"] = df[spec["base"]].astype(float).shift(-H)
    out["was_imputed"] = df["was_imputed"].astype(bool)
    out["n_imputed"] = df["n_imputed"].astype(int)
    out = out.reset_index().rename(columns={"index": "ts"})
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Columns usable as model inputs (everything except ts, targets and imputation bookkeeping)."""
    skip = {"ts", "was_imputed", "n_imputed"}
    return [c for c in df.columns if c not in skip and not c.startswith("target_")]


def target_columns() -> list[str]:
    return [f"target_{t}" for t in config.TARGETS]
