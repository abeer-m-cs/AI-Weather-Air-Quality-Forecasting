"""EDA helpers shared by the notebook and the dashboard. All functions are pure pandas/numpy."""
from __future__ import annotations

import numpy as np
import pandas as pd

EDA_METRICS = {"AQI": "aqi", "Temperature (°C)": "temp_c", "Precipitation (mm/h)": "precip_mm",
               "Rain occurrence (0/1)": "is_rain", "Humidity (%)": "humidity", "UV index": "uv_index",
               "Wind speed (m/s)": "wind_speed", "Wind direction (°)": "wind_dir"}


def with_wind_dir(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "wind_dir" not in out and {"wind_dir_sin", "wind_dir_cos"} <= set(out):
        out["wind_dir"] = np.degrees(np.arctan2(out["wind_dir_sin"], out["wind_dir_cos"])) % 360
    return out


def summary(df: pd.DataFrame, col: str, raw: pd.DataFrame | None = None) -> pd.Series:
    s = df[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    res = {"count": len(s), "mean": s.mean(), "std": s.std(), "min": s.min(), "p25": q1, "median": s.median(),
           "p75": q3, "p95": s.quantile(0.95), "max": s.max(), "skew": s.skew(), "kurtosis": s.kurt(),
           "outliers_iqr": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())}
    if "was_imputed" in df:
        res["imputed_share_%"] = 100 * df["was_imputed"].mean()
    if raw is not None and col in raw:
        res["raw_missing_%"] = 100 * raw[col].isna().mean()
    return pd.Series(res)


def hourly_profile(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(df["ts"].dt.hour)[col]
    return pd.DataFrame({"mean": g.mean(), "std": g.std()}).rename_axis("hour").reset_index()


def acf(series: pd.Series, nlags: int = 48) -> np.ndarray:
    x = series.dropna().to_numpy(float)
    x = x - x.mean()
    denom = (x ** 2).sum()
    return np.array([1.0] + [(x[:-k] * x[k:]).sum() / denom if denom else 0.0 for k in range(1, nlags + 1)])


def adf_pvalue(series: pd.Series) -> float:
    try:
        from statsmodels.tsa.stattools import adfuller

        return float(adfuller(series.dropna().to_numpy(float), maxlag=24, autolag=None, result_object=False)[1])
    except Exception:  # noqa: BLE001
        return float("nan")


def correlation(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in EDA_METRICS.values() if c in df and c != "wind_dir"]
    return df[cols].corr()
