import numpy as np
import pandas as pd

from src import pipeline
from src.features.aqi import compute_us_aqi
from src.features.engineer import build_features, feature_columns
from src.features.impute import impute


def test_aqi_breakpoints():
    assert compute_us_aqi(pm2_5=35.4) == 100
    assert compute_us_aqi(pm2_5=0) == 0
    assert compute_us_aqi(pm2_5=9999) == 500
    assert compute_us_aqi(pm2_5=100, o3=200) > compute_us_aqi(pm2_5=100)  # max over pollutants
    assert np.isnan(compute_us_aqi(pm2_5=np.nan))


def _raw(n=200):
    ts = pd.date_range("2025-03-01", periods=n, freq="h")
    h = ts.hour.values
    return pd.DataFrame({"ts": ts, "temp_c": 20 + 5 * np.sin(h / 24 * 2 * np.pi), "humidity": 60.0,
                         "wind_speed": 3.0, "wind_dir": 350.0, "uv_index": np.maximum(0, 8 * np.sin((h - 6) / 12 * np.pi)),
                         "precip_mm": 0.0, "pm2_5": 20.0, "pm10": 40.0, "o3": 50.0, "no2": 20.0, "so2": 5.0, "co": 300.0,
                         "aqi_ow": 70.0, "aqi": 70.0})


def test_impute_strategy_and_flags():
    raw = _raw()
    raw.loc[50:51, "temp_c"] = np.nan        # short gap -> forward fill
    raw.loc[100:106, "temp_c"] = np.nan      # medium gap -> interpolation
    raw.loc[120:160, "humidity"] = np.nan    # long gap -> hour-of-day median
    raw = raw.drop(index=[30, 31])           # missing rows -> reindexed to the hourly grid
    clean, stats = impute(raw)
    assert len(clean) == 200 and clean.index.is_monotonic_increasing
    assert clean[["temp_c", "humidity", "wind_dir_sin"]].notna().all().all()
    assert clean.loc[raw.ts[50], "temp_c"] == raw.temp_c[49]  # ffill
    assert stats["by_method"]["ffill"] >= 2 and stats["by_method"]["interpolate"] >= 7
    assert stats["by_method"]["hour_of_day"] >= 41
    assert clean["was_imputed"].sum() > 0 and clean.loc[raw.ts[50], "was_imputed"]
    assert abs(clean["wind_dir"].iloc[0] - 350) < 1e-6       # circular handling keeps 350 deg, not 175


def test_targets_shifted_24h_and_newest_24_have_none():
    clean, _ = impute(_raw(120))
    f = build_features(clean)
    assert f["target_aqi"].iloc[-24:].isna().all()
    assert f["target_aqi"].iloc[:-24].notna().all()
    assert f["target_temp_c"].iloc[10] == clean["temp_c"].iloc[34]
    assert not any(c.startswith("target_") for c in feature_columns(f))


def test_pipeline_backfill_demo(store):
    r = pipeline.backfill(days=10, store=store)
    assert r["trainable_rows"] > 150
    feats = store.read("features")
    assert feats["ts"].is_unique and feats["ts"].is_monotonic_increasing
