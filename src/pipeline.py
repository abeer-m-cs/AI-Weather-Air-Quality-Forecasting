"""Feature pipeline: ingest -> fuse -> store raw -> impute -> engineer -> store features.

run_hourly()      one live step (called by GitHub Actions every hour)
backfill(days)    fill history through the same feature code to build training data
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.features.engineer import build_features
from src.features.fuse import fuse_frame, fuse_record
from src.features.impute import impute
from src.ingest import aqicn, demo, openmeteo, openweather
from src.logging_.logs import log_failure
from src.store import get_store
from src.utils import floor_hour, utcnow

FEATURE_WRITE_DAYS = 7  # features older than this are final and are not re-written each hour


def _check_config():
    """Only the location is required: Open-Meteo needs no key. OpenWeather / AQICN are optional cross-checks."""
    if config.DEMO_MODE:
        return
    if not (config.LAT or config.LON):
        raise RuntimeError("Missing configuration: LAT/LON (see .env.example)")


def ingest_live(store=None) -> pd.DataFrame | None:
    """Hourly job. Open-Meteo gives every metric (the same source as the history); OpenWeather and AQICN are
    fetched only if their keys are set and are stored as cross-check columns."""
    store = store or get_store()
    _check_config()
    ts = floor_hour(utcnow())
    om_w = om_aq = ow = aq = None
    if config.DEMO_MODE:
        om_w, om_aq, ow, aq = demo.current(ts)
    else:
        try:
            om_w = openmeteo.fetch_current_weather(ts)
        except Exception as e:  # noqa: BLE001
            log_failure("ingest_openmeteo_weather", type(e).__name__, str(e), fallback_used="imputed_downstream")
        try:
            om_aq = openmeteo.fetch_current_air_quality(ts)
        except Exception as e:  # noqa: BLE001
            log_failure("ingest_openmeteo_air_quality", type(e).__name__, str(e), fallback_used="imputed_downstream")
        if config.OPENWEATHER_API_KEY:
            try:
                ow = openweather.fetch_current()
                for e in ow.pop("_errors", []):
                    log_failure("ingest_openweather", "partial", e, fallback_used="other_half_kept")
            except Exception as e:  # noqa: BLE001
                log_failure("ingest_openweather", type(e).__name__, str(e), fallback_used="cross_check_skipped")
        if config.AQICN_TOKEN:
            try:
                aq = aqicn.fetch_current()
            except Exception as e:  # noqa: BLE001
                log_failure("ingest_aqicn", type(e).__name__, str(e), fallback_used="cross_check_skipped")
    if om_w is None and om_aq is None and ow is None and aq is None:
        return None  # nothing to write; the hour becomes a gap and is imputed downstream
    rec = pd.DataFrame([fuse_record(ts, om_w, om_aq, ow, aq)])
    store.write("raw_observations", rec, wait=True)
    return rec


def rebuild_features(store=None, write_days: int | None = FEATURE_WRITE_DAYS) -> tuple[pd.DataFrame, dict]:
    """Impute the raw history onto an hourly grid up to now and (re)write features."""
    store = store or get_store()
    raw = store.read("raw_observations")
    if raw.empty:
        raise RuntimeError("raw_observations is empty - run the backfill or the live pipeline first")
    raw["ts"] = pd.to_datetime(raw["ts"])
    clean, stats = impute(raw, end=floor_hour(utcnow()))
    feats = build_features(clean)
    out = feats if write_days is None else feats[feats["ts"] >= feats["ts"].max() - pd.Timedelta(days=write_days)]
    store.write("features", out, wait=True)
    return feats, stats


def run_hourly(store=None) -> dict:
    store = store or get_store()
    rec = ingest_live(store)
    feats, stats = rebuild_features(store)
    return {"ingested": rec is not None, "feature_rows": len(feats), "latest": str(feats["ts"].max()),
            "imputed_share": round(stats["imputed_share"], 4)}


def backfill(days: int = 30, store=None) -> dict:
    """Build `days` of history entirely from Open-Meteo: weather from the Historical Weather API, UV and
    precipitation probability from the Historical Forecast API when the archive has them empty, AQI (`us_aqi`)
    from the Air Quality API. Safe to re-run: rows are upserted by timestamp."""
    store = store or get_store()
    _check_config()
    end = floor_hour(utcnow())
    start = end - pd.Timedelta(days=days)
    if config.DEMO_MODE:
        raw = fuse_frame(demo.history(start, end, aqicn_from=end - pd.Timedelta(days=min(days, 5))))
    else:
        weather = openmeteo.fetch_weather_history(start, end)
        aq = openmeteo.fetch_air_quality_history(start, end)
        raw = fuse_frame(weather.merge(aq, on="ts", how="outer"))
    # how complete is each column BEFORE imputation? (a low share means that field is patchy at the source)
    cols = ["temp_c", "humidity", "wind_speed", "wind_dir", "precip_mm", "uv_index", "precip_prob", "pm2_5", "aqi"]
    coverage = (raw[cols].notna().mean() * 100).round(1).to_dict()
    warnings = [f"{c}: only {v}% of hours have real data; the rest will be imputed" for c, v in coverage.items() if v < 90]
    sources = {c: raw[c].value_counts().to_dict() for c in ("source_weather", "source_uv_pp", "source_aqi")}
    store.write("raw_observations", raw, wait=True)
    feats, stats = rebuild_features(store, write_days=None)
    return {"raw_rows": len(store.read("raw_observations")), "feature_rows": len(feats),
            "trainable_rows": int(feats["target_aqi"].notna().sum()), "coverage_pct": coverage,
            "sources_used": sources, "warnings": warnings, "impute": stats}
