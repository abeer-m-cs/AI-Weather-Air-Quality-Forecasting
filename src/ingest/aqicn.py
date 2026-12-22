"""AQICN (World Air Quality Index) client: live air quality from the nearest or a chosen station.

AQICN's iaqi values are sub-indices (already AQI-scaled), not concentrations. History is not available
through the free API, so this source only contributes from the day the pipeline goes live.
"""
from __future__ import annotations

import numpy as np

from src import config
from src.ingest.http import get_json
from src.utils import floor_hour, from_unix, utcnow

MAX_STALE_HOURS = 3  # ignore stations that stopped reporting


def fetch_current() -> dict:
    target = config.AQICN_STATION or f"geo:{config.LAT};{config.LON}"
    payload = get_json(f"https://api.waqi.info/feed/{target}/", {"token": config.AQICN_TOKEN})
    if payload.get("status") != "ok":
        raise RuntimeError(f"AQICN error: {payload.get('data')}")
    d = payload["data"]
    iaqi = d.get("iaqi", {})

    def v(key):
        return float(iaqi[key]["v"]) if key in iaqi else np.nan

    obs_time = from_unix(d["time"]["v"]) if "v" in d.get("time", {}) else floor_hour(utcnow())
    stale = (utcnow() - obs_time.to_pydatetime()).total_seconds() / 3600 > MAX_STALE_HOURS
    aqi = float(d["aqi"]) if str(d.get("aqi", "-")).lstrip("-").replace(".", "").isdigit() else np.nan
    return {
        "ts": floor_hour(utcnow()),
        "aqicn_aqi": np.nan if stale else aqi,
        "aqicn_t": np.nan if stale else v("t"),
        "aqicn_h": np.nan if stale else v("h"),
        "aqicn_w": np.nan if stale else v("w"),
        "aqicn_station": d.get("city", {}).get("name", ""),
        "aqicn_stale": bool(stale),
    }
