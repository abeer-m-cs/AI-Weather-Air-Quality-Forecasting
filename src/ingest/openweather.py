"""OpenWeather client: FREE endpoints only.

  * Current weather   /data/2.5/weather                     temp, humidity, wind speed/direction, rain 1h
  * Air pollution     /data/2.5/air_pollution (+ /history)  pollutant concentrations in ug/m3
One Call 3.0 is a paid subscription and is NOT used. The free plan has no UV index and no hourly weather
history, so UV and the weather history come from Open-Meteo (src/ingest/openmeteo.py).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import config
from src.ingest.http import get_json
from src.utils import floor_hour, from_unix, to_unix

BASE = "https://api.openweathermap.org/data/2.5"


def _precip_mm(d: dict) -> float:
    total = 0.0
    for key in ("rain", "snow"):
        v = d.get(key)
        if isinstance(v, dict):
            total += float(v.get("1h", 0) or 0)
    return total


def fetch_current_weather() -> dict:
    d = get_json(f"{BASE}/weather", {"lat": config.LAT, "lon": config.LON,
                                     "appid": config.OPENWEATHER_API_KEY, "units": "metric"})
    return {"ts": floor_hour(from_unix(d["dt"])), "temp_c": d["main"]["temp"], "humidity": d["main"]["humidity"],
            "wind_speed": d.get("wind", {}).get("speed", np.nan), "wind_dir": d.get("wind", {}).get("deg", np.nan),
            "precip_mm": _precip_mm(d)}


def _parse_pollution(item: dict) -> dict:
    c = item["components"]
    return {"ts": floor_hour(from_unix(item["dt"])), "pm2_5": c.get("pm2_5", np.nan), "pm10": c.get("pm10", np.nan),
            "o3": c.get("o3", np.nan), "no2": c.get("no2", np.nan), "so2": c.get("so2", np.nan),
            "co": c.get("co", np.nan)}


def fetch_current_pollution() -> dict:
    data = get_json(f"{BASE}/air_pollution", {"lat": config.LAT, "lon": config.LON,
                                              "appid": config.OPENWEATHER_API_KEY})
    return _parse_pollution(data["list"][0])


def fetch_current() -> dict:
    """Current weather + pollutants. A failure of either half is tolerated (the other half is kept)."""
    out: dict = {}
    errors = []
    for fn in (fetch_current_weather, fetch_current_pollution):
        try:
            res = fn()
            ts = res.pop("ts")
            out.setdefault("ts", ts)
            out.update(res)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{fn.__name__}: {e}")
    if "ts" not in out:
        raise RuntimeError("; ".join(errors))
    out["_errors"] = errors
    return out


def fetch_pollution_history(start: pd.Timestamp, end: pd.Timestamp, chunk_days: int = 7) -> pd.DataFrame:
    """Hourly pollutant history (free). One request per chunk of days."""
    rows = []
    cur = pd.Timestamp(start)
    while cur < end:
        nxt = min(cur + pd.Timedelta(days=chunk_days), pd.Timestamp(end))
        data = get_json(f"{BASE}/air_pollution/history",
                        {"lat": config.LAT, "lon": config.LON, "appid": config.OPENWEATHER_API_KEY,
                         "start": to_unix(cur), "end": to_unix(nxt)})
        rows += [_parse_pollution(i) for i in data.get("list", [])]
        cur = nxt
        time.sleep(0.2)
    return pd.DataFrame(rows).drop_duplicates("ts") if rows else pd.DataFrame()
