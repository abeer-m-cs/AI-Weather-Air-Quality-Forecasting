"""Open-Meteo client (free, no API key): the primary source for every metric.

Final data approach (agreed with the mentor; note it in the report):
  * temperature, precipitation (mm), humidity, wind speed, wind direction
        -> Historical Weather API  /v1/archive  (ERA5 reanalysis, ~5 days behind real time)
  * UV index and precipitation probability
        -> Historical Weather API if it returns them; it usually does not (they are empty), so they are taken
           from the Historical Forecast API. The check is done automatically on every backfill.
  * the last ~6 days (not yet in ERA5) and the hourly job
        -> Historical Forecast API (same source as the fallback above), with the Forecast API's `past_days`
           as a second fallback if the Historical Forecast API has nothing for the newest hours
  * AQI -> Air Quality API, field `us_aqi` (plus the pollutants), for history and for the hourly job
Verified in the docs (Dec 2026): archive = ERA5, 5 days delay; Historical Forecast API from 2022, same
parameters as the Forecast API on host historical-forecast-api.open-meteo.com; `wind_speed_unit=ms` and
`timezone=GMT` (times are UTC) are supported; Air Quality API gives us_aqi, pm2_5, pm10, ... .
Terms: free for NON-COMMERCIAL use (< 10,000 calls/day), CC BY 4.0, and air quality data must also credit
CAMS (Copernicus Atmosphere Monitoring Service). See https://open-meteo.com/en/terms
"""
from __future__ import annotations

import pandas as pd
import requests

from src import config
from src.ingest.http import get_json

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

ARCHIVE_DELAY_DAYS = 6          # ERA5 is ~5 days behind; one extra day of safety
MAX_PAST_DAYS = 92
CORE_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "wind_direction_10m"]
EXTRA_VARS = ["uv_index", "precipitation_probability"]          # often empty in the archive
ALL_VARS = CORE_VARS + EXTRA_VARS
WEATHER_RENAME = {"temperature_2m": "temp_c", "relative_humidity_2m": "humidity", "precipitation": "precip_mm",
                  "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_dir", "uv_index": "uv_index",
                  "precipitation_probability": "precip_prob"}
AQ_RENAME = {"us_aqi": "aqi", "pm2_5": "pm2_5", "pm10": "pm10", "carbon_monoxide": "co",
             "nitrogen_dioxide": "no2", "sulphur_dioxide": "so2", "ozone": "o3"}
SRC_ARCHIVE, SRC_HF, SRC_FORECAST, SRC_AQ = (
    "open-meteo-archive", "open-meteo-historical-forecast", "open-meteo-forecast", "open-meteo-air-quality")
ATTRIBUTION = "Weather and air quality data by Open-Meteo.com (CC BY 4.0); air quality from CAMS (Copernicus)"
MIN_EXTRA_COVERAGE = 0.9


def _now_hour() -> pd.Timestamp:
    return pd.Timestamp.now("UTC").tz_localize(None).floor("h")


def _weather_params(variables, **extra) -> dict:
    return {"latitude": config.LAT, "longitude": config.LON, "hourly": ",".join(variables), "timezone": "GMT",
            "wind_speed_unit": "ms", "temperature_unit": "celsius", "precipitation_unit": "mm", **extra}


def _aq_params(**extra) -> dict:
    return {"latitude": config.LAT, "longitude": config.LON, "hourly": ",".join(AQ_RENAME), "timezone": "GMT", **extra}


def _to_frame(payload: dict, rename: dict) -> pd.DataFrame:
    h = payload["hourly"]
    df = pd.DataFrame({"ts": pd.to_datetime(h["time"])})
    for var, name in rename.items():
        df[name] = pd.to_numeric(pd.Series(h.get(var, [None] * len(df))), errors="coerce")
    return df


def _chunks(start, end, days: int = 365):
    """Yield (first_day, last_day) pairs of at most `days` days, so no request is huge."""
    cur, end = pd.Timestamp(start).floor("D"), pd.Timestamp(end).floor("D")
    while cur <= end:
        nxt = min(cur + pd.Timedelta(days=days - 1), end)
        yield cur, nxt
        cur = nxt + pd.Timedelta(days=1)


def _dates(s, e) -> dict:
    return {"start_date": s.strftime("%Y-%m-%d"), "end_date": e.strftime("%Y-%m-%d")}


# ----------------------------------------------------------------------------------------- weather
def fetch_archive(start, end) -> pd.DataFrame:
    """Historical Weather API. Asks for UV and precipitation probability too; if the endpoint rejects them
    (HTTP 400) it is asked again for the five core variables only."""
    frames = []
    for s, e in _chunks(start, end):
        try:
            payload = get_json(ARCHIVE_URL, _weather_params(ALL_VARS, **_dates(s, e)))
        except requests.HTTPError as err:
            if err.response is None or err.response.status_code != 400:
                raise
            payload = get_json(ARCHIVE_URL, _weather_params(CORE_VARS, **_dates(s, e)))
        frames.append(_to_frame(payload, WEATHER_RENAME))
    return pd.concat(frames, ignore_index=True)


def fetch_historical_forecast(start, end, variables=ALL_VARS) -> pd.DataFrame:
    """Historical Forecast API (archived forecasts, 2022 onward)."""
    frames = [_to_frame(get_json(HISTORICAL_FORECAST_URL, _weather_params(variables, **_dates(s, e))), WEATHER_RENAME)
              for s, e in _chunks(start, end)]
    return pd.concat(frames, ignore_index=True)


def fetch_forecast_recent(start, end) -> pd.DataFrame:
    """Forecast API with `past_days` (<= 92): the same archived model data, as a last fallback."""
    days = min(MAX_PAST_DAYS, max(0, (_now_hour().floor("D") - pd.Timestamp(start).floor("D")).days))
    payload = get_json(FORECAST_URL, _weather_params(ALL_VARS, past_days=days, forecast_days=1))
    return _to_frame(payload, WEATHER_RENAME)


def _recent_weather(start, end) -> tuple[pd.DataFrame, str]:
    """Newest hours: Historical Forecast API first, Forecast API `past_days` if that has nothing."""
    try:
        df = fetch_historical_forecast(start, end)
        df = df[(df.ts >= pd.Timestamp(start)) & (df.ts <= pd.Timestamp(end))]
        if df["temp_c"].notna().any():
            return df, SRC_HF
    except Exception:  # noqa: BLE001  (e.g. 400 for dates the archive does not have yet)
        pass
    df = fetch_forecast_recent(start, end)
    return df[(df.ts >= pd.Timestamp(start)) & (df.ts <= pd.Timestamp(end))], SRC_FORECAST


def fetch_weather_history(start, end) -> pd.DataFrame:
    """Hourly weather for [start, end] with `source_weather` and `source_uv_pp` columns (see module doc)."""
    start, end = pd.Timestamp(start).floor("h"), min(pd.Timestamp(end).floor("h"), _now_hour())
    archive_last = _now_hour().floor("D") - pd.Timedelta(days=ARCHIVE_DELAY_DAYS)
    parts = []
    if start.floor("D") <= archive_last:
        a = fetch_archive(start, min(archive_last, end))
        a["source_weather"] = SRC_ARCHIVE
        if a[["uv_index", "precip_prob"]].notna().mean().min() >= MIN_EXTRA_COVERAGE:
            a["source_uv_pp"] = SRC_ARCHIVE
        else:  # empty in the archive -> take both from the Historical Forecast API
            x = fetch_historical_forecast(a.ts.min(), a.ts.max(), EXTRA_VARS)[["ts", "uv_index", "precip_prob"]]
            a = a.drop(columns=["uv_index", "precip_prob"]).merge(x, on="ts", how="left")
            a["source_uv_pp"] = SRC_HF
        parts.append(a)
    recent_start = max(start, archive_last + pd.Timedelta(days=1))
    if recent_start <= end:
        r, src = _recent_weather(recent_start, end)
        r["source_weather"], r["source_uv_pp"] = src, src
        parts.append(r)
    df = pd.concat(parts, ignore_index=True).drop_duplicates("ts", keep="last").sort_values("ts")
    return df[(df.ts >= start) & (df.ts <= end)].reset_index(drop=True)


def fetch_current_weather(ts=None) -> dict:
    """Hourly job: same source as the history's UV / precipitation probability (Historical Forecast API)."""
    ts = pd.Timestamp(ts if ts is not None else _now_hour()).floor("h")
    df, src = _recent_weather(ts.floor("D") - pd.Timedelta(days=1), ts)
    row = df[df.ts == ts]
    if row.empty:
        raise RuntimeError(f"Open-Meteo returned no weather row for {ts}")
    return {**row.iloc[0].to_dict(), "source_weather": src, "source_uv_pp": src}


# -------------------------------------------------------------------------------------- air quality
def fetch_air_quality_history(start, end) -> pd.DataFrame:
    """us_aqi + pollutants (ug/m3) from the Air Quality API, one year per request."""
    start, end = pd.Timestamp(start).floor("h"), min(pd.Timestamp(end).floor("h"), _now_hour())
    frames = [_to_frame(get_json(AIR_QUALITY_URL, _aq_params(**_dates(s, e))), AQ_RENAME) for s, e in _chunks(start, end)]
    df = pd.concat(frames, ignore_index=True).drop_duplicates("ts", keep="last")
    df["source_aqi"] = SRC_AQ
    return df[(df.ts >= start) & (df.ts <= end)].reset_index(drop=True)


def fetch_current_air_quality(ts=None) -> dict:
    ts = pd.Timestamp(ts if ts is not None else _now_hour()).floor("h")
    df = _to_frame(get_json(AIR_QUALITY_URL, _aq_params(past_days=1, forecast_days=1)), AQ_RENAME)
    row = df[df.ts == ts]
    if row.empty:
        raise RuntimeError(f"Open-Meteo returned no air-quality row for {ts}")
    return {**row.iloc[0].to_dict(), "source_aqi": SRC_AQ}
