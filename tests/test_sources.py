"""Data-source rules (HTTP is mocked; the live APIs cannot be reached from the test environment)."""
import numpy as np
import pandas as pd
import pytest
import requests

from src.features.fuse import fuse_frame, fuse_record
from src.ingest import openmeteo as om
from src.ingest import openweather


class FakeOpenMeteo:
    """Mimics the four Open-Meteo hosts: returns hourly arrays for the requested variables and dates."""

    def __init__(self, archive_has_extras=False, archive_rejects_extras=False):
        self.calls, self.archive_has_extras, self.archive_rejects_extras = [], archive_has_extras, archive_rejects_extras

    def __call__(self, url, params=None, timeout=20):
        self.calls.append((url, dict(params)))
        now = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
        if "start_date" in params:
            idx = pd.date_range(params["start_date"], pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23), freq="h")
        else:
            idx = pd.date_range(now.floor("D") - pd.Timedelta(days=params.get("past_days", 0)), now.floor("D") + pd.Timedelta(hours=23), freq="h")
        variables = params["hourly"].split(",")
        if url == om.ARCHIVE_URL and self.archive_rejects_extras and "uv_index" in variables:
            resp = requests.Response()
            resp.status_code = 400
            raise requests.HTTPError(response=resp)
        h = {"time": idx.strftime("%Y-%m-%dT%H:%M").tolist()}
        for v in variables:
            empty = url == om.ARCHIVE_URL and v in om.EXTRA_VARS and not self.archive_has_extras
            h[v] = [None] * len(idx) if empty else [float(i % 10) + 1 for i in range(len(idx))]
        return {"hourly": h}


@pytest.fixture()
def fake(monkeypatch):
    f = FakeOpenMeteo()
    monkeypatch.setattr(om, "get_json", f)
    return f


def urls(f):
    return [c[0] for c in f.calls]


def test_archive_params_and_uv_precip_prob_taken_from_historical_forecast_when_empty(fake):
    end = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    df = om.fetch_weather_history(end - pd.Timedelta(days=60), end)
    arch = next(c for c in fake.calls if c[0] == om.ARCHIVE_URL)
    assert arch[1]["timezone"] == "GMT" and arch[1]["wind_speed_unit"] == "ms"
    for v in ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "wind_direction_10m"]:
        assert v in arch[1]["hourly"]
    hf = [c for c in fake.calls if c[0] == om.HISTORICAL_FORECAST_URL]
    assert any(c[1]["hourly"] == "uv_index,precipitation_probability" for c in hf)      # fallback request
    old = df[df.ts < end.floor("D") - pd.Timedelta(days=8)]
    assert (old.source_weather == om.SRC_ARCHIVE).all() and (old.source_uv_pp == om.SRC_HF).all()
    assert old[["uv_index", "precip_prob"]].notna().all().all()
    new = df[df.ts >= end.floor("D") - pd.Timedelta(days=5)]                              # newest days: not in ERA5 yet
    assert (new.source_weather == om.SRC_HF).all() and (new.source_uv_pp == om.SRC_HF).all()
    assert df.ts.is_unique and set(df.columns) >= {"temp_c", "humidity", "precip_mm", "wind_speed", "wind_dir",
                                                   "uv_index", "precip_prob"}


def test_archive_extras_used_when_present(monkeypatch):
    f = FakeOpenMeteo(archive_has_extras=True)
    monkeypatch.setattr(om, "get_json", f)
    end = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    df = om.fetch_weather_history(end - pd.Timedelta(days=30), end - pd.Timedelta(days=10))
    assert (df.source_uv_pp == om.SRC_ARCHIVE).all()
    assert not [c for c in f.calls if c[0] == om.HISTORICAL_FORECAST_URL]


def test_archive_400_falls_back_to_core_variables(monkeypatch):
    f = FakeOpenMeteo(archive_rejects_extras=True)
    monkeypatch.setattr(om, "get_json", f)
    end = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    df = om.fetch_weather_history(end - pd.Timedelta(days=30), end - pd.Timedelta(days=10))
    assert (df.source_uv_pp == om.SRC_HF).all() and df.uv_index.notna().all()


def test_hourly_job_uses_historical_forecast_for_weather_and_air_quality(fake):
    now = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    w = om.fetch_current_weather(now)
    assert urls(fake)[0] == om.HISTORICAL_FORECAST_URL and w["source_uv_pp"] == om.SRC_HF
    assert not pd.isna(w["uv_index"]) and not pd.isna(w["precip_prob"])
    aq = om.fetch_current_air_quality(now)
    assert fake.calls[-1][0] == om.AIR_QUALITY_URL and "us_aqi" in fake.calls[-1][1]["hourly"]
    assert not pd.isna(aq["aqi"]) and not pd.isna(aq["pm2_5"]) and aq["source_aqi"] == om.SRC_AQ


def test_hourly_job_falls_back_to_forecast_api_past_days(monkeypatch):
    real = FakeOpenMeteo()

    def hf_down(url, params=None, timeout=20):
        if url == om.HISTORICAL_FORECAST_URL:
            raise requests.ConnectionError("down")
        return real(url, params)
    monkeypatch.setattr(om, "get_json", hf_down)
    now = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    assert om.fetch_current_weather(now)["source_weather"] == om.SRC_FORECAST


def test_air_quality_history_uses_us_aqi_in_yearly_chunks(fake):
    end = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    df = om.fetch_air_quality_history(end - pd.Timedelta(days=1095), end)
    aq_calls = [c for c in fake.calls if c[0] == om.AIR_QUALITY_URL]
    assert len(aq_calls) >= 3 and all((pd.Timestamp(c[1]["end_date"]) - pd.Timestamp(c[1]["start_date"])).days < 365 for c in aq_calls)
    assert {"aqi", "pm2_5", "pm10", "o3", "no2", "so2", "co"} <= set(df.columns) and df.ts.is_unique


def test_three_year_weather_history_is_chunked(fake):
    end = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    om.fetch_weather_history(end - pd.Timedelta(days=1095), end)
    arch = [c for c in fake.calls if c[0] == om.ARCHIVE_URL]
    assert len(arch) >= 3 and all((pd.Timestamp(c[1]["end_date"]) - pd.Timestamp(c[1]["start_date"])).days < 365 for c in arch)


def test_fuse_record_open_meteo_primary_with_optional_cross_checks():
    ts = pd.Timestamp("2026-12-17 10:00")
    w = {"temp_c": 25.0, "humidity": 40, "wind_speed": 2.0, "wind_dir": 90, "precip_mm": 0.0, "uv_index": 6.5,
         "precip_prob": 30.0, "source_weather": om.SRC_HF, "source_uv_pp": om.SRC_HF}
    a = {"aqi": 88.0, "pm2_5": 20, "pm10": 30, "o3": 50, "no2": 10, "so2": 3, "co": 200, "source_aqi": om.SRC_AQ}
    ow = {"temp_c": 26.0, "humidity": 45, "wind_speed": 2.5, "wind_dir": 95, "precip_mm": 0.1, "pm2_5": 20, "pm10": 30}
    r = fuse_record(ts, w, a, ow, {"aqicn_aqi": 95.0})
    assert r["temp_c"] == 25.0 and r["temp_c_ow"] == 26.0                 # Open-Meteo wins; OpenWeather kept apart
    assert r["aqi"] == 88.0 and r["aqi_aqicn"] == 95.0 and not pd.isna(r["aqi_ow"])
    assert r["uv_index"] == 6.5 and r["precip_prob"] == 30.0 and r["source_uv_pp"] == om.SRC_HF
    bare = fuse_record(ts, w, a)                                          # no keys: still a complete record
    assert bare["temp_c"] == 25.0 and pd.isna(bare["temp_c_ow"]) and pd.isna(bare["aqi_aqicn"])


def test_fuse_computes_aqi_from_pollutants_if_us_aqi_missing():
    r = fuse_record("2026-12-17 10:00", None, {"aqi": np.nan, "pm2_5": 35.4, "source_aqi": om.SRC_AQ})
    assert r["aqi"] == 100 and r["source_aqi"] == "computed-from-open-meteo-pollutants"
    ts = pd.date_range("2026-12-01", periods=3, freq="h")
    out = fuse_frame(pd.DataFrame({"ts": ts, "temp_c": 20.0, "aqi": [50.0, np.nan, 70.0], "pm2_5": 12.0}))
    assert out.aqi.notna().all() and out.source_aqi.iloc[1] == "computed-from-open-meteo-pollutants"


def test_openweather_crosscheck_uses_only_free_endpoints(monkeypatch):
    seen = []

    def fake(url, params=None, timeout=20):
        seen.append(url)
        if url.endswith("/weather"):
            return {"dt": 1766000000, "main": {"temp": 21.5, "humidity": 40}, "wind": {"speed": 2.0, "deg": 90}, "rain": {"1h": 0.4}}
        return {"list": [{"dt": 1766000000, "components": {"pm2_5": 20, "pm10": 30, "o3": 50, "no2": 10, "so2": 3, "co": 200}}]}
    monkeypatch.setattr(openweather, "get_json", fake)
    out = openweather.fetch_current()
    assert out["temp_c"] == 21.5 and "uv_index" not in out
    assert all("onecall" not in u and "/3.0/" not in u for u in seen)
