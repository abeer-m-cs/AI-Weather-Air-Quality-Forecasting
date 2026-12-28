"""Central configuration. Everything city- or secret-specific comes from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))

# ----- location (set these in .env) -----
CITY = os.getenv("CITY", "YourCity")
LAT = float(os.getenv("LAT", "0"))
LON = float(os.getenv("LON", "0"))
AQICN_STATION = os.getenv("AQICN_STATION", "")  # e.g. "@1234"; empty = nearest station to LAT/LON
TIMEZONE = os.getenv("TIMEZONE", "UTC")  # display only; everything is stored as naive UTC

# ----- secrets (OpenWeather and AQICN are OPTIONAL cross-checks; Open-Meteo needs no key) -----
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
AQICN_TOKEN = os.getenv("AQICN_TOKEN", "")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "llama-3.1-8b-instant")
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")
GITHUB_TOKEN = os.getenv("GH_DISPATCH_TOKEN") or os.getenv("GITHUB_TOKEN", "")
GITHUB_REPOSITORY = os.getenv("GITHUB_REPOSITORY", "")  # "owner/repo", set automatically in Actions

# ----- run mode -----
DEFER_WRITES = os.getenv("DEFER_WRITES", "0") == "1"  # hourly workflow: batch log tables (see src/deferred.py)
DEFER_FLUSH_EVERY_H = int(os.getenv("DEFER_FLUSH_EVERY_H", "6"))
DEMO_MODE = os.getenv("DEMO_MODE", "0") == "1"  # synthetic data, no API keys needed
STORE_BACKEND = os.getenv("STORE_BACKEND") or ("hopsworks" if HOPSWORKS_API_KEY else "local")

# ----- modelling -----
HORIZON_H = 24
VAL_FRACTION = 0.2
SARIMAX_STRIDE = int(os.getenv("SARIMAX_STRIDE", "3"))  # evaluate every n-th validation origin (speed)

# target name -> (base column that is shifted 24h to build the target, kind)
TARGETS: dict[str, dict] = {
    "aqi": {"base": "aqi", "kind": "reg"},
    "temp_c": {"base": "temp_c", "kind": "reg"},
    "humidity": {"base": "humidity", "kind": "reg"},
    "uv_index": {"base": "uv_index", "kind": "reg"},
    "wind_speed": {"base": "wind_speed", "kind": "reg"},
    "precip_mm": {"base": "precip_mm", "kind": "reg"},
    "rain": {"base": "is_rain", "kind": "clf"},  # rain probability = P(precip > 0.1 mm)
    "wind_dir_sin": {"base": "wind_dir_sin", "kind": "reg"},  # wind direction is modelled as
    "wind_dir_cos": {"base": "wind_dir_cos", "kind": "reg"},  # sin/cos so 359 -> 0 deg is not a jump
}
PRED_BOUNDS = {
    "aqi": (0, 500), "humidity": (0, 100), "uv_index": (0, 20), "wind_speed": (0, None),
    "precip_mm": (0, None), "rain": (0, 1), "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1),
}
# the six user-facing metrics, expanded to the eight series shown in the dashboard
LEDGER_METRICS = ["aqi", "temp_c", "precip_mm", "rain_prob", "humidity", "uv_index", "wind_speed", "wind_dir"]
METRIC_LABELS = {
    "aqi": "AQI", "temp_c": "Temperature (°C)", "precip_mm": "Precipitation (mm/h)",
    "rain_prob": "Rain probability", "humidity": "Humidity (%)", "uv_index": "UV index",
    "wind_speed": "Wind speed (m/s)", "wind_dir": "Wind direction (°)",
}

# ----- alert rules: (operator, threshold, level, label, audiences) -----
ALL = ("general", "sensitive", "workers")
ALERT_RULES: dict[str, list[tuple]] = {
    "aqi": [("ge", 101, 1, "Unhealthy for sensitive groups", ("sensitive",)),
            ("ge", 151, 2, "Unhealthy", ALL),
            ("ge", 201, 3, "Very unhealthy", ALL),
            ("ge", 301, 3, "Hazardous", ALL)],
    "temp_c": [("ge", 35, 1, "Hot", ("sensitive", "workers")),
               ("ge", 40, 2, "Extreme heat", ALL),
               ("ge", 45, 3, "Dangerous heat", ALL),
               ("le", 0, 1, "Freezing", ("sensitive", "workers")),
               ("le", -10, 2, "Severe cold", ALL)],
    "precip_mm": [("ge", 2.5, 1, "Moderate rain", ("workers",)),
                  ("ge", 7.6, 2, "Heavy rain", ALL),
                  ("ge", 20, 3, "Intense rainfall, flood risk", ALL)],
    "rain_prob": [("ge", 0.7, 1, "Rain likely", ("general", "workers"))],
    "humidity": [("le", 20, 1, "Very dry air", ("sensitive",)),
                 ("ge", 90, 1, "Very humid", ("sensitive",))],
    "uv_index": [("ge", 3, 1, "Moderate UV", ("sensitive", "workers")),
                 ("ge", 6, 2, "High UV", ALL),
                 ("ge", 8, 2, "Very high UV", ALL),
                 ("ge", 11, 3, "Extreme UV", ALL)],
    "wind_speed": [("ge", 10.8, 1, "Strong breeze", ("workers",)),
                   ("ge", 17.2, 2, "Gale", ALL),
                   ("ge", 24.5, 3, "Storm-force wind", ALL)],
}
HEAT_INDEX_RULES = [(40, 2, "Dangerous heat index", ALL), (54, 3, "Extreme heat index", ALL)]  # deg C
LEVEL_NAMES = {1: "Advisory", 2: "Warning", 3: "Severe"}

# ----- drift -----
PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.25"))  # >0.25 = major shift (common rule of thumb)
MODEL_DRIFT_RATIO = float(os.getenv("MODEL_DRIFT_RATIO", "2.0"))  # recent MAE / validation MAE
DRIFT_WINDOW_H = int(os.getenv("DRIFT_WINDOW_H", "168"))  # live window for data drift
MODEL_DRIFT_WINDOW_H = int(os.getenv("MODEL_DRIFT_WINDOW_H", "48"))
DRIFT_MIN_SAMPLES = int(os.getenv("DRIFT_MIN_SAMPLES", "24"))
RETRAIN_COOLDOWN_H = int(os.getenv("RETRAIN_COOLDOWN_H", "12"))
