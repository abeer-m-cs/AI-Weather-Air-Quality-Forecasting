"""Forecast Agent: latest features + best registered model per target -> 24 hourly forecasts.

The newest 24 feature rows have no target. Each row at time t yields the forecast for t + 24 h, so the 24
rows together give a forecast for each of the next 24 hours.
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.agents import ledger
from src.logging_.logs import log_decision, log_failure
from src.store import get_store
from src.training import models as M
from src.training.metrics import sincos_to_deg
from src.utils import utcnow

H = config.HORIZON_H
HISTORY_ROWS = 24 * 14


def load_models(store) -> dict[str, tuple[M.BaseModel, int | None]]:
    out = {}
    for target in config.TARGETS:
        loaded = None
        try:
            found = store.load_model_dir(target)
            if found:
                loaded = (M.load_model(found[0]), found[1])
        except Exception as e:  # noqa: BLE001
            log_failure("forecast_agent", type(e).__name__, f"loading model for {target}: {e}", fallback_used="naive_24h")
        out[target] = loaded or (M.NaiveModel(target), None)
    return out


def make_forecast(feats: pd.DataFrame, models: dict, issued_at) -> pd.DataFrame:
    """Long frame: issued_at, target_time, metric, forecast, model_name, model_version."""
    origins = feats.index[-H:]
    wide, names, versions = {}, {}, {}
    for target, (model, version) in models.items():
        try:
            wide[target] = model.predict(feats, origins)
            names[target], versions[target] = model.name, version
        except Exception as e:  # noqa: BLE001
            log_failure("forecast_agent", type(e).__name__, f"{target}/{model.name}: {e}", fallback_used="naive_24h")
            naive = M.NaiveModel(target)
            wide[target], names[target], versions[target] = naive.predict(feats, origins), "naive_24h", None
    w = pd.DataFrame(wide)
    w["wind_dir"] = sincos_to_deg(w["wind_dir_sin"], w["wind_dir_cos"])
    mapping = {"aqi": "aqi", "temp_c": "temp_c", "precip_mm": "precip_mm", "rain_prob": "rain", "humidity": "humidity",
               "uv_index": "uv_index", "wind_speed": "wind_speed", "wind_dir": "wind_dir"}
    rows = []
    for metric, col in mapping.items():
        src_targets = ["wind_dir_sin", "wind_dir_cos"] if metric == "wind_dir" else [col]
        model_name = "+".join(names[t] for t in src_targets)
        version = versions[src_targets[0]]
        for origin, val in w[col].items():
            rows.append({"issued_at": pd.Timestamp(issued_at).floor("s"), "target_time": origin + pd.Timedelta(hours=H),
                         "metric": metric, "forecast": float(val), "model_name": model_name,
                         "model_version": -1 if version is None else int(version)})
    return pd.DataFrame(rows)


def forecast_node(state: dict) -> dict:
    store, run_id = get_store(), state["run_id"]
    feats = store.read("features")
    if feats.empty:
        raise RuntimeError("no features available - run the feature pipeline first")
    feats["ts"] = pd.to_datetime(feats["ts"])
    feats = feats.sort_values("ts").set_index("ts").iloc[-HISTORY_ROWS:]
    age_h = (utcnow() - feats.index[-1].to_pydatetime()).total_seconds() / 3600
    if age_h > 6:
        log_decision(run_id, "forecast", "stale_features", f"latest feature row is {age_h:.1f} h old")
    models = load_models(store)
    issued_at = pd.Timestamp(state["issued_at"])
    fc = make_forecast(feats, models, issued_at)
    store.write("forecasts", fc, wait=False)
    ledger.log_forecasts(store, fc)
    versions = {t: v for t, (_, v) in models.items()}
    log_decision(run_id, "forecast", "forecast_issued",
                 f"{len(fc)} rows; models={ {t: m.name for t, (m, _) in models.items()} }")
    out = fc.copy()
    for c in ("issued_at", "target_time"):
        out[c] = out[c].astype(str)
    return {"forecasts": out.to_dict("records"), "model_versions": versions}
