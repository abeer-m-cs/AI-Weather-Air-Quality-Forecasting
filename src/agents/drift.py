"""Drift Agent: data drift + model drift, per metric.

Data drift  : PSI between the live features (last DRIFT_WINDOW_H hours) and the training features.
              Threshold PSI > PSI_THRESHOLD (0.25 = major shift). A KS-test p-value is logged as extra context.
Model drift : MAE of the first 24h-ahead forecast issued for each recent target time (from the Forecast
              Ledger) vs. the realised value, divided by the champion model's validation MAE.
              Threshold ratio > MODEL_DRIFT_RATIO.
Every check is written to drift_log; a threshold crossing alerts the team and (outside the cooldown)
triggers an extra training run through GitHub's repository_dispatch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.agents.notify import dispatch_training, notify_team
from src.drift_utils import build_reference, ks_pvalue, psi
from src.logging_.logs import log, log_decision
from src.store import get_store
from src.utils import utcnow

DATA_MAP = {"aqi": ["aqi"], "temp_c": ["temp_c"], "precip_mm": ["precip_mm"], "rain_prob": ["is_rain"],
            "humidity": ["humidity"], "uv_index": ["uv_index"], "wind_speed": ["wind_speed"],
            "wind_dir": ["wind_dir_sin", "wind_dir_cos"]}
MODEL_MAP = {"aqi": ["aqi"], "temp_c": ["temp_c"], "precip_mm": ["precip_mm"], "rain_prob": ["rain"],
             "humidity": ["humidity"], "uv_index": ["uv_index"], "wind_speed": ["wind_speed"],
             "wind_dir": ["wind_dir_sin", "wind_dir_cos"]}
OBS_COL = {"aqi": "aqi", "temp_c": "temp_c", "precip_mm": "precip_mm", "rain_prob": "is_rain", "humidity": "humidity",
           "uv_index": "uv_index", "wind_speed": "wind_speed"}


KS_ALPHA = 0.01


def data_drift(feats: pd.DataFrame, ref: pd.DataFrame, now) -> list[dict]:
    """PSI per feature; a drift is only *confirmed* when the KS test agrees (p < 0.01).

    Requiring both cuts false alarms that a short training window would otherwise cause
    (e.g. one unusual week looks different from a small training set by PSI alone)."""
    live = feats[feats["ts"] >= now - pd.Timedelta(hours=config.DRIFT_WINDOW_H)]
    out = []
    if len(live) < config.DRIFT_MIN_SAMPLES:
        return out
    ref = ref.set_index("feature")
    for metric, fcols in DATA_MAP.items():
        best = None
        for f in fcols:
            if f in ref.index and f in live:
                x = live[f].to_numpy(float)
                cand = (psi(ref.loc[f], x), ks_pvalue(ref.loc[f], x), f)
                if best is None or cand[0] > best[0]:
                    best = cand
        if best:
            score, p, f = best
            out.append({"metric": metric, "drift_type": "data", "score": float(score),
                        "threshold": config.PSI_THRESHOLD, "n_samples": len(live),
                        "confirmed": bool(np.isnan(p) or p < KS_ALPHA),
                        "detail": f"feature={f} ks_p={p:.3g}"})
    return out


SEASON_HALF_WIDTH_D = 15
SEASON_MIN_ROWS = 500


def seasonal_reference(feats: pd.DataFrame, now, fallback: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Reference = real (non-imputed) history from the same time of year (+-30 days) in earlier years.

    Comparing one December week with a reference that mixes all seasons would flag normal seasonal change
    as drift every year. If there is not enough same-season history, fall back to the training reference."""
    hist = feats[feats["ts"] < now - pd.Timedelta(hours=config.DRIFT_WINDOW_H)]
    if "was_imputed" in hist:
        hist = hist[~hist["was_imputed"].astype(bool)]
    d = (hist["ts"].dt.dayofyear - pd.Timestamp(now).dayofyear).abs()
    hist = hist[np.minimum(d, 365 - d) <= SEASON_HALF_WIDTH_D]
    if len(hist) < SEASON_MIN_ROWS:
        return fallback, "training-set reference (not enough same-season history)"
    return build_reference(hist), f"same-season history ({len(hist)} real hours, +-{SEASON_HALF_WIDTH_D} days)"


def _sincos(deg):
    r = np.deg2rad(deg)
    return np.sin(r), np.cos(r)


def model_drift(feats: pd.DataFrame, ledger_df: pd.DataFrame, store, now) -> list[dict]:
    if ledger_df.empty:
        return []
    led = ledger_df.copy()
    led["target_time"], led["issued_at"] = pd.to_datetime(led["target_time"]), pd.to_datetime(led["issued_at"])
    led = led[(led.target_time <= now) & (led.target_time > now - pd.Timedelta(hours=config.MODEL_DRIFT_WINDOW_H))]
    led = led.sort_values("issued_at").groupby(["metric", "target_time"], as_index=False).first()
    obs = feats.set_index("ts")
    out = []
    for metric, targets in MODEL_MAP.items():
        sub = led[led.metric == metric].set_index("target_time")
        sub = sub[sub.index.isin(obs.index)]
        if len(sub) < max(config.DRIFT_MIN_SAMPLES // 2, 6):
            continue
        vals = [store.model_metrics(t) for t in targets]
        if any(v is None for v in vals):
            continue
        val_mae = float(np.mean([v["mae"] for v in vals]))
        if metric == "wind_dir":
            fs, fc = _sincos(sub["forecast"].to_numpy(float))
            recent = float(np.mean([np.nanmean(np.abs(fs - obs.loc[sub.index, "wind_dir_sin"])),
                                    np.nanmean(np.abs(fc - obs.loc[sub.index, "wind_dir_cos"]))]))
        else:
            recent = float(np.nanmean(np.abs(sub["forecast"].to_numpy(float) - obs.loc[sub.index, OBS_COL[metric]].to_numpy(float))))
        ratio = recent / max(val_mae, 1e-6)
        out.append({"metric": metric, "drift_type": "model", "score": float(ratio),
                    "threshold": config.MODEL_DRIFT_RATIO, "n_samples": len(sub),
                    "detail": f"recent_mae={recent:.4f} val_mae={val_mae:.4f}"})
    return out


def _is_drift(c: dict) -> bool:
    return c["score"] > c["threshold"] and c.get("confirmed", True)


def drift_node(state: dict) -> dict:
    store, run_id, led = get_store(), state["run_id"], dict(state["ledger"])
    now = pd.Timestamp(state["issued_at"])
    feats, ref = store.read("features"), store.read("training_reference")
    if feats.empty or ref.empty:
        log_decision(run_id, "drift", "skipped", "no features or no training reference yet (train a model first)")
        return {"drift_events": [], "need_training": False}
    feats["ts"] = pd.to_datetime(feats["ts"])
    ref, ref_note = seasonal_reference(feats, now, ref)
    log_decision(run_id, "drift", "reference", ref_note)
    checks = data_drift(feats, ref, now) + model_drift(feats, store.read("forecast_ledger"), store, now)
    drifted = [c for c in checks if _is_drift(c)]

    last = led.get("last_training_trigger")
    cooled = (not last) or (now - pd.Timestamp(last)).total_seconds() >= config.RETRAIN_COOLDOWN_H * 3600
    action = "none"
    if drifted:
        action = "alert_team+trigger_training" if cooled else "alert_team (training on cooldown)"
        summary = "; ".join(f"{d['metric']} {d['drift_type']} drift {d['score']:.2f}>{d['threshold']}" for d in drifted)
        channel = notify_team(f"[{config.CITY} forecast] Drift detected: {summary}")
        log_decision(run_id, "drift", "drift_detected", f"{summary}; team alert via {channel}; action={action}")
    else:
        log_decision(run_id, "drift", "no_drift", f"{len(checks)} checks within thresholds")
    for c in checks:
        is_d = _is_drift(c)
        log("drift_log", run_id=run_id, metric=c["metric"], drift_type=c["drift_type"], score=round(c["score"], 4),
            threshold=c["threshold"], drifted=bool(is_d), n_samples=c["n_samples"], detail=c["detail"],
            action=action if is_d else "none")
    return {"drift_events": drifted, "need_training": bool(drifted and cooled), "ledger": led}


def trigger_training_node(state: dict) -> dict:
    led = dict(state["ledger"])
    reason = "; ".join(f"{d['metric']}:{d['drift_type']}" for d in state.get("drift_events", []))
    result = dispatch_training(reason)
    log_decision(state["run_id"], "drift", "trigger_training", f"{result} ({reason})")
    if result == "dispatched":  # only a real dispatch starts the cooldown
        led["last_training_trigger"] = state["issued_at"]
    return {"ledger": led}
