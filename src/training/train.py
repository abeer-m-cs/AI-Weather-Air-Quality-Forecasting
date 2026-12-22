"""Training pipeline.

  1. read features + targets from the Feature Store
  2. time-based split (last 20% = validation; the 24 rows before it are purged so no target overlaps)
  3. train every model family per target and compare them with the naive 24h baseline (RMSE, MAE, R2)
  4. register the best model per target ONLY if it beats the current registry model on validation RMSE
  5. save drift reference distributions and SHAP/LIME explanations
Run daily and whenever the Drift Agent requests it.
"""
from __future__ import annotations

import uuid

import numpy as np
import pandas as pd

from src import config
from src.drift_utils import build_reference
from src.features.engineer import feature_columns
from src.logging_.logs import log_decision, log_failure
from src.store import get_store, temp_dir
from src.training import models as M
from src.training.metrics import circular_error_deg, score, sincos_to_deg
from src.utils import utcnow

H = config.HORIZON_H
MIN_TRAIN_ROWS = 24 * 7
MAX_EVAL_ORIGINS = 600


def load_frame(store) -> pd.DataFrame:
    df = store.read("features")
    if df.empty:
        raise RuntimeError("features feature group is empty - run the backfill first")
    df["ts"] = pd.to_datetime(df["ts"])
    return df.sort_values("ts").set_index("ts")


def real_data_mask(feats: pd.DataFrame) -> pd.Series:
    """True for rows whose last 24 h of inputs AND whose target hour (t + 24 h) are real observations.

    Imputed hours are kept in the Feature Store (the forecast agent needs a gap-free series), but the models
    never train or validate on them: e.g. precipitation probability does not exist for Karachi before April 2024,
    and filling 4 months of it with a typical-day value would teach the models made-up numbers."""
    real = (~feats["was_imputed"].astype(bool)).astype(int)
    window_real = real.rolling(24, min_periods=24).min().fillna(0).astype(bool)   # inputs: last 24 h all real
    target_real = real.shift(-H, fill_value=0).astype(bool)                       # target hour is real
    return window_real & target_real


def split(feats: pd.DataFrame, val_fraction: float = config.VAL_FRACTION):
    """Time-based split on rows that have a target and use only real (non-imputed) data. Returns (train, val)."""
    labelled = feats[feats[[f"target_{t}" for t in config.TARGETS]].notna().all(axis=1)]
    labelled = labelled.dropna(subset=["aqi_lag24"])  # warm-up rows without 24h lags
    labelled = labelled[real_data_mask(feats).reindex(labelled.index).fillna(False)]
    n = len(labelled)
    cut = int(n * (1 - val_fraction))
    train, val = labelled.iloc[:max(cut - H, 0)], labelled.iloc[cut:]  # purge H rows to avoid target overlap
    return train, val


def run_training(reason: str = "scheduled", store=None, lstm_epochs: int = 40, explain: bool = True) -> dict:
    store = store or get_store()
    run_id, trained_at = uuid.uuid4().hex[:12], utcnow()
    feats = load_frame(store)
    cols = feature_columns(feats)
    train, val = split(feats)
    if len(train) < MIN_TRAIN_ROWS or len(val) < 24:
        raise RuntimeError(f"not enough labelled data (train={len(train)}, val={len(val)}); run a longer backfill")
    stride = max(config.SARIMAX_STRIDE, len(val) // MAX_EVAL_ORIGINS)  # multi-year data: cap scored origins
    eval_idx = val.index[::stride]  # same origins for every model, so scores are comparable
    n_labelled = int(feats[[f"target_{t}" for t in config.TARGETS]].notna().all(axis=1).sum())
    excluded = n_labelled - len(train) - len(val)
    print(f"training rows: train={len(train)} ({train.index.min():%Y-%m-%d} to {train.index.max():%Y-%m-%d}), "
          f"validation={len(val)} ({val.index.min():%Y-%m-%d} to {val.index.max():%Y-%m-%d}); "
          f"{excluded} rows left out because they involve imputed (not real) hours")
    log_decision(run_id, "training", "start", f"reason={reason} train={len(train)} val={len(val)} eval={len(eval_idx)} "
                 f"excluded_imputed_or_purged={excluded}")

    # deep learning: one shared network, trained once
    bundle = None
    try:
        from src.training.lstm import LSTMBundle

        bundle = LSTMBundle(list(config.TARGETS), epochs=lstm_epochs).fit(feats, train.index)
    except Exception as e:  # noqa: BLE001
        log_failure("training_lstm", type(e).__name__, str(e), fallback_used="lstm_skipped")

    rows, preds, fitted = [], {}, {}
    for target, spec in config.TARGETS.items():
        y_true = val.loc[eval_idx, f"target_{target}"]
        candidates: list[M.BaseModel] = [M.NaiveModel(target), M.SarimaxModel(target),
                                         M.SklearnModel(target, "ridge", cols), M.SklearnModel(target, "rf", cols)]
        if bundle is not None:
            candidates.append(M.LSTMModel(target, bundle))
        for m in candidates:
            try:
                m.fit(train, feats)
                p = m.predict(feats, eval_idx)
            except Exception as e:  # noqa: BLE001
                log_failure(f"training_{m.name}", type(e).__name__, f"{target}: {e}", fallback_used="model_skipped")
                continue
            preds[(target, m.name)], fitted[(target, m.name)] = p, m
            rows.append({"run_id": run_id, "trained_at": trained_at, "target": target, "model": m.name,
                         "family": m.family, **score(y_true, p), "reason": reason})

    metrics = pd.DataFrame(rows)
    registered = {}
    for target in config.TARGETS:
        sub = metrics[(metrics.target == target) & (metrics.model != "naive_24h")].dropna(subset=["rmse"])
        base = metrics[(metrics.target == target) & (metrics.model == "naive_24h")]
        base_rmse = float(base.rmse.iloc[0]) if len(base) else np.nan
        metrics.loc[metrics.target == target, "baseline_rmse"] = base_rmse
        if sub.empty:
            continue
        champ = sub.loc[sub.rmse.idxmin()]
        model = fitted[(target, champ.model)]
        current = store.model_metrics(target)
        better = current is None or champ.rmse < float(current["rmse"]) - 1e-9
        version = None
        if better:
            d = temp_dir()
            model.save(d)
            version = store.save_model(target, d, {"rmse": champ.rmse, "mae": champ.mae, "r2": champ.r2 if pd.notna(champ.r2) else 0.0},
                                       f"{champ.model} trained {trained_at:%Y-%m-%d %H:%M} ({reason})")
        registered[target] = {"champion": champ.model, "rmse": champ.rmse, "baseline_rmse": base_rmse,
                              "registered": better, "version": version,
                              "previous_rmse": None if current is None else float(current["rmse"])}
        metrics.loc[(metrics.target == target) & (metrics.model == champ.model), "is_champion"] = True
        metrics.loc[(metrics.target == target) & (metrics.model == champ.model), "registered"] = better
        log_decision(run_id, "training", "registered" if better else "kept_current",
                     f"{target}: {champ.model} rmse={champ.rmse:.4f} vs current="
                     f"{'none' if current is None else round(float(current['rmse']), 4)} baseline={base_rmse:.4f}")

    # wind direction in degrees, from the champion sin/cos models (circular error)
    try:
        s_m, c_m = registered["wind_dir_sin"]["champion"], registered["wind_dir_cos"]["champion"]
        true_deg = sincos_to_deg(val.loc[eval_idx, "target_wind_dir_sin"], val.loc[eval_idx, "target_wind_dir_cos"])
        pred_deg = sincos_to_deg(preds[("wind_dir_sin", s_m)], preds[("wind_dir_cos", c_m)])
        naive_deg = sincos_to_deg(preds[("wind_dir_sin", "naive_24h")], preds[("wind_dir_cos", "naive_24h")])
        e, eb = circular_error_deg(true_deg, pred_deg), circular_error_deg(true_deg, naive_deg)
        for name, err in [("sincos_champions", e), ("naive_24h", eb)]:
            rows_extra = {"run_id": run_id, "trained_at": trained_at, "target": "wind_dir", "model": name,
                          "family": "circular", "rmse": float(np.sqrt(np.nanmean(err ** 2))),
                          "mae": float(np.nanmean(err)), "r2": np.nan, "n": int(np.isfinite(err).sum()),
                          "reason": reason, "baseline_rmse": float(np.sqrt(np.nanmean(eb ** 2))),
                          "is_champion": name != "naive_24h", "registered": False}
            metrics = pd.concat([metrics, pd.DataFrame([rows_extra])], ignore_index=True)
    except Exception as e:  # noqa: BLE001
        log_failure("training_wind_dir", type(e).__name__, str(e))

    metrics["metric_id"] = [uuid.uuid4().hex for _ in range(len(metrics))]
    metrics["is_champion"] = metrics.get("is_champion", False)
    metrics["is_champion"] = metrics["is_champion"].fillna(False).astype(bool)
    metrics["registered"] = metrics.get("registered", False)
    metrics["registered"] = metrics["registered"].fillna(False).astype(bool)
    store.write("model_metrics", metrics, wait=False)
    store.write("training_reference", build_reference(train).assign(trained_at=trained_at), wait=False)

    if explain:
        try:
            from src.explain.shap_lime import explain_random_forest

            expl = [explain_random_forest(fitted[(t, "random_forest")], feats, train.index, val.index)
                    for t in config.TARGETS if (t, "random_forest") in fitted]
            if expl:
                store.write("explanations", pd.concat(expl, ignore_index=True), wait=False)
        except Exception as e:  # noqa: BLE001
            log_failure("training_explain", type(e).__name__, str(e), fallback_used="no_explanations")
    log_decision(run_id, "training", "done", f"registered={[t for t, r in registered.items() if r['registered']]}")
    return {"run_id": run_id, "metrics": metrics, "registered": registered,
            "rows": {"train": len(train), "validation": len(val), "excluded": excluded}}
