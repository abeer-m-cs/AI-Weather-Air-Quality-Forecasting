from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def score(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = ~(np.isnan(y_true) | np.isnan(y_pred))
    if m.sum() < 3:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan, "n": int(m.sum())}
    return {"rmse": float(np.sqrt(mean_squared_error(y_true[m], y_pred[m]))),
            "mae": float(mean_absolute_error(y_true[m], y_pred[m])),
            "r2": float(r2_score(y_true[m], y_pred[m])) if np.var(y_true[m]) > 0 else np.nan, "n": int(m.sum())}


def circular_error_deg(true_deg, pred_deg) -> np.ndarray:
    d = np.abs(np.asarray(true_deg, float) - np.asarray(pred_deg, float)) % 360
    return np.minimum(d, 360 - d)


def sincos_to_deg(sin, cos) -> np.ndarray:
    return np.degrees(np.arctan2(sin, cos)) % 360
