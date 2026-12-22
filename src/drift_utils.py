"""Population Stability Index (PSI) and training-reference helpers shared by training and the Drift Agent."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

# features monitored for data drift
DRIFT_FEATURES = ["aqi", "temp_c", "humidity", "uv_index", "wind_speed", "precip_mm", "is_rain",
                  "wind_dir_sin", "wind_dir_cos"]
EPS = 1e-4


def build_reference(df: pd.DataFrame, features: list[str] = DRIFT_FEATURES, bins: int = 10) -> pd.DataFrame:
    """Quantile bin edges + expected proportions of each feature in the training data."""
    rows = []
    for f in features:
        if f not in df:
            continue
        x = df[f].dropna().to_numpy(float)
        if len(x) < 20:
            continue
        inner = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
        edges = np.concatenate([[-np.inf], inner, [np.inf]])
        expected = np.histogram(x, bins=edges)[0] / len(x)
        rows.append({"feature": f, "edges": json.dumps([None if np.isinf(e) else float(e) for e in edges]),
                     "expected": json.dumps(expected.tolist()), "n": len(x),
                     "sample": json.dumps(np.random.default_rng(0).choice(x, min(500, len(x)), replace=False).tolist())})
    return pd.DataFrame(rows)


def _edges(s: str) -> np.ndarray:
    v = json.loads(s)  # +-inf are stored as null
    return np.array([-np.inf if (e is None and i == 0) else np.inf if e is None else e for i, e in enumerate(v)],
                    dtype=float)


def psi(ref_row: pd.Series, live: np.ndarray) -> float:
    edges = _edges(ref_row["edges"])
    expected = np.clip(np.array(json.loads(ref_row["expected"])), EPS, None)
    live = live[~np.isnan(live)]
    actual = np.clip(np.histogram(live, bins=edges)[0] / max(len(live), 1), EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def ks_pvalue(ref_row: pd.Series, live: np.ndarray) -> float:
    sample = np.array(json.loads(ref_row["sample"]))
    live = live[~np.isnan(live)]
    return float(stats.ks_2samp(sample, live).pvalue) if len(live) > 5 and len(sample) > 5 else np.nan
