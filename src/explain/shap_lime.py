"""Explainability: SHAP (global importance) and LIME (single-prediction explanation).

Both explain the Random Forest, which is always trained for every target, so an explanation exists
even when a different model family wins the validation comparison.
"""
from __future__ import annotations

import uuid

import numpy as np
import pandas as pd

from src.utils import utcnow


def _shap_matrix(estimator, X: np.ndarray, kind: str) -> np.ndarray:
    import shap

    sv = shap.TreeExplainer(estimator).shap_values(X)
    if isinstance(sv, list):  # older shap: one array per class
        sv = sv[1] if kind == "clf" else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:  # newer shap: (n, features, classes)
        sv = sv[:, :, 1] if kind == "clf" else sv[:, :, 0]
    return sv


def explain_random_forest(rf_model, feats: pd.DataFrame, train_idx: pd.Index, val_idx: pd.Index,
                          top_k: int = 15, max_rows: int = 300) -> pd.DataFrame:
    """Return rows for the explanations feature group: SHAP global importance + LIME for the latest row."""
    from lime.lime_tabular import LimeTabularExplainer

    cols, target, kind = rf_model.cols, rf_model.target, rf_model.kind
    imp, est = rf_model.pipe[:-1], rf_model.pipe[-1]
    Xval = imp.transform(feats.loc[val_idx, cols])
    sample = Xval[np.linspace(0, len(Xval) - 1, min(max_rows, len(Xval))).astype(int)]
    now, rows = utcnow(), []

    sv = _shap_matrix(est, sample, kind)
    mean_abs = np.abs(sv).mean(axis=0)
    for i in np.argsort(mean_abs)[::-1][:top_k]:
        rows.append({"expl_id": uuid.uuid4().hex, "trained_at": now, "target": target, "method": "shap",
                     "feature": cols[i], "value": float(mean_abs[i]), "row_ts": pd.NaT})

    Xtr = imp.transform(feats.loc[train_idx, cols])
    lime = LimeTabularExplainer(Xtr, feature_names=cols, mode="classification" if kind == "clf" else "regression",
                                discretize_continuous=True, random_state=0)
    fn = est.predict_proba if kind == "clf" else est.predict
    exp = lime.explain_instance(Xval[-1], fn, num_features=10, labels=(1,) if kind == "clf" else (1,))
    pairs = exp.as_list(label=1) if kind == "clf" else exp.as_list()
    for feat_desc, weight in pairs:
        rows.append({"expl_id": uuid.uuid4().hex, "trained_at": now, "target": target, "method": "lime",
                     "feature": feat_desc, "value": float(weight), "row_ts": val_idx[-1]})
    return pd.DataFrame(rows)
