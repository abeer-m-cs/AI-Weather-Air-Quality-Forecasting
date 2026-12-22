"""Model wrappers with one interface so training, evaluation and the Forecast Agent share code.

    model.predict(feats, origins) -> Series indexed by origin time; the forecast is for origin + 24 h.
`feats` is the features frame indexed by ts (it must contain enough history before each origin).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config

H = config.HORIZON_H
SARIMAX_HISTORY = 24 * 7
SARIMAX_FIT_ROWS = 24 * 365  # fit on the latest year: keeps training fast with multi-year data


class BaseModel:
    family = "base"
    name = "base"

    def __init__(self, target: str):
        self.target = target
        self.kind = config.TARGETS[target]["kind"]
        self.base = config.TARGETS[target]["base"]

    def _predict(self, feats, origins) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def predict(self, feats: pd.DataFrame, origins: pd.Index) -> pd.Series:
        p = np.asarray(self._predict(feats, origins), dtype=float)
        lo, hi = config.PRED_BOUNDS.get(self.target, (None, None))
        p = np.clip(p, lo if lo is not None else -np.inf, hi if hi is not None else np.inf)
        return pd.Series(p, index=origins)

    def meta(self) -> dict:
        return {"class": type(self).__name__, "target": self.target, "name": self.name, "family": self.family}

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps(self.meta()))


class NaiveModel(BaseModel):
    """Baseline: the forecast for time T is the value 24 h before T, i.e. today's observed value."""
    family, name = "baseline", "naive_24h"

    def fit(self, train, feats):
        return self

    def _predict(self, feats, origins):
        return feats.loc[origins, self.base].to_numpy(float)

    @classmethod
    def load(cls, d, meta):
        return cls(meta["target"])


class SklearnModel(BaseModel):
    family = "classical_ml"

    def __init__(self, target: str, algo: str, cols: list[str] | None = None):
        super().__init__(target)
        self.algo, self.cols = algo, cols
        self.name = {"ridge": "ridge", "logistic": "logistic_regression", "rf": "random_forest"}[algo]
        self.pipe = None

    def _make(self):
        clf = self.kind == "clf"
        if self.algo == "ridge":
            est = LogisticRegression(C=0.5, max_iter=1000) if clf else Ridge(alpha=10.0)
            return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", est)])
        est = (RandomForestClassifier if clf else RandomForestRegressor)(
            n_estimators=200, min_samples_leaf=3, max_features=0.4, max_samples=0.5, n_jobs=-1, random_state=42)
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("m", est)])

    def fit(self, train, feats):
        y = train[f"target_{self.target}"]
        self.pipe = self._make().fit(train[self.cols], y.astype(int) if self.kind == "clf" else y)
        return self

    def _predict(self, feats, origins):
        X = feats.loc[origins, self.cols]
        return self.pipe.predict_proba(X)[:, 1] if self.kind == "clf" else self.pipe.predict(X)

    def meta(self):
        return {**super().meta(), "algo": self.algo, "cols": self.cols}

    def save(self, d):
        super().save(d)
        joblib.dump(self.pipe, d / "model.joblib")

    @classmethod
    def load(cls, d, meta):
        m = cls(meta["target"], meta["algo"], meta["cols"])
        m.pipe = joblib.load(d / "model.joblib")
        return m


class SarimaxModel(BaseModel):
    """Seasonal ARIMA (statsmodels) on the target's base series: AR(2) with a 24 h seasonal AR term.

    Fitted once on the latest year of the training window. For every forecast origin the fitted parameters are applied to
    the recent history (last 7 days) and the 24-step-ahead value is taken, so it is evaluated exactly like
    the other models: forecast made at the origin, using only data up to the origin.
    """
    family, name = "statistical", "sarimax"
    ORDER, SEASONAL = (2, 0, 0), (1, 0, 0, 24)

    def __init__(self, target: str, params: list[float] | None = None):
        super().__init__(target)
        self.params = np.asarray(params) if params is not None else None

    def _model(self, y):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        return SARIMAX(y, order=self.ORDER, seasonal_order=self.SEASONAL, trend="c",
                       enforce_stationarity=False, enforce_invertibility=False)

    def fit(self, train, feats):
        y = feats.loc[feats.index <= train.index.max(), self.base].to_numpy(float)[-SARIMAX_FIT_ROWS:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._model(y).fit(disp=False, maxiter=60)
        self.params = np.asarray(res.params)
        return self

    def _predict(self, feats, origins):
        series = feats[self.base]
        out = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for o in origins:
                hist = series.loc[:o].iloc[-SARIMAX_HISTORY:].to_numpy(float)
                if len(hist) < 48 or np.isnan(hist).any():
                    out.append(np.nan)
                    continue
                out.append(float(self._model(hist).smooth(self.params).forecast(H)[-1]))
        return np.array(out)

    def meta(self):
        return {**super().meta(), "params": self.params.tolist()}

    @classmethod
    def load(cls, d, meta):
        return cls(meta["target"], meta["params"])


class LSTMModel(BaseModel):
    family, name = "deep_learning", "lstm"

    def __init__(self, target: str, bundle=None):
        super().__init__(target)
        self.bundle = bundle

    def fit(self, train, feats):  # the shared network is trained once in train.py
        return self

    def _predict(self, feats, origins):
        return self.bundle.predict_all(feats, origins)[self.target].to_numpy()

    def save(self, d):
        super().save(d)
        self.bundle.save(d)

    @classmethod
    def load(cls, d, meta):
        from src.training.lstm import LSTMBundle

        return cls(meta["target"], LSTMBundle.load(d))


_CLASSES = {c.__name__: c for c in (NaiveModel, SklearnModel, SarimaxModel, LSTMModel)}


def load_model(d: Path) -> BaseModel:
    meta = json.loads((Path(d) / "meta.json").read_text())
    return _CLASSES[meta["class"]].load(Path(d), meta)
