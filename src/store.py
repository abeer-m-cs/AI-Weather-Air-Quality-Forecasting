"""Storage layer.

Two interchangeable backends behind one interface:
  * HopsworksStore: Feature Store + Model Registry (production)
  * LocalStore:     parquet files + folders under data/ (development, tests, demo mode)

Pick with STORE_BACKEND=hopsworks|local (default: hopsworks if HOPSWORKS_API_KEY is set).
All timestamps are naive UTC.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from src import config, deferred

# name -> (primary key, event time, description)
FG_VERSION = 3  # bump when a table's column types change (Hopsworks fixes them at the first insert)

FEATURE_GROUPS: dict[str, tuple[list[str], str | None, str]] = {
    "raw_observations": (["ts"], "ts", "Fused raw hourly weather and pollutant observations"),
    "features": (["ts"], "ts", "Engineered features plus 24h-ahead targets (targets empty for newest 24h)"),
    "forecasts": (["target_time", "metric"], "issued_at", "Latest 24h forecast per target time and metric"),
    "forecast_ledger": (["forecast_id"], "issued_at", "Forecast Ledger: every forecast ever issued"),
    "agent_state": (["state_id"], "saved_at", "Forecast Ledger state shared between agent runs"),
    "alerts": (["alert_id"], "issued_at", "Alerts written by the Alert Agent"),
    "reports": (["report_id"], "issued_at", "News-style weather reports"),
    "agent_call_log": (["call_id"], "ts", "Every LLM call: prompt, response, latency, status"),
    "failure_log": (["failure_id"], "ts", "Failed LLM calls and other agent/pipeline failures"),
    "drift_log": (["drift_id"], "ts", "Every drift check and the action taken"),
    "agent_decisions": (["decision_id"], "ts", "Every agent decision"),
    "model_metrics": (["metric_id"], "trained_at", "Validation metrics for every model of every training run"),
    "explanations": (["expl_id"], "trained_at", "SHAP and LIME explanations"),
    "training_reference": (["feature"], "trained_at", "Training-set feature distributions used for data drift"),
}


class LocalStore:
    backend = "local"

    def flush_deferred(self, force: bool = False) -> dict:
        return {}

    def __init__(self, root: Path | None = None):
        self.root = Path(root or config.DATA_DIR)
        (self.root / "feature_store").mkdir(parents=True, exist_ok=True)
        (self.root / "model_registry").mkdir(parents=True, exist_ok=True)

    # ---- feature groups ----
    def _path(self, name: str) -> Path:
        return self.root / "feature_store" / f"{name}.parquet"

    def read(self, name: str) -> pd.DataFrame:
        p = self._path(name)
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()

    def write(self, name: str, df: pd.DataFrame, wait: bool = True) -> None:
        if df is None or df.empty:
            return
        pk, et, _ = FEATURE_GROUPS[name]
        old = self.read(name)
        new = pd.concat([old, df], ignore_index=True) if not old.empty else df.copy()
        new = new.drop_duplicates(subset=pk, keep="last")
        new = new.sort_values(et or pk[0]).reset_index(drop=True)
        new.to_parquet(self._path(name), index=False)

    # ---- model registry ----
    def _model_dir(self, target: str) -> Path:
        return self.root / "model_registry" / f"forecast_{target}"

    def model_metrics(self, target: str) -> dict | None:
        meta = self._model_dir(target) / "registry_meta.json"
        return json.loads(meta.read_text())["metrics"] if meta.exists() else None

    def save_model(self, target: str, art_dir: Path, metrics: dict, description: str = "") -> int:
        dest = self._model_dir(target)
        meta = dest / "registry_meta.json"
        version = (json.loads(meta.read_text())["version"] + 1) if meta.exists() else 1
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(art_dir, dest)
        meta.write_text(json.dumps({"version": version, "metrics": metrics, "description": description}))
        return version

    def load_model_dir(self, target: str) -> tuple[Path, int] | None:
        d = self._model_dir(target)
        meta = d / "registry_meta.json"
        if not meta.exists():
            return None
        return d, json.loads(meta.read_text())["version"]


class HopsworksStore:
    """Hopsworks Feature Store + Model Registry.

    Note: insert() into a feature group is asynchronous on Hopsworks (a materialization job).
    `wait=True` blocks until that job finishes so the next pipeline step can read the data.
    """
    backend = "hopsworks"

    def __init__(self):
        import hopsworks

        kwargs = {"api_key_value": config.HOPSWORKS_API_KEY}
        if config.HOPSWORKS_PROJECT:
            kwargs["project"] = config.HOPSWORKS_PROJECT
        self.project = hopsworks.login(**kwargs)
        self.fs = self.project.get_feature_store()
        self.mr = self.project.get_model_registry()
        self._fgs: dict = {}

    def _fg(self, name: str, create: bool = False):
        if self._fgs.get(name) is not None:  # never reuse a cached "does not exist yet"
            return self._fgs[name]
        pk, et, desc = FEATURE_GROUPS[name]
        if create:
            # stream=True: rows go through Hopsworks' message queue and a Hopsworks job stores them, so no
            # direct file-system access from this computer / GitHub Actions is needed.
            fg = self.fs.get_or_create_feature_group(
                name=name, version=FG_VERSION, description=desc, primary_key=pk, event_time=et,
                online_enabled=False, stream=True, statistics_config={"enabled": False})
        else:
            fg = self.fs.get_feature_group(name, version=FG_VERSION)
        if fg is not None:
            self._disable_statistics(fg)
            self._fgs[name] = fg
        return fg

    @staticmethod
    def _disable_statistics(fg) -> None:
        """Hopsworks starts a Spark 'compute_stats' job after writes when statistics are on. One of them hung for
        days and used up the free budget, and we compute our own drift statistics, so switch them off."""
        try:
            cfg = fg.statistics_config
            if cfg is not None and getattr(cfg, "enabled", False):
                fg.statistics_config = {"enabled": False}
                fg.update_statistics_config()
        except Exception as e:  # noqa: BLE001  (never block a run because of this)
            print(f"[store] could not disable statistics for {getattr(fg, 'name', '?')}: {type(e).__name__}")

    def read(self, name: str) -> pd.DataFrame:
        df = self._read_remote(name)
        if deferred.should_defer(name):  # rows still waiting for the next batched write
            pend = deferred.read_pending(name)
            if not pend.empty:
                df = pend if df.empty else pd.concat([df, pend.reindex(columns=df.columns)], ignore_index=True)
        return df

    def _read_remote(self, name: str) -> pd.DataFrame:
        import time

        for attempt in range(1, 4):  # Hopsworks can time out while it is busy saving other tables
            try:
                fg = self._fg(name)
                if fg is None:  # table does not exist yet
                    return pd.DataFrame()
                return fg.read()
            except Exception as e:  # noqa: BLE001
                print(f"[store] reading '{name}' failed (attempt {attempt}/3): {type(e).__name__}")
                if attempt < 3:
                    time.sleep(20)
        return pd.DataFrame()

    def write(self, name: str, df: pd.DataFrame, wait: bool = True) -> None:
        if df is None or df.empty:
            return
        if deferred.should_defer(name):  # saved locally, written to Hopsworks in one batch later
            deferred.add(name, df.copy())
            return
        self._write_now(name, df, wait)

    def flush_deferred(self, force: bool = False) -> dict:
        """Write the batched log tables to Hopsworks if the flush interval has passed (or force=True)."""
        return deferred.flush(lambda t, d: self._write_now(t, d, False), force=force)

    def _write_now(self, name: str, df: pd.DataFrame, wait: bool = True) -> None:
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        et = FEATURE_GROUPS[name][1]
        if et in df and not pd.api.types.is_datetime64_any_dtype(df[et]):  # event time must be a real timestamp
            df[et] = pd.to_datetime(df[et], utc=True)
        for c in df.columns:  # Hopsworks wants tz-naive timestamps
            if pd.api.types.is_datetime64_any_dtype(df[c]) and getattr(df[c].dt, "tz", None) is not None:
                df[c] = df[c].dt.tz_convert("UTC").dt.tz_localize(None)
        for c in df.columns:  # one fixed type per column: a column with gaps is float, so make all numbers float
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
                df[c] = df[c].astype("float64")
        fg = self._fg(name, create=True)
        fg.insert(df, write_options={"wait_for_job": wait})

    def model_metrics(self, target: str) -> dict | None:
        try:
            m = self.mr.get_best_model(f"forecast_{target}", "rmse", "min")
            return dict(m.training_metrics) if m else None
        except Exception:
            return None

    def save_model(self, target: str, art_dir: Path, metrics: dict, description: str = "") -> int:
        model = self.mr.python.create_model(
            name=f"forecast_{target}", metrics={k: float(v) for k, v in metrics.items()}, description=description)
        model.save(str(art_dir))
        return int(model.version)

    def load_model_dir(self, target: str) -> tuple[Path, int] | None:
        try:
            m = self.mr.get_best_model(f"forecast_{target}", "rmse", "min")
            return (Path(m.download()), int(m.version)) if m else None
        except Exception:
            return None


_STORE = None


def get_store():
    global _STORE
    if _STORE is None:
        _STORE = HopsworksStore() if config.STORE_BACKEND == "hopsworks" else LocalStore()
    return _STORE


def reset_store(store=None):
    """Swap the global store (used by tests)."""
    global _STORE
    _STORE = store


def temp_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="model_"))
