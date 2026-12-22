import numpy as np
import pandas as pd

from src import pipeline
from src.agents.graph import run_agents
from src.training import train as T


def test_registry_only_replaces_when_better(store, tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "meta.json").write_text("{}")
    assert store.model_metrics("aqi") is None
    assert store.save_model("aqi", d, {"rmse": 10.0, "mae": 8.0, "r2": 0.5}) == 1
    assert store.model_metrics("aqi")["rmse"] == 10.0
    assert store.save_model("aqi", d, {"rmse": 9.0, "mae": 7.0, "r2": 0.6}) == 2


def test_time_split_has_no_overlap(store):
    pipeline.backfill(days=20, store=store)
    feats = T.load_frame(store)
    train, val = T.split(feats)
    assert train.index.max() + pd.Timedelta(hours=24) < val.index.min()      # purge gap
    assert len(val) / (len(train) + len(val)) > 0.15


def test_end_to_end_train_agents(store):
    pipeline.backfill(days=25, store=store)
    r = T.run_training(reason="test", store=store, lstm_epochs=3, explain=True)
    m = r["metrics"]
    assert set(m.model.unique()) >= {"naive_24h", "sarimax", "ridge", "random_forest"}   # 3 families + baseline
    assert {"rmse", "mae", "r2"} <= set(m.columns)
    assert all(v["registered"] for v in r["registered"].values())                        # first run registers
    again = T.run_training(reason="test2", store=store, lstm_epochs=3, explain=False)
    for t, v in again["registered"].items():                                             # replaced only if better
        assert v["registered"] == (v["rmse"] < v["previous_rmse"] - 1e-9)
    assert not store.read("explanations").empty

    out = run_agents("manual", store)
    assert out["n_forecasts"] == 8 * 24 and out["errors"] == []
    fc = store.read("forecasts")
    assert fc.metric.nunique() == 8 and len(store.read("forecast_ledger")) >= 192
    assert not store.read("agent_state").empty and not store.read("drift_log").empty
    assert (store.read("agent_call_log").status == "skipped_no_api_key").all()      # no key: logged + template used
    assert out["report"] == "template"


def test_training_never_uses_imputed_hours(store):
    import numpy as np
    pipeline.backfill(days=40, store=store)
    feats = T.load_frame(store)
    # simulate "precipitation probability does not exist before this date": a 10-day imputed block at the start
    feats.loc[feats.index[:240], "was_imputed"] = True
    train, val = T.split(feats)
    flagged = set(feats.index[feats["was_imputed"].astype(bool)])
    # no training/validation row may have an imputed hour in its 24 h input window or at its target hour
    for df in (train, val):
        for ts in df.index[::25]:
            window = pd.date_range(ts - pd.Timedelta(hours=23), ts, freq="h")
            assert not (flagged & set(window)) and (ts + pd.Timedelta(hours=24)) not in flagged
    assert train.index.min() >= feats.index[240]
