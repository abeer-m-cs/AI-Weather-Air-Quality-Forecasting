"""Training pipeline (daily, and when the Drift Agent requests it).   python -m scripts.train --reason daily"""
import argparse

from scripts._common import finish, logs
from src.training.train import run_training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", default="scheduled")
    ap.add_argument("--lstm-epochs", type=int, default=40)
    ap.add_argument("--no-explain", action="store_true")
    a = ap.parse_args()
    try:
        r = run_training(reason=a.reason, lstm_epochs=a.lstm_epochs, explain=not a.no_explain)
        cols = ["target", "model", "rmse", "mae", "r2", "baseline_rmse", "is_champion"]
        print(r["metrics"][cols].round(4).to_string(index=False))
        finish({"run_id": r["run_id"], "registered": r["registered"]})
    finally:
        logs.flush()


if __name__ == "__main__":
    main()
