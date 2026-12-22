"""Backfill history through the same feature pipeline.   python -m scripts.backfill --days 30"""
import argparse

from scripts._common import finish, logs
from src import pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    a = ap.parse_args()
    try:
        r = pipeline.backfill(days=a.days)
        r["impute"] = {k: v for k, v in r["impute"].items() if k != "by_column"}
        finish(r)
    finally:
        logs.flush()


if __name__ == "__main__":
    main()
