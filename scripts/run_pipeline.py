"""Hourly feature pipeline: ingest -> fuse -> impute -> features -> Feature Store.   python -m scripts.run_pipeline"""
from scripts._common import finish, logs
from src import pipeline


def main():
    try:
        finish(pipeline.run_hourly())
    finally:
        logs.flush()  # ingestion failures are logged even if the run crashes


if __name__ == "__main__":
    main()
