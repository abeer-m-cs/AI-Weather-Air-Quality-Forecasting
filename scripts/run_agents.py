"""One run of the LangGraph agent layer.   python -m scripts.run_agents --trigger hourly"""
import argparse

from scripts._common import finish
from src.agents.graph import run_agents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trigger", default="hourly", choices=["hourly", "daily", "manual"])
    finish(run_agents(ap.parse_args().trigger))


if __name__ == "__main__":
    main()
