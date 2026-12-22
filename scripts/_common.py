import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.logging_ import logs  # noqa: E402


def finish(result: dict) -> None:
    print(json.dumps(result, indent=2, default=str))
