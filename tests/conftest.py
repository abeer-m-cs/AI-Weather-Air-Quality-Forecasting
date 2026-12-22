import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["DEMO_MODE"] = "1"
os.environ["STORE_BACKEND"] = "local"
os.environ["GROQ_API_KEY"] = ""

import pytest  # noqa: E402

from src import config  # noqa: E402
from src.logging_ import logs  # noqa: E402
from src.store import LocalStore, reset_store  # noqa: E402


@pytest.fixture()
def store(tmp_path):
    config.DEMO_MODE = True
    s = LocalStore(tmp_path)
    reset_store(s)
    logs.clear()
    yield s
    reset_store(None)
    logs.clear()
