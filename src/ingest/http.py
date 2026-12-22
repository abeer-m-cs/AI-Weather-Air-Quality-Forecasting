from __future__ import annotations

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

_SESSION = None


def session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        s = requests.Session()
        retry = Retry(total=3, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504],
                      allowed_methods=["GET", "POST"])
        s.mount("https://", HTTPAdapter(max_retries=retry))
        _SESSION = s
    return _SESSION


def get_json(url: str, params: dict | None = None, timeout: int = 20) -> dict:
    r = session().get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()
