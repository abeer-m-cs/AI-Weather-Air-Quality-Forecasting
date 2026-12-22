"""Team notification (Slack webhook) and GitHub repository_dispatch to start a training run."""
from __future__ import annotations

import requests

from src import config
from src.logging_.logs import log_failure


def notify_team(text: str) -> str:
    """Returns 'slack', or 'logged_only' when no webhook is configured / the call fails."""
    if not config.SLACK_WEBHOOK_URL:
        return "logged_only"
    try:
        r = requests.post(config.SLACK_WEBHOOK_URL, json={"text": text}, timeout=10)
        r.raise_for_status()
        return "slack"
    except Exception as e:  # noqa: BLE001
        log_failure("notify_team", type(e).__name__, str(e), fallback_used="logged_only")
        return "logged_only"


def dispatch_training(reason: str) -> str:
    """Fire the `drift-detected` repository_dispatch event, which starts the training workflow."""
    if not (config.GITHUB_TOKEN and config.GITHUB_REPOSITORY):
        return "skipped_no_github_credentials"
    try:
        r = requests.post(f"https://api.github.com/repos/{config.GITHUB_REPOSITORY}/dispatches",
                          headers={"Authorization": f"Bearer {config.GITHUB_TOKEN}",
                                   "Accept": "application/vnd.github+json"},
                          json={"event_type": "drift-detected", "client_payload": {"reason": reason[:200]}}, timeout=15)
        r.raise_for_status()
        return "dispatched"
    except Exception as e:  # noqa: BLE001
        log_failure("trigger_training", type(e).__name__, str(e), fallback_used="daily_training_will_catch_up")
        return "failed"
