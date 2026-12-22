"""Single entry point for every LLM call (Groq).

Every attempt is logged to agent_call_log (prompt, response, latency, status). Every failed attempt is
also written to failure_log. Fallback chain: primary model -> smaller fallback model -> the caller's
deterministic template (the caller checks `result.ok`).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from src import config
from src.logging_.logs import log, log_failure, new_id

MAX_LOG_CHARS = 8000


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    data: object = None
    model: str = ""
    status: str = ""
    call_ids: list[str] = field(default_factory=list)


def _complete(model: str, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
    """The only function that talks to the provider (tests replace it)."""
    from groq import Groq

    client = Groq(api_key=config.GROQ_API_KEY, timeout=30.0, max_retries=0)
    resp = client.chat.completions.create(
        model=model, temperature=temperature, max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
    return resp.choices[0].message.content or ""


_SKIP = ("whisper", "guard", "tts", "playai", "compound", "embed", "orpheus", "safeguard", "vision", "distil")
_PREFER = ("llama-3.3-70b", "llama-3.1-70b", "gpt-oss-120b", "llama-4", "qwen", "gpt-oss-20b", "llama-3.1-8b", "gemma")


def _list_models() -> list[str]:
    """Model ids this key can use right now (Groq renames and retires models often)."""
    from groq import Groq

    client = Groq(api_key=config.GROQ_API_KEY, timeout=15.0, max_retries=0)
    return [m.id for m in client.models.list().data]


def discover_models(limit: int = 2) -> list[str]:
    """Best chat models currently available: skip audio/guard models, then rank by preference."""
    try:
        ids = [m for m in _list_models() if not any(k in m.lower() for k in _SKIP)]
    except Exception:  # noqa: BLE001
        return []
    ranked = sorted(ids, key=lambda m: next((i for i, k in enumerate(_PREFER) if k in m.lower()), len(_PREFER)))
    return ranked[:limit]


def _parse_json(text: str):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = t.find("{"), t.rfind("}")
    return json.loads(t[start:end + 1] if start != -1 and end > start else t)


def call_llm(agent: str, system: str, prompt: str, *, expect_json: bool = False,
             validator: Callable[[object], bool] | None = None, fallback_name: str = "template",
             max_tokens: int = 900, temperature: float = 0.3) -> LLMResult:
    models = list(dict.fromkeys([config.GROQ_MODEL, config.GROQ_FALLBACK_MODEL]))
    full_prompt = f"[system] {system}\n[user] {prompt}"[:MAX_LOG_CHARS]
    result = LLMResult(ok=False)

    if not config.GROQ_API_KEY:
        cid = log("agent_call_log", agent=agent, model="none", attempt=0, prompt=full_prompt, response="",
                  latency_ms=0.0, status="skipped_no_api_key", error="GROQ_API_KEY not set")
        log_failure(agent, "skipped_no_api_key", "GROQ_API_KEY not set", cid, fallback_name)
        result.status, result.call_ids = "skipped_no_api_key", [cid]
        return result

    queue, attempt, discovered = list(models), 0, False
    while queue:
        model = queue.pop(0)
        attempt += 1
        cid, t0, text, status, err = new_id(), time.perf_counter(), "", "ok", ""
        try:
            text = _complete(model, system, prompt, max_tokens, temperature)
            if not text.strip():
                status, err = "empty_response", "model returned no text"
            elif expect_json:
                data = _parse_json(text)
                if validator and not validator(data):
                    status, err = "invalid_schema", "JSON did not match the expected schema"
                else:
                    result.data = data
        except json.JSONDecodeError as e:
            status, err = "invalid_json", str(e)
        except Exception as e:  # noqa: BLE001  (network, rate limit, auth, timeout...)
            status, err = "error", f"{type(e).__name__}: {e}"
        latency = (time.perf_counter() - t0) * 1000
        log("agent_call_log", call_id=cid, agent=agent, model=model, attempt=attempt, prompt=full_prompt,
            response=text[:MAX_LOG_CHARS], latency_ms=round(latency, 1), status=status, error=err)
        result.call_ids.append(cid)
        if status == "ok":
            result.ok, result.text, result.model, result.status = True, text, model, "ok"
            return result
        if "model_not_found" in err and not discovered:
            # the configured model names are out of date: ask Groq what is available and retry with those
            discovered = True
            queue = [m for m in discover_models() if m != model]
        last = not queue
        log_failure(agent, status, err, cid, fallback_name if last else f"retry_with_{queue[0]}")
        result.status = status
    return result
