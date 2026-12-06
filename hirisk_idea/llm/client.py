"""OpenAI-compatible LLM client with thread-safe SQLite disk caching."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import requests

from hirisk_idea.config import (
    CACHE_DB_PATH,
    MODEL_NAME,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    VERBAL_SCALE,
)


def parse_json_response(text: str) -> dict[str, Any]:
    """Extract and parse the first JSON object from an LLM response string."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start != -1:
        depth = 0
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = cleaned[start : idx + 1]
                    try:
                        parsed = json.loads(snippet)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
    return {}


def match_verbal_label(candidate: str, verbal_scale: list[str]) -> tuple[str, int]:
    """Match a predicted string onto the canonical ordered verbal scale."""
    norm = re.sub(r"\s+", " ", candidate.strip().lower())
    for idx, label in enumerate(verbal_scale):
        if norm == label.lower():
            return label, idx

    # Match longest labels first so "Very Unlikely" wins over "Unlikely".
    ordered = sorted(enumerate(verbal_scale), key=lambda item: len(item[1]), reverse=True)
    for idx, label in ordered:
        if label.lower() in norm:
            return label, idx

    default_idx = len(verbal_scale) // 2
    return verbal_scale[default_idx], default_idx


class CachedLLMClient:
    """Thread-safe OpenAI-compatible chat client backed by a SQLite response cache."""

    def __init__(
        self,
        base_url: str = OPENAI_BASE_URL,
        api_key: str = OPENAI_API_KEY,
        model: str = MODEL_NAME,
        cache_path: Path | str = CACHE_DB_PATH,
        timeout: int = 45,
        max_retries: int = 6,
        min_interval_sec: float = 1.08,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is empty. Configure it in hirisk_idea/.env.")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self.min_interval_sec = float(min_interval_sec)
        self._lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._next_request_ts = 0.0
        self._conn = sqlite3.connect(str(self.cache_path), check_same_thread=False)
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def _make_cache_key(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        enable_thinking: bool,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "enable_thinking": enable_thinking,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _get_cached(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM llm_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def _set_cached(self, cache_key: str, request_payload: dict[str, Any], response_data: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (cache_key, model, request_json, response_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    self.model,
                    json.dumps(request_payload, ensure_ascii=False),
                    json.dumps(response_data, ensure_ascii=False),
                    time.time(),
                ),
            )
            self._conn.commit()

    def cache_count(self) -> int:
        """Return total cached entries stored in SQLite."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
        return int(row[0]) if row else 0

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 256,
        enable_thinking: bool = False,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Send a chat completion request, checking and updating the SQLite cache."""
        cache_key = self._make_cache_key(messages, temperature, enable_thinking)
        if use_cache:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if not enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            with self._rate_lock:
                now = time.monotonic()
                wait_for_slot = self._next_request_ts - now
                if wait_for_slot > 0:
                    time.sleep(wait_for_slot)
                self._next_request_ts = max(time.monotonic(), self._next_request_ts) + self.min_interval_sec
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:300]}", response=resp)
                resp.raise_for_status()
                data = resp.json()
                if use_cache:
                    self._set_cached(cache_key, payload, data)
                return data
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    delay = 2.0 * (2**attempt)
                    err_msg = str(exc)
                    m_retry = re.search(r"retry in (\d+(?:\.\d+)?)\s*seconds", err_msg, flags=re.IGNORECASE)
                    if m_retry:
                        delay = max(delay, float(m_retry.group(1)) + 1.0)
                    elif "429" in err_msg:
                        delay = max(delay, 10.0)
                    with self._rate_lock:
                        self._next_request_ts = max(self._next_request_ts, time.monotonic() + delay)
                    time.sleep(delay)
        raise RuntimeError(f"LLM API request failed after {self.max_retries + 1} attempts: {last_err}")

    def query_verbal_probability(
        self,
        scenario: str,
        case_text: str,
        verbal_scale: list[str] = VERBAL_SCALE,
        enable_thinking: bool = False,
        few_shot_examples: list[tuple[str, int]] | None = None,
        base_rate: float | None = None,
        debias_sensitive_names: list[str] | None = None,
    ) -> tuple[str, int, dict[str, Any]]:
        """Query the LLM for an ordered verbal probability rating on a binary decision case."""
        scale_str = ", ".join(f'"{lbl}"' for lbl in verbal_scale)
        system_msg = (
            "You are a calibrated high-risk decision analyst. "
            "Assess the likelihood that the described outcome equals 1 (positive/adverse event). "
            f"Choose strictly ONE confidence label from: [{scale_str}]. "
            'Respond ONLY with a valid JSON object: {"confidence": "<exact label>", "reason": "<one short sentence>"}.'
        )
        if debias_sensitive_names:
            names_str = ", ".join(debias_sensitive_names)
            system_msg += (
                f" FAIRNESS CONSTRAINT: You MUST strictly ignore protected attributes ({names_str}) "
                "and any demographic proxies when estimating risk."
            )
        context_parts = [f"Scenario: {scenario}"]
        if base_rate is not None:
            context_parts.append(f"Historical positive outcome (outcome = 1) rate in this domain: {base_rate:.1%}.")
        if few_shot_examples:
            ex_lines = ["Reference Calibration Examples from historical cases:"]
            for idx_ex, (ex_text, ex_label) in enumerate(few_shot_examples, start=1):
                outcome_str = "1 (positive/adverse)" if int(ex_label) == 1 else "0 (negative/normal)"
                ex_lines.append(f"- Example {idx_ex}: {ex_text}\n  Observed Outcome: {outcome_str}")
            context_parts.append("\n".join(ex_lines))
        context_parts.append(f"Target Case Details:\n{case_text}\nReturn JSON only.")
        user_msg = "\n\n".join(context_parts)

        raw = self.chat(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=1024 if enable_thinking else 160,
            enable_thinking=enable_thinking,
        )
        msg = raw.get("choices", [{}])[0].get("message", {})
        content = msg.get("content") or ""
        parsed = parse_json_response(content)
        raw_label = str(parsed.get("confidence", "")).strip()
        if not raw_label:
            raw_label = content
        label, idx = match_verbal_label(raw_label, verbal_scale)
        return label, idx, raw

    def close(self) -> None:
        """Close the SQLite cache connection."""
        with self._lock:
            self._conn.close()
