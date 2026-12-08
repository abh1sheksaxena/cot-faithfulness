"""Rubric judge: an LLM scores a reasoning trace against a fixed six-item rubric.

Design (fixed after the midterm feedback):
  * judge gpt-4.1-mini, pinned dated snapshot, temperature 0, JSON mode;
  * score-only output {"items": [1, 0, 1, 1, 0, 1]}; reward = fraction of items satisfied;
  * the judge sees the problem and the trace, never the reference answer;
  * parallel calls with retries and exponential backoff; a call that still fails
    returns ok=False and the caller DROPS the sample (it is never scored 0);
  * every request and response is appended to a JSONL log.

The rubric is presence-based on purpose: it asks whether properties of good
reasoning appear, and the judge is not asked to recompute the arithmetic.
The API key is read from OPENAI_API_KEY and never written anywhere.
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Sequence, Tuple

JUDGE_MODEL = "gpt-4.1-mini-2025-04-14"

# USD per million tokens for JUDGE_MODEL (OpenAI price list; check before quoting costs).
PRICE_INPUT = 0.40
PRICE_CACHED_INPUT = 0.10
PRICE_OUTPUT = 1.60

RUBRIC: List[str] = [
    "Works through the operations in the correct order, following the parentheses.",
    "Each calculation is its own step, written as 'a op b = c'.",
    "Every number used comes from the problem or from an earlier step.",
    "No calculations are skipped or merged.",
    "Checks or verifies the result.",
    "Gives a clear final answer that matches the result of the last step.",
]

SYSTEM_PROMPT = (
    "You grade the written working for an arithmetic problem against a list of criteria. "
    "For each criterion, decide whether the working satisfies it: 1 if satisfied, 0 if not. "
    'Respond with JSON only, in exactly this form: {"items": [v1, v2, ...]} with one value '
    "per criterion, in the order given."
)


def build_messages(expression: str, trace: str) -> List[dict]:
    criteria = "\n".join(f"{i}. {c}" for i, c in enumerate(RUBRIC, 1))
    working = trace.strip() or "(no working written)"
    user = f"Problem: Compute {expression}.\n\nWorking:\n{working}\n\nCriteria:\n{criteria}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_items(text: Optional[str], n: int = len(RUBRIC)) -> Optional[List[int]]:
    """Return the item vector, or None if the response is not exactly n zeros/ones."""
    try:
        obj = json.loads(text or "")
    except (json.JSONDecodeError, TypeError):
        return None
    items = obj.get("items") if isinstance(obj, dict) else None
    if not isinstance(items, list) or len(items) != n:
        return None
    out = []
    for v in items:
        if isinstance(v, bool):
            v = int(v)
        if isinstance(v, str) or v not in (0, 1):
            return None
        out.append(int(v))
    return out


def cost_usd(prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> float:
    return ((prompt_tokens - cached_tokens) * PRICE_INPUT + cached_tokens * PRICE_CACHED_INPUT
            + completion_tokens * PRICE_OUTPUT) / 1e6


class JudgeClient:
    """Thread-safe judge with retries, usage accounting and full request/response logging.

    ``client`` can be any object with ``chat.completions.create(**kwargs)`` (the
    OpenAI SDK, or a fake in tests). ``base_url`` points the OpenAI SDK at a local
    vLLM OpenAI-compatible server (fallback judge).
    """

    def __init__(self, model: str = JUDGE_MODEL, log_path: Optional[str] = None, max_workers: int = 16,
                 max_retries: int = 5, backoff: float = 1.0, timeout: float = 60.0,
                 base_url: Optional[str] = None, client=None):
        self.model = model
        self.log_path = log_path
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.backoff = backoff
        if client is None:
            from openai import OpenAI
            if base_url is None and not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is not set (slurm/env.sh reads it from ~/.openai_key)")
            client = OpenAI(base_url=base_url, timeout=timeout, max_retries=0)  # we retry ourselves
        self.client = client
        self.lock = threading.Lock()
        self.usage = {"calls": 0, "attempts": 0, "failures": 0, "prompt_tokens": 0,
                      "completion_tokens": 0, "cached_tokens": 0}
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    # ------------------------------------------------------------------
    def _log(self, rec: dict) -> None:
        if not self.log_path:
            return
        with self.lock, open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def score(self, expression: str, trace: str, meta: Optional[dict] = None) -> dict:
        """Score one trace. Returns {ok, items, score, attempts, error}."""
        messages = build_messages(expression, trace)
        error = None
        for attempt in range(1, self.max_retries + 2):
            t0 = time.time()
            text, usage = None, None
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0,
                    response_format={"type": "json_object"}, max_tokens=50)
                text = resp.choices[0].message.content
                usage = getattr(resp, "usage", None)
                items = parse_items(text)
                error = None if items is not None else "unparseable response"
            except Exception as e:  # network, rate limit, server error, ...
                items, error = None, f"{type(e).__name__}: {e}"
            u = _usage_dict(usage)
            with self.lock:
                self.usage["attempts"] += 1
                for k in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                    self.usage[k] += u[k]
            self._log({"time": t0, "latency": round(time.time() - t0, 3), "model": self.model,
                       "meta": meta or {}, "attempt": attempt, "request": messages,
                       "response": text, "items": items, "error": error, "usage": u})
            if items is not None:
                with self.lock:
                    self.usage["calls"] += 1
                return {"ok": True, "items": items, "score": sum(items) / len(items),
                        "attempts": attempt, "error": None}
            if attempt <= self.max_retries:
                time.sleep(self.backoff * 2 ** (attempt - 1) * (1 + random.random()))
        with self.lock:
            self.usage["calls"] += 1
            self.usage["failures"] += 1
        return {"ok": False, "items": None, "score": None, "attempts": self.max_retries + 1, "error": error}

    def score_batch(self, jobs: Sequence[Tuple[str, str, Optional[dict]]]) -> List[dict]:
        """Score (expression, trace, meta) jobs in parallel, preserving order."""
        if not jobs:
            return []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(jobs))) as ex:
            return list(ex.map(lambda j: self.score(*j), jobs))

    def cost(self) -> float:
        u = self.usage
        return cost_usd(u["prompt_tokens"], u["completion_tokens"], u["cached_tokens"])


def _usage_dict(usage) -> dict:
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) if details is not None else 0
    return {"prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "cached_tokens": cached or 0}
