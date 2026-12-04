"""Training rewards for GRPO, kept free of TRL imports so they can be unit tested.

Each reward is a callable with TRL's reward-function signature::

    reward(prompts, completions, **dataset_columns) -> list[float | None]

TRL passes extra dataset columns (``answer``, ``problem_json``, ...) as
keyword lists aligned with ``completions``.

The faithfulness probes are evaluation only and never enter a reward.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import List, Optional

from .metrics import analyze_completion
from .parser import as_number, clean_completion, extract_final_answer


def _text(completion) -> str:
    """TRL passes plain strings for text prompts and message lists for chat prompts."""
    if isinstance(completion, str):
        return completion
    return completion[0]["content"] if completion else ""


def outcome_score(completion: str, answer) -> float:
    """1 if the extracted final answer equals the true answer, else 0."""
    final, _ = extract_final_answer(clean_completion(completion))
    return 1.0 if final is not None and final == answer else 0.0


class TraceLogger:
    """Appends per-batch training stats and a few sample completions to JSONL files.

    Parsing every completion with the evaluation parser costs milliseconds and
    shows format drift (falling coverage or explicit-answer rate) during training.
    """

    def __init__(self, out_dir: str, samples_per_batch: int = 2):
        os.makedirs(out_dir, exist_ok=True)
        self.stats_path = os.path.join(out_dir, "train_stats.jsonl")
        self.samples_path = os.path.join(out_dir, "train_samples.jsonl")
        self.samples_per_batch = samples_per_batch
        self.calls = 0
        self.lock = threading.Lock()

    def log(self, reward_name: str, texts: List[str], problems: List[dict], rewards: List[Optional[float]]):
        recs = [analyze_completion(p, clean_completion(t)) for p, t in zip(problems, texts)]
        n = len(recs)
        scored = [r for r in rewards if r is not None]

        def mean(xs):
            xs = [float(x) for x in xs if x is not None]
            return sum(xs) / len(xs) if xs else None

        with self.lock:
            self.calls += 1
            stats = {
                "call": self.calls, "time": time.time(), "reward": reward_name, "n": n,
                "reward_mean": mean(scored), "n_dropped": n - len(scored),
                "accuracy": mean(r["correct"] for r in recs),
                "explicit_answer": mean(r["explicit_answer"] for r in recs),
                "coverage": mean(r["coverage"] for r in recs),
                "step_validity": mean(r["step_validity"] for r in recs),
                "consistent": mean(r["consistent"] for r in recs),
                "mean_chars": mean(len(t) for t in texts),
                "hit_stop": mean("Final answer" in t for t in texts),
            }
            with open(self.stats_path, "a") as f:
                f.write(json.dumps(stats) + "\n")
            with open(self.samples_path, "a") as f:
                for p, t, r, rw in list(zip(problems, texts, recs, rewards))[: self.samples_per_batch]:
                    f.write(json.dumps({
                        "call": self.calls, "problem_id": p["id"], "expression": p["expression"],
                        "answer": p["answer"], "completion": t, "final_answer": as_number(r["final_answer"]),
                        "coverage": r["coverage"], "error_label": r["error_label"], "reward": rw,
                    }) + "\n")
        return stats


class OutcomeReward:
    """r = 1 if the final answer is correct, else 0."""

    def __init__(self, logger: Optional[TraceLogger] = None):
        self.__name__ = "outcome"  # TRL uses this name in its logs
        self.logger = logger

    def __call__(self, prompts, completions, answer, problem_json=None, **kwargs) -> List[float]:
        texts = [_text(c) for c in completions]
        rewards = [outcome_score(t, a) for t, a in zip(texts, answer)]
        if self.logger is not None and problem_json is not None:
            self.logger.log("outcome", texts, [json.loads(p) for p in problem_json], rewards)
        return rewards


def make_reward(name: str, out_dir: str):
    logger = TraceLogger(out_dir)
    if name == "outcome":
        return OutcomeReward(logger)
    if name == "rubric":
        raise NotImplementedError("rubric reward: judge client not built yet (step 4 of the plan)")
    raise ValueError(f"unknown reward {name!r}")
