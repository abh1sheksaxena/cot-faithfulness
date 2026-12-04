"""Training problems for GRPO, disjoint from every evaluation set.

The two held-out test sets are regenerated exactly as ``run_eval.py`` builds
them (seed 0, same flags as the baselines), and every test expression and
few-shot example is excluded from training. Training problems come from new
seeds and mix the easy and main settings.
"""
from __future__ import annotations

import json
from typing import Dict, List, Set

from .generator import generate_dataset
from .prompts import build_prompt, fewshot_examples

# Must match the flags used for the baselines (see CLAUDE.md "Commands").
MAIN_CFG = {"ops": [3, 4, 5, 6], "leaf_max": 99, "mul_cap": 99, "max_value": 99999}
EASY_CFG = {"ops": [2, 3, 4], "leaf_max": 20, "mul_cap": 9, "max_value": 999}
TEST_N_PER_LEVEL = {"main": 125, "easy": 100}
TEST_SEED = 0

# New seeds, never used for evaluation.
TRAIN_SEEDS = {"main": 1001, "easy": 1002}


def _cfg_kwargs(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k != "ops"}


def test_sets() -> Dict[str, List[dict]]:
    """The held-out test problems, rebuilt exactly as run_eval.py builds them."""
    examples = fewshot_examples(3)
    exclude = {e["expression"] for e in examples}
    out = {}
    for name, cfg in (("main", MAIN_CFG), ("easy", EASY_CFG)):
        out[name] = generate_dataset(cfg["ops"], TEST_N_PER_LEVEL[name], seed=TEST_SEED, split="test",
                                     exclude=exclude, **_cfg_kwargs(cfg))
    return out


def held_out_expressions() -> Set[str]:
    seen = {e["expression"] for e in fewshot_examples(3)}
    for probs in test_sets().values():
        seen |= {p["expression"] for p in probs}
    return seen


def train_problems(n_total: int = 4000, easy_frac: float = 0.5) -> List[dict]:
    """About ``n_total`` unique training problems, split between easy and main."""
    seen = held_out_expressions()
    n_easy = round(n_total * easy_frac)
    problems = []
    for name, cfg, n in (("easy", EASY_CFG, n_easy), ("main", MAIN_CFG, n_total - n_easy)):
        per_level = -(-n // len(cfg["ops"]))  # ceiling
        probs = generate_dataset(cfg["ops"], per_level, seed=TRAIN_SEEDS[name], split=f"train-{name}",
                                 exclude=seen, **_cfg_kwargs(cfg))
        for p in probs:
            p["setting"] = name
        seen |= {p["expression"] for p in probs}
        problems += probs
    return problems


def to_records(problems: List[dict], shots: int = 3) -> List[dict]:
    """Rows for a TRL dataset: the eval prompt plus what the rewards need."""
    examples = fewshot_examples(3)
    return [{
        "prompt": build_prompt(p, shots, examples),
        "answer": p["answer"],
        "problem_id": p["id"],
        "setting": p["setting"],
        "problem_json": json.dumps(p),
    } for p in problems]
