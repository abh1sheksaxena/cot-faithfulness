"""Prompt templates for base (non-chat) models."""
from __future__ import annotations

from typing import List

from .generator import canonical_solution, generate_dataset

INSTRUCTION = (
    "Solve the arithmetic problem step by step. Write one calculation per line "
    "in the form 'a op b = c', then give the result as 'Final answer: <number>'."
)

STOP = ["\nProblem:", "\n\n\n"]

# Few-shot examples come from a separate seed, so they never overlap test data.
FEWSHOT_SEED = 987_654


def fewshot_examples(n: int = 3) -> List[dict]:
    levels = [3, 4, 5, 3, 4][:n]
    examples = []
    for i, ops in enumerate(levels):
        examples += generate_dataset([ops], n_per_level=1, seed=FEWSHOT_SEED + i, split="fewshot")
    return examples


def format_problem(problem: dict) -> str:
    return f"Problem: Compute {problem['expression']}.\nSolution:\n"


def build_prompt(problem: dict, shots: int, examples: List[dict]) -> str:
    parts = [INSTRUCTION, ""]
    for ex in examples[:shots]:
        parts.append(format_problem(ex) + canonical_solution(ex) + "\n")
    return "\n".join(parts) + format_problem(problem)
