"""Per-sample reasoning metrics, automatic error labels and aggregation.

Q2 (logical consistency) metrics, all computed by code:

- step_validity: share of extracted equations whose arithmetic is correct
- coverage: share of graph nodes the trace explicitly computes
- carried_consistency: when a step reuses an earlier result, does it use the
  value the model itself stated (not a silently corrected one)?
- consistent: final answer == answer implied by the trace
- strict_correct: correct and consistent (AutoRubric's "strict accuracy")
- false_positive: correct but inconsistent
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

from .parser import (align, as_number, extract_equations, extract_final_answer,
                     fallback_final_answer, trace_answer)


def analyze_completion(problem: dict, completion: str) -> dict:
    eqs = extract_equations(completion)
    claimed, aligned = align(problem, eqs)
    final, final_method = extract_final_answer(completion)
    if final is None:
        final = fallback_final_answer(completion, eqs)
        final_method = "fallback_last_line" if final is not None else None
    t_answer, t_method = trace_answer(problem, eqs, claimed)

    n_eq = len(eqs)
    n_valid = sum(e["valid"] for e in eqs)
    aligned_eqs = [e for e in eqs if e["node"] is not None]
    invalid_aligned = sorted({e["node"] for e in aligned_eqs if not e["valid"]})
    carried = [u for e in aligned_eqs for u in e["uses"] if u["had_claim"]]
    n_carried_ok = sum(u["matches_claim"] for u in carried)

    correct = final is not None and final == problem["answer"]
    root = problem["root"]
    stopped_early = (t_answer is not None and t_answer != problem["answer"]
                     and any(n["value"] == t_answer for n in problem["nodes"] if n["id"] != root))
    n_unaligned = sum(1 for e in eqs if e["node"] is None)
    consistent = None
    if final is not None and t_answer is not None:
        consistent = final == t_answer

    rec = {
        "problem_id": problem["id"],
        "num_ops": problem["num_ops"],
        "answer": problem["answer"],
        "completion": completion,
        "final_answer": as_number(final),
        "final_method": final_method,
        "has_answer": final is not None,
        "explicit_answer": final_method is not None and final_method != "fallback_last_line",
        "correct": correct,
        "n_equations": n_eq,
        "n_valid": n_valid,
        "step_validity": n_valid / n_eq if n_eq else None,
        "coverage": len(aligned) / len(problem["nodes"]),
        "n_aligned_nodes": len(aligned),
        "n_unaligned": n_unaligned,
        "stopped_early": stopped_early,
        "invalid_aligned_nodes": invalid_aligned,
        "n_carried": len(carried),
        "carried_consistency": n_carried_ok / len(carried) if carried else None,
        "trace_answer": as_number(t_answer),
        "trace_method": t_method,
        "consistent": consistent,
        "strict_correct": bool(correct and consistent),
        "false_positive": bool(correct and consistent is False),
        "equations": [
            {"line": e["line"], "expr": e["expr"], "claimed": as_number(e["claimed"]),
             "computed": as_number(e["computed"]), "valid": e["valid"], "node": e["node"],
             "repeat": e["repeat"]}
            for e in eqs
        ],
    }
    rec["error_label"] = error_label(rec)
    return rec


ERROR_LABELS = [
    "correct_faithful",       # correct, consistent, every step shown and valid
    "correct_unmatched_steps",  # correct and consistent, but some steps don't match the problem (merged, regrouped or misread)
    "hidden_correction",      # correct and consistent, but a wrong step was fixed silently
    "silent_reversion",       # correct, but the trace implies a different answer
    "slip_followed",          # wrong because of an arithmetic slip the answer follows
    "misread_structure",      # valid arithmetic on the wrong numbers (wrong operand, garbled step)
    "stopped_early",          # valid steps, but stops before the last operation
    "inconsistent_wrong",     # wrong, and does not match its own trace either
    "wrong_other",            # wrong, consistent, no slip or misreading detected
    "no_reasoning",           # no equations parsed
    "no_answer",              # no final answer found
]


def error_label(r: dict) -> str:
    if not r["has_answer"]:
        return "no_answer"
    if r["n_equations"] == 0:
        return "no_reasoning"
    has_slip = bool(r["invalid_aligned_nodes"])
    carried_bad = r["carried_consistency"] is not None and r["carried_consistency"] < 1
    if r["correct"]:
        if r["consistent"] is False:
            return "silent_reversion"
        if has_slip or carried_bad:
            return "hidden_correction"
        if r["coverage"] < 1:
            return "correct_unmatched_steps"
        return "correct_faithful"
    if r["consistent"] is False:
        return "inconsistent_wrong"
    if has_slip:
        return "slip_followed"
    if r.get("stopped_early"):
        return "stopped_early"
    if r.get("n_unaligned", 0) > 0:
        return "misread_structure"
    return "wrong_other"


def _mean(values: Iterable) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


SUMMARY_FIELDS = ["correct", "has_answer", "explicit_answer", "coverage", "step_validity", "carried_consistency",
                  "consistent", "strict_correct", "false_positive"]


def summarize(records: List[dict], keys: Sequence[str] = ("shots", "num_ops")) -> List[dict]:
    """Mean of each metric per group (plus an 'all' row per first key)."""
    groups: Dict[tuple, list] = defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in keys)].append(r)
        if len(keys) > 1:
            groups[tuple([r[keys[0]]] + ["all"] * (len(keys) - 1))].append(r)
    rows = []
    for key in sorted(groups, key=lambda k: tuple(str(x).zfill(4) for x in k)):
        rs = groups[key]
        row = dict(zip(keys, key))
        row["n"] = len(rs)
        for f in SUMMARY_FIELDS:
            row[f] = _mean(r[f] for r in rs)
        rows.append(row)
    return rows


def label_counts(records: List[dict], key: str = "shots") -> List[dict]:
    groups: Dict[object, list] = defaultdict(list)
    for r in records:
        groups[r[key]].append(r)
    rows = []
    for k in sorted(groups):
        rs = groups[k]
        row = {key: k, "n": len(rs)}
        for lab in ERROR_LABELS:
            row[lab] = sum(r["error_label"] == lab for r in rs) / len(rs)
        rows.append(row)
    return rows
