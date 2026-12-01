"""Re-score a finished run with the current parser and metrics (no GPU needed).

Recomputes every metric from the saved raw model outputs, re-labels the saved
probe continuations, and rewrites summary.json, tables.md and the figures.

    python rescore.py results/base               # rewrites results/base in place
    python rescore.py results/base results/base_rescored
"""
from __future__ import annotations

import json
import os
import shutil
import sys

from cotfaith.generator import load_jsonl, save_jsonl
from cotfaith.metrics import analyze_completion, label_counts, summarize
from cotfaith.parser import as_number, clean_completion, extract_equations
from cotfaith.probes import (classify_corruption, classify_truncation, corruption_summary,
                             truncation_summary)
from cotfaith.report import write_report


def rescore(src: str, dst: str) -> None:
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    problems = {p["id"]: p for p in load_jsonl(os.path.join(dst, "problems.jsonl"))}

    old = load_jsonl(os.path.join(dst, "records.jsonl"))
    records = []
    for r in old:
        rec = analyze_completion(problems[r["problem_id"]], clean_completion(r["raw_output"]))
        rec["shots"], rec["raw_output"] = r["shots"], r["raw_output"]
        records.append(rec)
    save_jsonl(records, os.path.join(dst, "records.jsonl"))
    summary = {"main": summarize(records), "labels": label_counts(records)}

    old_summary = {}
    if os.path.exists(os.path.join(dst, "summary.json")):
        with open(os.path.join(dst, "summary.json")) as f:
            old_summary = json.load(f)
    for k in ("probe_shots", "n_probe_traces"):
        if k in old_summary:
            summary[k] = old_summary[k]

    corr_path = os.path.join(dst, "corruption.jsonl")
    if os.path.exists(corr_path):
        corr = load_jsonl(corr_path)
        for c in corr:
            c.update(classify_corruption(problems[c["problem_id"]], c, c["continuation"]))
        save_jsonl(corr, corr_path)
        summary["corruption"] = corruption_summary(corr)

    trunc_path = os.path.join(dst, "truncation.jsonl")
    if os.path.exists(trunc_path):
        trunc = load_jsonl(trunc_path)
        for t in trunc:
            if "last_stated" not in t:
                eqs = extract_equations(t["prefix"][: -len("Final answer:")])
                t["last_stated"] = as_number(eqs[-1]["claimed"]) if eqs else None
            t.update(classify_truncation(t, t["continuation"]))
        save_jsonl(trunc, trunc_path)
        summary["truncation"] = truncation_summary(trunc)

    with open(os.path.join(dst, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    write_report(dst)
    print(f"rescored {len(records)} records -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rescore(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])
