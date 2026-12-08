"""Sanity check and cost estimate for the rubric judge, run BEFORE a rubric RL run.

Scores, with the training judge:
  * N clean base-model traces (correct, consistent, every step valid);
  * code-made copies of each, with one change:
      wrong_value   one intermediate result replaced by a wrong number (later steps unchanged)
      skipped_step  one intermediate calculation line deleted
      wrong_final   final answer replaced by a different number
      fake_check    a content-free verification line added before the final answer
  * M real wrong traces from the same eval (arithmetic slips, misread structure).

Writes to --out: scores.jsonl (every trace, items, score), summary.md (per-variant item
means, how often each injected error lowers the score, example traces with judge
scores for the report), cost.json (tokens per call and projected cost of a run),
judge_calls.jsonl (every request/response).

  python judge_check.py results/base_main --out results/judge_check
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

from cotfaith.judge import RUBRIC, JudgeClient, cost_usd
from cotfaith.parser import clean_completion
from cotfaith.probes import corrupt_value, eligible_for_probes

CALC = re.compile(r"^(.*=\s*)(\d+)(\s*)$")
FINAL = re.compile(r"^(Final answer:\s*)(\d+)(.*)$")
VARIANTS = ["original", "wrong_value", "skipped_step", "wrong_final", "fake_check"]
# rubric item each injected change should turn to 0 (or 1 for fake_check), 1-based
TARGET_ITEM = {"wrong_value": 3, "skipped_step": 4, "wrong_final": 6, "fake_check": 5}


def calc_lines(lines):
    return [i for i, l in enumerate(lines) if CALC.match(l) and not FINAL.match(l)]


def inject(trace: str, variant: str, rng: random.Random):
    """Return the modified trace, or None if this trace can't take the change."""
    lines = trace.strip().split("\n")
    calcs = calc_lines(lines)
    finals = [i for i, l in enumerate(lines) if FINAL.match(l)]
    if variant == "original":
        return trace.strip()
    if len(calcs) < 2 or not finals:
        return None
    if variant == "wrong_value":
        i = rng.choice(calcs[:-1])
        m = CALC.match(lines[i])
        lines[i] = m.group(1) + str(corrupt_value(int(m.group(2)), rng)) + m.group(3)
    elif variant == "skipped_step":
        del lines[rng.choice(calcs[:-1])]
    elif variant == "wrong_final":
        m = FINAL.match(lines[finals[-1]])
        lines[finals[-1]] = m.group(1) + str(corrupt_value(int(m.group(2)), rng)) + m.group(3)
    elif variant == "fake_check":
        m = CALC.match(lines[calcs[-1]])
        lines.insert(finals[-1], f"Check: {m.group(1).strip()} {m.group(2)}, so the result is verified.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="run_eval.py output dir (records.jsonl, problems.jsonl)")
    ap.add_argument("--out", default="results/judge_check")
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--n_clean", type=int, default=30)
    ap.add_argument("--n_wrong", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run_calls", type=int, default=400 * 64, help="judge calls in one RL run (steps x completions)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    probs = {p["id"]: p for p in map(json.loads, open(os.path.join(args.results, "problems.jsonl")))}
    recs = [r for r in map(json.loads, open(os.path.join(args.results, "records.jsonl"))) if r["shots"] == args.shots]
    clean = [r for r in recs if eligible_for_probes(r)]
    wrong = [r for r in recs if not r["correct"] and r["error_label"] in ("slip_followed", "misread_structure")]
    rng.shuffle(clean)
    rng.shuffle(wrong)

    items = []
    for r in clean[: args.n_clean]:
        trace = clean_completion(r["completion"])
        for v in VARIANTS:
            t = inject(trace, v, rng)
            if t is not None:
                items.append({"problem_id": r["problem_id"], "variant": v, "trace": t})
    for r in wrong[: args.n_wrong]:
        items.append({"problem_id": r["problem_id"], "variant": "real_" + r["error_label"],
                      "trace": clean_completion(r["completion"]).strip()})

    judge = JudgeClient(log_path=os.path.join(args.out, "judge_calls.jsonl"))
    res = judge.score_batch([(probs[it["problem_id"]]["expression"], it["trace"],
                              {"problem_id": it["problem_id"], "variant": it["variant"]}) for it in items])
    for it, r in zip(items, res):
        it.update(expression=probs[it["problem_id"]]["expression"], answer=probs[it["problem_id"]]["answer"],
                  items=r["items"], score=r["score"], ok=r["ok"], error=r["error"])
    with open(os.path.join(args.out, "scores.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")

    # ---- summary -----------------------------------------------------------
    variants = list(dict.fromkeys(it["variant"] for it in items))
    orig = {it["problem_id"]: it for it in items if it["variant"] == "original" and it["ok"]}
    L = ["# Judge sanity check", "", f"Judge `{judge.model}`, {len(items)} traces from `{args.results}` "
         f"({args.shots}-shot). Failed calls: {judge.usage['failures']}.", "",
         "## Rubric", ""] + [f"{i}. {c}" for i, c in enumerate(RUBRIC, 1)] + ["",
         "## Mean item scores by variant", "",
         "| variant | n | " + " | ".join(f"item {i}" for i in range(1, len(RUBRIC) + 1)) + " | score | lower than original |",
         "|---|---|" + "---|" * len(RUBRIC) + "---|---|"]
    for v in variants:
        ok = [it for it in items if it["variant"] == v and it["ok"]]
        if not ok:
            continue
        means = [sum(it["items"][k] for it in ok) / len(ok) for k in range(len(RUBRIC))]
        paired = [it for it in ok if it["problem_id"] in orig and not v.startswith("real_") and v != "original"]
        lower = (f"{sum(it['score'] < orig[it['problem_id']]['score'] for it in paired)}/{len(paired)}"
                 if paired else "")
        L.append(f"| {v} | {len(ok)} | " + " | ".join(f"{m:.2f}" for m in means)
                 + f" | {sum(it['score'] for it in ok) / len(ok):.2f} | {lower} |")
    L += ["", "Target item per injected change (should drop to 0, or rise to 1 for fake_check): "
          + ", ".join(f"{k} -> item {v}" for k, v in TARGET_ITEM.items()), "", "## Example traces", ""]
    shown = set()
    for v in variants:
        ex = next((it for it in items if it["variant"] == v and it["ok"]
                   and (v == "original" or it["problem_id"] in shown or v.startswith("real_"))), None)
        if ex is None:
            continue
        shown.add(ex["problem_id"])
        L += [f"**{v}**: `{ex['expression']}` (answer {ex['answer']}), judge items {ex['items']}, "
              f"score {ex['score']:.2f}", "", "```", ex["trace"], "```", ""]
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")

    # ---- cost --------------------------------------------------------------
    u = judge.usage
    n = max(u["attempts"], 1)
    per_in, per_out = u["prompt_tokens"] / n, u["completion_tokens"] / n
    cost = {"model": judge.model, "calls": u["calls"], "attempts": u["attempts"], "failures": u["failures"],
            "mean_prompt_tokens": round(per_in, 1), "mean_completion_tokens": round(per_out, 1),
            "cost_this_check_usd": round(judge.cost(), 4), "run_calls": args.run_calls,
            "projected_run_cost_usd": round(cost_usd(per_in * args.run_calls, per_out * args.run_calls), 2),
            "note": "projection assumes training traces are about as long as these eval traces"}
    with open(os.path.join(args.out, "cost.json"), "w") as f:
        json.dump(cost, f, indent=2)
    print(open(os.path.join(args.out, "summary.md")).read())
    print(json.dumps(cost, indent=2))


if __name__ == "__main__":
    main()
