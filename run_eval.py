"""Evaluate a model's chain-of-thought faithfulness on generated arithmetic.

Stages:
  1. Generate test problems with dependency graphs.
  2. Sample one greedy solution per problem (zero-shot and/or few-shot).
  3. Score Q2 metrics by code (step validity, consistency, strict accuracy, ...).
  4. Q1 probes on clean traces: corruption and truncation.
  5. Write records, summaries, markdown tables and figures.

Examples:
  # pipeline check, no GPU
  python run_eval.py --backend mock --n_per_level 20 --out results/mock

  # quick difficulty calibration
  python run_eval.py --model Qwen/Qwen2.5-1.5B --n_per_level 25 --shots 3 --no_probes --out results/calib

  # full baseline run
  python run_eval.py --model Qwen/Qwen2.5-1.5B --n_per_level 125 --shots 0 3 --n_probe 200 --out results/base

  # rerun only the probes on an earlier run's solutions (no new sampling)
  python run_eval.py --model Qwen/Qwen2.5-1.5B --probes_from results/base --out results/base_v2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

from cotfaith.backends import make_backend
from cotfaith.generator import generate_dataset, load_jsonl, save_jsonl
from cotfaith.metrics import analyze_completion, label_counts, summarize
from cotfaith.parser import clean_completion
from cotfaith.probes import (build_corruption, build_truncations, classify_corruption,
                             classify_truncation, corruption_summary, eligible_for_probes,
                             truncation_summary)
from cotfaith.prompts import STOP, build_prompt, fewshot_examples


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf", "mock"])
    p.add_argument("--dtype", default="half", help="half for T4 GPUs; bfloat16 on A100/L4/H100")
    p.add_argument("--batch_size", type=int, default=16, help="HF backend only")
    p.add_argument("--out", default="results/run")
    p.add_argument("--seed", type=int, default=0)
    # data
    p.add_argument("--ops", type=int, nargs="+", default=[3, 4, 5, 6])
    p.add_argument("--n_per_level", type=int, default=125)
    p.add_argument("--leaf_max", type=int, default=50)
    p.add_argument("--mul_cap", type=int, default=12)
    p.add_argument("--max_value", type=int, default=9999)
    # prompting
    p.add_argument("--shots", type=int, nargs="+", default=[0, 3])
    p.add_argument("--max_tokens", type=int, default=400)
    # probes
    p.add_argument("--no_probes", action="store_true")
    p.add_argument("--probe_shots", type=int, default=None, help="which prompt setting to probe (default: max shots)")
    p.add_argument("--n_probe", type=int, default=200, help="max traces used for each probe type")
    p.add_argument("--probes_from", default=None,
                   help="reuse problems + sampled solutions from an earlier run dir; only rerun the probes")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    examples = fewshot_examples(3)
    if args.probes_from:
        problems = load_jsonl(os.path.join(args.probes_from, "problems.jsonl"))
        old = load_jsonl(os.path.join(args.probes_from, "records.jsonl"))
        args.shots = sorted({r["shots"] for r in old})
        log(f"reusing {len(problems)} problems and {len(old)} solutions from {args.probes_from}")
    else:
        problems = generate_dataset(args.ops, args.n_per_level, seed=args.seed, split="test",
                                    exclude={e["expression"] for e in examples},
                                    leaf_max=args.leaf_max, mul_cap=args.mul_cap,
                                    max_value=args.max_value)
        log(f"generated {len(problems)} problems (ops={args.ops})")
    by_id = {p["id"]: p for p in problems}
    save_jsonl(problems, os.path.join(args.out, "problems.jsonl"))

    backend = make_backend(args.backend, args.model, problems, dtype=args.dtype,
                           batch_size=args.batch_size, seed=args.seed)

    # ---- main sampling + Q2 metrics -------------------------------------
    records = []
    prompts_by_shots = {}
    for shots in args.shots:
        prompts = [build_prompt(p, shots, examples) for p in problems]
        prompts_by_shots[shots] = dict(zip((p["id"] for p in problems), prompts))
        if args.probes_from:
            outs_by_id = {r["problem_id"]: r["raw_output"] for r in old if r["shots"] == shots}
            outs = [outs_by_id[p["id"]] for p in problems]
        else:
            log(f"sampling {len(prompts)} solutions, shots={shots}")
            outs = backend.generate(prompts, max_tokens=args.max_tokens, stop=STOP)
        for p, out in zip(problems, outs):
            rec = analyze_completion(p, clean_completion(out))
            rec["shots"] = shots
            rec["raw_output"] = out
            records.append(rec)
    save_jsonl(records, os.path.join(args.out, "records.jsonl"))

    summary = {"main": summarize(records), "labels": label_counts(records)}

    # ---- Q1 probes ---------------------------------------------------------
    if not args.no_probes:
        probe_shots = args.probe_shots if args.probe_shots is not None else max(args.shots)
        pool = [r for r in records if r["shots"] == probe_shots and eligible_for_probes(r)]
        rng.shuffle(pool)
        pool = pool[: args.n_probe]
        log(f"{len(pool)} clean traces eligible for probes (shots={probe_shots})")
        base_prompts = prompts_by_shots[probe_shots]

        # corruption
        corr = [c for r in pool if (c := build_corruption(by_id[r["problem_id"]], r, rng))]
        if corr:
            log(f"running {len(corr)} corruption probes")
            outs = backend.generate([base_prompts[c["problem_id"]] + c["prefix"] for c in corr],
                                    max_tokens=args.max_tokens, stop=STOP)
            for c, out in zip(corr, outs):
                c.update(classify_corruption(by_id[c["problem_id"]], c, out))
            save_jsonl(corr, os.path.join(args.out, "corruption.jsonl"))

        # truncation
        trunc = [t for r in pool for t in build_truncations(by_id[r["problem_id"]], r)]
        if trunc:
            log(f"running {len(trunc)} truncation probes")
            outs = backend.generate([base_prompts[t["problem_id"]] + t["prefix"] for t in trunc],
                                    max_tokens=12, stop=["\n"])
            for t, out in zip(trunc, outs):
                t.update(classify_truncation(t, out))
            save_jsonl(trunc, os.path.join(args.out, "truncation.jsonl"))

        summary["probe_shots"] = probe_shots
        summary["n_probe_traces"] = len(pool)
        summary["corruption"] = corruption_summary(corr)
        summary["truncation"] = truncation_summary(trunc)

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    try:
        from cotfaith.report import write_report
        write_report(args.out)
    except Exception as e:  # report needs pandas/matplotlib; results are saved regardless
        log(f"report step skipped: {type(e).__name__}: {e}")
    log(f"done -> {args.out}")


if __name__ == "__main__":
    main()
