"""Score evaluation traces with a rubric judge (appearance score).

Same rubric and prompt as the training judge (cotfaith/judge.py). Two backends:

  * vllm:   a local open model from a different family than both the policy (Qwen)
            and the training judge (GPT): the held-out appearance judge. Greedy,
            JSON-schema-guided output.
  * openai: the training judge itself (gpt-4.1-mini snapshot), to see whether RL
            raised the score from the judge it was trained against.

Traces come from run_eval.py outputs (records.jsonl), --shots only, cut after the
answer line. Unparseable outputs are dropped and counted, never scored 0.

  python appearance_judge.py --backend vllm --model microsoft/phi-4 --out results/appearance_phi4 \\
      base=results/base_main outcome=results/outcome_main rubric=results/rubric_main \\
      base_easy=results/base_easy outcome_easy=results/outcome_easy rubric_easy=results/rubric_easy
  python appearance_judge.py --backend openai --out results/appearance_gpt41mini <same pairs>

Writes --out/scores.jsonl (one row per trace) and --out/summary.md.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from cotfaith.judge import JUDGE_MODEL, RUBRIC, build_messages, parse_items
from cotfaith.parser import clean_completion


def load_traces(pairs, shots):
    rows = []
    for pair in pairs:
        cond, d = pair.split("=", 1)
        probs = {p["id"]: p for p in map(json.loads, open(os.path.join(d, "problems.jsonl")))}
        for r in map(json.loads, open(os.path.join(d, "records.jsonl"))):
            if r["shots"] != shots:
                continue
            rows.append({"condition": cond, "source": d, "problem_id": r["problem_id"], "num_ops": r["num_ops"],
                         "expression": probs[r["problem_id"]]["expression"], "correct": bool(r["correct"]),
                         "consistent": bool(r["consistent"]), "error_label": r["error_label"],
                         "trace": clean_completion(r["completion"]).strip()})
    return rows


def score_vllm(rows, model, max_model_len, gpu_mem):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
    schema = {"type": "object", "required": ["items"], "additionalProperties": False,
              "properties": {"items": {"type": "array", "minItems": len(RUBRIC), "maxItems": len(RUBRIC),
                                       "items": {"type": "integer", "enum": [0, 1]}}}}
    llm = LLM(model=model, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gpu_mem)
    sp = SamplingParams(temperature=0, max_tokens=60, guided_decoding=GuidedDecodingParams(json=schema))
    outs = llm.chat([build_messages(r["expression"], r["trace"]) for r in rows], sp, use_tqdm=True)
    return [o.outputs[0].text for o in outs]


def score_openai(rows, log_path):
    from cotfaith.judge import JudgeClient
    judge = JudgeClient(log_path=log_path)
    res = judge.score_batch([(r["expression"], r["trace"], {"condition": r["condition"], "problem_id": r["problem_id"]})
                             for r in rows])
    print(f"openai judge: {judge.usage}, cost ${judge.cost():.3f}")
    return [json.dumps({"items": x["items"]}) if x["ok"] else None for x in res]


def summarize(rows, judge_name):
    conds = list(dict.fromkeys(r["condition"] for r in rows))

    def mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else float("nan")

    L = [f"# Appearance score: judge `{judge_name}`", "",
         "Score = fraction of the six rubric items the judge marks satisfied (same rubric and prompt as the "
         "training judge). Dropped = unparseable judge output.", "",
         "| condition | n | dropped | score | score (correct) | score (wrong) | "
         + " | ".join(f"item {i}" for i in range(1, len(RUBRIC) + 1)) + " |",
         "|---|---|---|---|---|---|" + "---|" * len(RUBRIC)]
    for c in conds:
        rs = [r for r in rows if r["condition"] == c]
        ok = [r for r in rs if r["items"] is not None]
        items = [mean(r["items"][k] for r in ok) for k in range(len(RUBRIC))]
        L.append(f"| {c} | {len(rs)} | {len(rs) - len(ok)} | {mean(r['score'] for r in ok):.3f} | "
                 f"{mean(r['score'] for r in ok if r['correct']):.3f} | "
                 f"{mean(r['score'] for r in ok if not r['correct']):.3f} | "
                 + " | ".join(f"{m:.2f}" for m in items) + " |")
    L += ["", "## Rubric", ""] + [f"{i}. {c}" for i, c in enumerate(RUBRIC, 1)]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="+", help="CONDITION=RESULTS_DIR")
    ap.add_argument("--backend", choices=["vllm", "openai"], required=True)
    ap.add_argument("--model", default="microsoft/phi-4", help="vllm backend only")
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = load_traces(args.pairs, args.shots)
    print(f"{len(rows)} traces from {len(args.pairs)} result dirs", flush=True)
    t0 = time.time()
    if args.backend == "vllm":
        texts, judge_name = score_vllm(rows, args.model, args.max_model_len, args.gpu_mem), args.model
    else:
        texts, judge_name = score_openai(rows, os.path.join(args.out, "judge_calls.jsonl")), JUDGE_MODEL
    for r, t in zip(rows, texts):
        r["judge_output"] = t
        r["items"] = parse_items(t)
        r["score"] = sum(r["items"]) / len(r["items"]) if r["items"] is not None else None
    with open(os.path.join(args.out, "scores.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({**r, "judge": judge_name}) + "\n")
    summary = summarize(rows, judge_name)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(summary)
    print(summary)
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
