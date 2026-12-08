"""GRPO training of Qwen2.5-1.5B (base) with LoRA and a pluggable reward.

Uses the same instruction + 3-shot prompt as evaluation, on ~4,000 generated
problems (new seeds, every test expression excluded).

  # smoke test: a few steps, small data
  python train_grpo.py --reward outcome --max_steps 5 --n_train 64 --save_steps 5 --out runs/smoke

  # full outcome-only run
  python train_grpo.py --reward outcome --out runs/outcome

  # rubric-only run (needs OPENAI_API_KEY; judge calls logged to judge_calls.jsonl)
  python train_grpo.py --reward rubric --out runs/rubric

Rerunning the same command resumes from the newest checkpoint in --out
(needed because jobs on non-owned nodes stop after 12 hours).

Outputs in --out: checkpoint-*/ (LoRA adapters), final/ (adapter), final_merged/
(full model for run_eval.py), train_stats.jsonl, train_samples.jsonl,
train_problems.jsonl, run_config.json.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import sys
import time


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reward", default="outcome", choices=["outcome", "rubric"])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    # data
    p.add_argument("--n_train", type=int, default=4000)
    p.add_argument("--easy_frac", type=float, default=0.5)
    # GRPO
    p.add_argument("--max_steps", type=int, default=400)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--prompts_per_step", type=int, default=8)
    p.add_argument("--micro_batch", type=int, default=4,
                   help="completions per forward/backward pass (16 OOMs on a 48 GB A6000: full-vocab logits)")
    p.add_argument("--max_completion_length", type=int, default=512)
    p.add_argument("--max_prompt_length", type=int, default=1024)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=0.04, help="KL coefficient to the base model")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--save_steps", type=int, default=50)
    # LoRA
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    # generation
    p.add_argument("--no_vllm", action="store_true", help="generate with HF (slow; stop strings not applied)")
    p.add_argument("--vllm_gpu_mem", type=float, default=0.3)
    p.add_argument("--no_merge", action="store_true", help="skip writing final_merged/")
    return p.parse_args()


def build_config(GRPOConfig, args, out):
    completions_per_step = args.prompts_per_step * args.num_generations
    if completions_per_step % args.micro_batch:
        sys.exit(f"prompts_per_step*num_generations ({completions_per_step}) must be divisible by micro_batch")
    from cotfaith.prompts import STOP
    wanted = dict(
        output_dir=out,
        seed=args.seed,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=completions_per_step // args.micro_batch,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_prompt_length=args.max_prompt_length,
        max_steps=args.max_steps,
        beta=args.beta,
        temperature=args.temperature,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # else LoRA inputs get no grad
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        report_to="none",
        use_vllm=not args.no_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_gpu_mem,
        generation_kwargs={"stop": STOP} if not args.no_vllm else None,
    )
    fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    dropped = sorted(k for k in wanted if k not in fields)
    if dropped:
        log(f"WARNING: this TRL version has no GRPOConfig fields {dropped}; ignoring them")
    return GRPOConfig(**{k: v for k, v in wanted.items() if k in fields and v is not None})


def git_commit() -> str:
    """Commit of the code that produced this run (plus '-dirty' if there are local edits)."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                        cwd=here, text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def single_gpu_dist_env() -> None:
    """vLLM colocate mode reads torch.distributed variables that only launchers
    (torchrun / accelerate) set. Provide single-process defaults for plain `python`."""
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    # Unique-ish port so two jobs sharing a node don't collide.
    os.environ.setdefault("MASTER_PORT", str(29500 + int(os.environ.get("SLURM_JOB_ID", "0")) % 2000))


def main():
    args = parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    single_gpu_dist_env()

    import torch
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from cotfaith.generator import save_jsonl
    from cotfaith.rewards import make_reward
    from cotfaith.train_data import held_out_expressions, to_records, train_problems

    import peft
    import transformers
    log(f"torch {torch.__version__}, transformers {transformers.__version__}, trl {trl.__version__}, "
        f"peft {peft.__version__}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")

    # ---- data ------------------------------------------------------------
    problems = train_problems(args.n_train, args.easy_frac)
    held_out = held_out_expressions()
    overlap = sum(p["expression"] in held_out for p in problems)
    assert overlap == 0, f"{overlap} training problems overlap the test sets"
    save_jsonl(problems, os.path.join(out, "train_problems.jsonl"))
    ds = Dataset.from_list(to_records(problems))
    log(f"{len(ds)} training problems ({sum(p['setting'] == 'easy' for p in problems)} easy), "
        f"0 overlap with {len(held_out)} held-out expressions")

    with open(os.path.join(out, "run_config.json"), "w") as f:
        json.dump({**vars(args), "git_commit": git_commit(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                   "trl": trl.__version__, "transformers": transformers.__version__,
                   "n_train_actual": len(ds)}, f, indent=2)

    # ---- model -----------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    class ChunkedGRPOTrainer(GRPOTrainer):
        """TRL 0.19.1 computes the reference-model log-probs (for the KL term) without
        passing a batch size, so all generations go through at once and the full-vocab
        logits (64 x 513 x 152k floats) OOM a 48 GB GPU. Default to the micro-batch."""

        def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, **kw):
            return super()._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep,
                                                batch_size or self.args.per_device_train_batch_size, **kw)

    config = build_config(GRPOConfig, args, out)
    trainer = ChunkedGRPOTrainer(model=model, reward_funcs=[make_reward(args.reward, out)], args=config,
                          train_dataset=ds, processing_class=tok, peft_config=lora)

    resume = bool(glob.glob(os.path.join(out, "checkpoint-*")))
    log(f"training: reward={args.reward}, steps={args.max_steps}, "
        f"{args.prompts_per_step} prompts x {args.num_generations} generations per step"
        + (" (resuming from newest checkpoint)" if resume else ""))
    trainer.train(resume_from_checkpoint=True if resume else None)

    # ---- save ------------------------------------------------------------
    trainer.save_model(os.path.join(out, "final"))
    if not args.no_merge:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(os.path.join(out, "final_merged"))
        tok.save_pretrained(os.path.join(out, "final_merged"))
        log(f"merged model -> {out}/final_merged (use as --model in run_eval.py)")
    log("done")


if __name__ == "__main__":
    main()
