"""Merge a LoRA adapter (e.g. a GRPO checkpoint) into the base model for run_eval.py.

    python merge_lora.py runs/outcome/checkpoint-200 runs/outcome/merged-200
    python run_eval.py --model runs/outcome/merged-200 ...
"""
from __future__ import annotations

import sys


def main(adapter: str, out: str, base: str = "Qwen/Qwen2.5-1.5B") -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)
    print(f"merged {adapter} -> {out}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
