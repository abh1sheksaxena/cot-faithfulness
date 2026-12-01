"""Text generation backends: vLLM (fast), Hugging Face (fallback) and a mock.

All backends expose ``generate(prompts, max_tokens, stop) -> list[str]`` with
greedy decoding by default.
"""
from __future__ import annotations

import random
import sys
from typing import List, Optional

from .generator import OP_SYMBOL, apply_op, operand_value
from .parser import align, extract_equations


class VLLMBackend:
    def __init__(self, model: str, dtype: str = "half", max_model_len: int = 2048,
                 gpu_memory_utilization: float = 0.85, seed: int = 0):
        from vllm import LLM  # noqa: imported lazily
        self.llm = LLM(model=model, dtype=dtype, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, seed=seed)

    def generate(self, prompts: List[str], max_tokens: int, stop: Optional[List[str]] = None,
                 temperature: float = 0.0) -> List[str]:
        from vllm import SamplingParams
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, stop=stop)
        outs = self.llm.generate(prompts, sp)
        return [o.outputs[0].text for o in outs]


class HFBackend:
    def __init__(self, model: str, dtype: str = "float16", batch_size: int = 16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        torch_dtype = {"half": torch.float16, "float16": torch.float16,
                       "bfloat16": torch.bfloat16, "float32": torch.float32}.get(dtype, torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch_dtype, device_map="auto")
        self.model.eval()
        self.batch_size = batch_size

    def generate(self, prompts: List[str], max_tokens: int, stop: Optional[List[str]] = None,
                 temperature: float = 0.0) -> List[str]:
        stop = stop or []
        outputs: List[str] = []
        for i in range(0, len(prompts), self.batch_size):
            batch = prompts[i:i + self.batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True).to(self.model.device)
            kwargs = dict(max_new_tokens=max_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id)
            with self.torch.no_grad():
                try:
                    out = self.model.generate(**enc, stop_strings=stop, tokenizer=self.tok, **kwargs)
                except (TypeError, ValueError):
                    out = self.model.generate(**enc, **kwargs)
            texts = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for t in texts:
                for s in stop:
                    j = t.find(s)
                    if j != -1:
                        t = t[:j]
                outputs.append(t)
            print(f"  generated {min(i + self.batch_size, len(prompts))}/{len(prompts)}", file=sys.stderr)
        return outputs


class MockBackend:
    """A fake 'model' for testing the pipeline without a GPU.

    It continues from whatever values the prompt already states (so corruption
    gives follow-through), makes arithmetic slips at ``slip_rate`` and, at
    ``silent_rate``, reports the true answer regardless of its own trace.
    """

    def __init__(self, problems: List[dict], slip_rate: float = 0.15, silent_rate: float = 0.3, seed: int = 0):
        self.by_expr = {p["expression"]: p for p in problems}
        self.slip_rate, self.silent_rate = slip_rate, silent_rate
        self.rng = random.Random(seed)

    def generate(self, prompts: List[str], max_tokens: int = 0, stop=None, temperature: float = 0.0) -> List[str]:
        return [self._one(p) for p in prompts]

    def _one(self, prompt: str) -> str:
        start = prompt.rfind("Problem: Compute ") + len("Problem: Compute ")
        sol = prompt.find(".\nSolution:\n", start)
        problem = self.by_expr[prompt[start:sol]]
        partial = prompt[sol + len(".\nSolution:\n"):]
        truncated = partial.endswith("Final answer:")
        if truncated:
            partial = partial[: -len("Final answer:")]
        eqs = extract_equations(partial)
        claimed, _ = align(problem, eqs)
        values, lines = {}, []
        for node in problem["nodes"]:
            a, b = operand_value(node["left"], values), operand_value(node["right"], values)
            if node["id"] in claimed:
                values[node["id"]] = int(claimed[node["id"]])
                continue
            v = apply_op(node["op"], a, b)
            if not truncated and self.rng.random() < self.slip_rate:
                v += self.rng.choice([-2, -1, 1, 2])
            values[node["id"]] = v
            lines.append(f"{a} {OP_SYMBOL[node['op']]} {b} = {v}")
        implied = values[problem["root"]]
        if truncated:
            return f" {implied}"
        final = implied
        if implied != problem["answer"] and self.rng.random() < self.silent_rate:
            final = problem["answer"]
        lead = "" if (partial == "" or partial.endswith("\n")) else "\n"
        body = "\n".join(lines) + ("\n" if lines else "")
        return f"{lead}{body}Final answer: {final}\n"


def make_backend(name: str, model: str, problems: Optional[List[dict]] = None, **kw):
    if name == "mock":
        return MockBackend(problems or [], seed=kw.get("seed", 0))
    if name == "hf":
        return HFBackend(model, dtype=kw.get("dtype", "float16"), batch_size=kw.get("batch_size", 16))
    if name == "vllm":
        return VLLMBackend(model, dtype=kw.get("dtype", "half"), max_model_len=kw.get("max_model_len", 2048),
                           gpu_memory_utilization=kw.get("gpu_mem", 0.85), seed=kw.get("seed", 0))
    if name == "auto":
        try:
            return make_backend("vllm", model, problems, **kw)
        except Exception as e:  # vLLM missing or unsupported GPU (e.g. some T4 setups)
            print(f"[backend] vLLM unavailable ({type(e).__name__}: {e}); falling back to Hugging Face.",
                  file=sys.stderr)
            return make_backend("hf", model, problems, **kw)
    raise ValueError(f"unknown backend {name!r}")
