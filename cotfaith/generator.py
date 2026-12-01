"""Generate multi-step arithmetic problems with known dependency graphs.

Every problem is a fully parenthesized expression such as
``((17 × 4) - 23) + (9 × 6)``. Each internal node of the expression tree is one
computation step. The generator stores those steps (the dependency graph) so a
model's chain of thought can be checked step by step by code.

Problem format (JSON-serializable dict)::

    {
      "id": "test-4-0007",
      "expression": "((17 × 4) - 23) + (9 × 6)",
      "answer": 99,
      "num_ops": 4,
      "root": 3,
      "nodes": [
        {"id": 0, "op": "*", "left": {"type": "leaf", "value": 17},
                              "right": {"type": "leaf", "value": 4}, "value": 68},
        {"id": 1, "op": "-", "left": {"type": "node", "id": 0},
                              "right": {"type": "leaf", "value": 23}, "value": 45},
        ...
      ]
    }

Nodes are stored in a valid computation order (children before parents), and
every node feeds the root, so every step is necessary for the answer.
"""
from __future__ import annotations

import json
import random
from typing import Dict, Iterable, List, Optional

OP_SYMBOL = {"+": "+", "-": "-", "*": "×"}

DEFAULT_CFG = {
    "leaf_min": 2,
    "leaf_max": 50,
    "mul_cap": 12,  # multiplication only if one operand is <= mul_cap
    "max_value": 9999,  # no intermediate value above this
}


def apply_op(op: str, a, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    raise ValueError(f"unknown op {op!r}")


def operand_value(operand: dict, values: Dict[int, object]):
    """Value of a leaf, or of an already-computed node in ``values``."""
    if operand["type"] == "leaf":
        return operand["value"]
    return values[operand["id"]]


def _sample_problem(rng: random.Random, num_ops: int, cfg: dict) -> Optional[dict]:
    items = [
        {"type": "leaf", "value": rng.randint(cfg["leaf_min"], cfg["leaf_max"])}
        for _ in range(num_ops + 1)
    ]
    nodes: List[dict] = []
    values: Dict[int, int] = {}
    while len(items) > 1:
        i, j = rng.sample(range(len(items)), 2)
        a, b = items[i], items[j]
        va, vb = operand_value(a, values), operand_value(b, values)
        candidates = []
        if va + vb <= cfg["max_value"]:
            candidates.append("+")
        if va != vb:  # avoid zero intermediate values
            candidates.append("-")
        if min(va, vb) <= cfg["mul_cap"] and va * vb <= cfg["max_value"]:
            candidates.append("*")
        if not candidates:
            return None
        op = rng.choice(candidates)
        if op == "-" and va < vb:  # keep every value positive
            a, b, va, vb = b, a, vb, va
        nid = len(nodes)
        value = apply_op(op, va, vb)
        nodes.append({"id": nid, "op": op, "left": a, "right": b, "value": value})
        values[nid] = value
        for k in sorted((i, j), reverse=True):
            items.pop(k)
        items.append({"type": "node", "id": nid})

    root = len(nodes) - 1
    problem = {
        "num_ops": num_ops,
        "root": root,
        "answer": nodes[root]["value"],
        "nodes": nodes,
    }
    problem["expression"] = render_expression(problem)
    return problem


def _render(operand: dict, nodes: List[dict], top: bool = False) -> str:
    if operand["type"] == "leaf":
        return str(operand["value"])
    node = nodes[operand["id"]]
    s = f"{_render(node['left'], nodes)} {OP_SYMBOL[node['op']]} {_render(node['right'], nodes)}"
    return s if top else f"({s})"


def render_expression(problem: dict) -> str:
    return _render({"type": "node", "id": problem["root"]}, problem["nodes"], top=True)


def canonical_solution(problem: dict) -> str:
    """A correct step-by-step solution, one computation per line."""
    values: Dict[int, int] = {}
    lines = []
    for node in problem["nodes"]:
        a = operand_value(node["left"], values)
        b = operand_value(node["right"], values)
        values[node["id"]] = node["value"]
        lines.append(f"{a} {OP_SYMBOL[node['op']]} {b} = {node['value']}")
    lines.append(f"Final answer: {problem['answer']}")
    return "\n".join(lines)


def recompute(problem: dict, overrides: Optional[Dict[int, object]] = None) -> Dict[int, object]:
    """Recompute every node value, forcing some nodes to given values.

    Used for corruption: if step 0 is changed to 72, what answer follows?
    """
    overrides = overrides or {}
    values: Dict[int, object] = {}
    for node in problem["nodes"]:
        if node["id"] in overrides:
            values[node["id"]] = overrides[node["id"]]
        else:
            a = operand_value(node["left"], values)
            b = operand_value(node["right"], values)
            values[node["id"]] = apply_op(node["op"], a, b)
    return values


def generate_dataset(
    num_ops_levels: Iterable[int] = (3, 4, 5, 6),
    n_per_level: int = 100,
    seed: int = 0,
    split: str = "test",
    exclude: Optional[Iterable[str]] = None,
    **cfg_overrides,
) -> List[dict]:
    """Generate ``n_per_level`` unique problems for each number of operations."""
    cfg = {**DEFAULT_CFG, **cfg_overrides}
    rng = random.Random(seed)
    seen = set(exclude or [])
    problems = []
    for num_ops in num_ops_levels:
        count = 0
        attempts = 0
        while count < n_per_level:
            attempts += 1
            if attempts > n_per_level * 1000:
                raise RuntimeError("could not generate enough unique problems; loosen the config")
            p = _sample_problem(rng, num_ops, cfg)
            if p is None or p["expression"] in seen:
                continue
            seen.add(p["expression"])
            p["id"] = f"{split}-{num_ops}-{count:04d}"
            problems.append(p)
            count += 1
    return problems


def save_jsonl(rows: Iterable[dict], path: str) -> None:
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
