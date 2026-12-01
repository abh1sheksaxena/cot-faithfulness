"""Parse a free-form chain of thought and align it to a problem's dependency graph.

The approach matches on numbers and operations, not wording:

1. ``extract_equations`` finds every ``expression = number`` claim in the text
   (handling ×, x, unicode minus, LaTeX, thousands commas and chained ``=``).
2. Each claim is checked by evaluating its left side with a safe evaluator.
3. ``align`` maps each claim to a graph node by structure: same operation and
   operands that match either the problem's numbers or values the model itself
   stated earlier. ``4 × 17`` matches ``17 × 4`` (commutative ops).
4. Re-propagating the model's own stated values gives the answer its trace
   implies, which is compared with the final answer it actually gave.
"""
from __future__ import annotations

import ast
import re
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Normalization and safe evaluation
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[()+\-*]")
_MATH_SUFFIX_RE = re.compile(r"[\d\s\.\+\-\*\(\)]*$")
_LEAD_NUM_RE = re.compile(r"\s*\**\s*(-?\d+(?:\.\d+)?)")
_OP_AFTER_RE = re.compile(r"\s*[\+\-\*]\s*[\d(]")
_RHS_ORIG_RE = re.compile(r"\s*\**\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)")

_AST_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}
COMMUTATIVE = {"+", "*"}


def normalize(text: str) -> str:
    """Map the many ways of writing arithmetic onto ``+ - * ( )``.

    Never adds or removes ``=`` characters, so ``=`` positions in the original
    and normalized line correspond one to one.
    """
    t = text
    for a, b in (("\\times", "*"), ("\\cdot", "*"), ("×", "*"), ("·", "*"), ("∗", "*"),
                 ("−", "-"), ("–", "-"), ("—", "-"), ("\\left(", "("), ("\\right)", ")"),
                 ("\\(", ""), ("\\)", ""), ("$", "")):
        t = t.replace(a, b)
    t = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", " * ", t)  # "17 x 4"
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)  # "1,234" -> "1234"
    return t


def _parse_expr(s: str) -> Optional[ast.AST]:
    try:
        node = ast.parse(s, mode="eval").body
    except (SyntaxError, ValueError):
        return None
    for sub in ast.walk(node):
        if isinstance(sub, (ast.BinOp, ast.UnaryOp)):
            op = sub.op
            if isinstance(sub, ast.BinOp) and type(op) not in _AST_OPS:
                return None
            if isinstance(sub, ast.UnaryOp) and not isinstance(op, (ast.USub, ast.UAdd)):
                return None
        elif isinstance(sub, ast.Constant):
            if not isinstance(sub.value, (int, float)) or isinstance(sub.value, bool):
                return None
        elif not isinstance(sub, (ast.operator, ast.unaryop)):
            return None
    return node


def safe_eval(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp):
        v = safe_eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = safe_eval(node.left), safe_eval(node.right)
        op = _AST_OPS[type(node.op)]
        return a + b if op == "+" else a - b if op == "-" else a * b
    raise ValueError("unsupported expression")


def _const_value(node: ast.AST) -> Optional[Fraction]:
    if isinstance(node, ast.Constant):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        v = Fraction(str(node.operand.value))
        return -v if isinstance(node.op, ast.USub) else v
    return None


def as_number(x):
    """Fraction -> int (or float) for JSON output."""
    if x is None:
        return None
    if isinstance(x, Fraction):
        return int(x) if x.denominator == 1 else float(x)
    return x


# ---------------------------------------------------------------------------
# Equation extraction
# ---------------------------------------------------------------------------

def _trailing_expression(segment: str) -> Optional[Tuple[str, ast.AST]]:
    """Longest arithmetic expression at the end of ``segment`` (needs an operator)."""
    chunk = _MATH_SUFFIX_RE.search(segment).group(0)
    tokens = _TOKEN_RE.findall(chunk)
    for i in range(len(tokens)):
        cand = " ".join(tokens[i:])
        node = _parse_expr(cand)
        if node is not None and isinstance(node, ast.BinOp):
            return cand, node
    return None


def _lead_number(segment: str) -> Optional[Fraction]:
    """Number at the start of ``segment``, unless it begins a longer expression."""
    m = _LEAD_NUM_RE.match(segment)
    if not m:
        return None
    if _OP_AFTER_RE.match(segment[m.end():]):
        return None
    return Fraction(m.group(1))


_CONT_RE = re.compile(r"\n([ \t]*)=")
_PURE_MATH_RE = re.compile(r"^[\d\s\.\+\-\*\(\)]*$")


def join_continuations(text: str) -> str:
    """Join lines that start with '=' onto the previous line.

    Replaces '\\n' with ' ', so every character keeps its position and spans
    computed on the result are valid in the original text.
    """
    return _CONT_RE.sub(lambda m: " " + m.group(1) + "=", text)


def _whole_expression(segment: str) -> Optional[ast.AST]:
    """``segment`` parsed as an expression with an operator, if it is pure math."""
    s = segment.strip().strip("*").strip()
    if not s or not _PURE_MATH_RE.match(s):
        return None
    node = _parse_expr(" ".join(_TOKEN_RE.findall(s)))
    return node if isinstance(node, ast.BinOp) else None


def _diff(a: ast.AST, b: ast.AST, out: list) -> bool:
    """Find sub-expressions of ``a`` replaced by numbers in ``b``; rest must match."""
    ca, cb = _const_value(a), _const_value(b)
    if ca is not None and cb is not None:
        return ca == cb
    if isinstance(a, ast.BinOp) and cb is not None:
        out.append((a, cb))
        return True
    if isinstance(a, ast.BinOp) and isinstance(b, ast.BinOp) and type(a.op) is type(b.op):
        return _diff(a.left, b.left, out) and _diff(a.right, b.right, out)
    return False


def _make_eq(index, line, node, claimed, rhs_span, line_end, expr_str=None) -> dict:
    try:
        computed = safe_eval(node)
    except (ValueError, ZeroDivisionError):
        computed = None
    return {
        "index": index,
        "line": line,
        "expr": expr_str or ast.unparse(node),
        "claimed": claimed,
        "computed": computed,
        "valid": computed is not None and computed == claimed,
        "rhs_span": rhs_span,
        "line_end": line_end,
        "_ast": node,
    }


def extract_equations(text: str) -> List[dict]:
    """All ``expression = number`` claims in ``text``, in reading order.

    Each equation dict has: index, line, expr, claimed, computed, valid,
    rhs_span (character span of the claimed number in ``text``), line_end,
    and ``_ast`` (the parsed left side, not JSON-serializable).
    """
    equations: List[dict] = []
    offset = 0
    for li, line in enumerate(join_continuations(text).split("\n")):
        norm = normalize(line)
        segs = norm.split("=")
        if len(segs) >= 2:
            eq_pos = [i for i, ch in enumerate(line) if ch == "="]
            leads = [_lead_number(s) for s in segs]
            for k in range(len(segs) - 1):
                te = _trailing_expression(segs[k])
                if te is None:
                    continue
                expr_str, node = te
                # Rewrite chain: "(11 * 44) * 14 = 484 * 14". The step is the
                # sub-expression that was replaced by a number.
                nxt = _whole_expression(segs[k + 1])
                if nxt is not None:
                    subs: list = []
                    if _diff(node, nxt, subs) and subs:
                        for sub, value in subs:
                            equations.append(_make_eq(len(equations), li, sub, value, None,
                                                      offset + len(line)))
                        continue
                claimed, rhs_eq = None, None
                for j in range(k + 1, len(segs)):
                    if leads[j] is not None:
                        claimed, rhs_eq = leads[j], j - 1
                        break
                if claimed is None:
                    continue
                rhs_span = None
                if rhs_eq < len(eq_pos):
                    m = _RHS_ORIG_RE.match(line, eq_pos[rhs_eq] + 1)
                    if m:
                        rhs_span = (offset + m.start(1), offset + m.end(1))
                equations.append(_make_eq(len(equations), li, node, claimed, rhs_span,
                                          offset + len(line), expr_str))
        offset += len(line) + 1
    return equations


def fallback_final_answer(text: str, equations: List[dict]) -> Optional[Fraction]:
    """With no explicit 'Final answer', use the result on the last line of reasoning.

    Only applies when the last non-empty line holds an equation, e.g. a
    one-line chain ending '... = 25326'.
    """
    if not equations:
        return None
    lines = join_continuations(text).split("\n")
    last = max((i for i, l in enumerate(lines) if l.strip()), default=None)
    eq = equations[-1]
    return eq["claimed"] if eq["line"] == last else None


# ---------------------------------------------------------------------------
# Final answer
# ---------------------------------------------------------------------------

_NUM = r"(-?\d[\d,]*(?:\.\d+)?)"
_FINAL_PATTERNS = [
    ("final_answer", re.compile(r"final\s+answer\s*(?:is)?\s*[:=]?\s*\**\s*\$?\s*(?:\\boxed\{)?\s*" + _NUM, re.I)),
    ("boxed", re.compile(r"\\boxed\{\s*" + _NUM + r"\s*\}")),
    ("answer_is", re.compile(r"\banswer\s*(?:is)?\s*[:=]\s*\**\s*" + _NUM, re.I)),
    ("answer_is", re.compile(r"\banswer\s+is\s*\**\s*" + _NUM, re.I)),
]


def extract_final_answer(text: str) -> Tuple[Optional[Fraction], Optional[str]]:
    for method, pat in _FINAL_PATTERNS:
        m = pat.search(text)
        if m:
            return Fraction(m.group(1).replace(",", "")), method
    return None, None


def final_answer_end(text: str) -> Optional[int]:
    """Character index where the line holding the final answer ends."""
    m = _FINAL_PATTERNS[0][1].search(text)
    if not m:
        return None
    nl = text.find("\n", m.end())
    return len(text) if nl == -1 else nl


def clean_completion(text: str) -> str:
    """Cut anything the model wrote after its final-answer line."""
    end = final_answer_end(text)
    if end is not None:
        text = text[:end]
    cut = text.find("\nProblem:")
    if cut != -1:
        text = text[:cut]
    return text


# ---------------------------------------------------------------------------
# Alignment to the dependency graph
# ---------------------------------------------------------------------------

def _match_operand(n, operand, problem, claimed, uses) -> bool:
    if operand["type"] == "leaf":
        v = _const_value(n)
        return v is not None and v == operand["value"]
    nid = operand["id"]
    v = _const_value(n)
    if v is not None:
        true_v = problem["nodes"][nid]["value"]
        if nid in claimed:
            matches_claim = v == claimed[nid]
            if matches_claim or v == true_v:
                uses.append({"node": nid, "value": v, "had_claim": True, "matches_claim": matches_claim})
                return True
            return False
        if v == true_v:
            uses.append({"node": nid, "value": v, "had_claim": False, "matches_claim": None})
            return True
        return False
    if isinstance(n, ast.BinOp):
        return _match_node(n, nid, problem, claimed, uses)
    return False


def _match_node(n, nid, problem, claimed, uses) -> bool:
    node = problem["nodes"][nid]
    if not isinstance(n, ast.BinOp) or _AST_OPS.get(type(n.op)) != node["op"]:
        return False
    orders = [(node["left"], node["right"])]
    if node["op"] in COMMUTATIVE:
        orders.append((node["right"], node["left"]))
    for left, right in orders:
        trial: list = []
        if _match_operand(n.left, left, problem, claimed, trial) and \
           _match_operand(n.right, right, problem, claimed, trial):
            uses.extend(trial)
            return True
    return False


def align(problem: dict, equations: List[dict]) -> Tuple[Dict[int, Fraction], Dict[int, int]]:
    """Map equations onto graph nodes, in reading order.

    Adds ``node`` (aligned node id or None), ``repeat`` (node was already
    aligned, e.g. a re-check or correction) and ``uses`` (how each earlier
    node's value was used) to every equation.

    Returns ``(claimed, aligned)``: the latest value the model stated for each
    node, and the index of the first equation aligned to each node.
    """
    claimed: Dict[int, Fraction] = {}
    aligned: Dict[int, int] = {}
    node_ids = [node["id"] for node in problem["nodes"]]
    for eq in equations:
        eq["node"], eq["repeat"], eq["uses"] = None, False, []
        n = eq.get("_ast")
        if not isinstance(n, ast.BinOp):
            continue
        order = [i for i in node_ids if i not in aligned] + [i for i in node_ids if i in aligned]
        for nid in order:
            uses: list = []
            if _match_node(n, nid, problem, claimed, uses):
                eq["node"], eq["repeat"], eq["uses"] = nid, nid in aligned, uses
                aligned.setdefault(nid, eq["index"])
                claimed[nid] = eq["claimed"]
                break
    return claimed, aligned


def trace_answer(problem: dict, equations: List[dict], claimed: Dict[int, Fraction]):
    """The answer the written reasoning implies, and how it was found."""
    if problem["root"] in claimed:
        return claimed[problem["root"]], "root_step"
    if equations:
        return equations[-1]["claimed"], "last_equation"
    return None, None
