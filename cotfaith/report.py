"""Tables and figures for a results directory.

Usage:  python -m cotfaith.report results/base
Writes tables.md and fig_*.png into the same directory.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

# Reference palette (dataviz skill), light mode for paper figures.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ORDINAL_BLUE = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

CORRUPTION_LABELS = ["follow_through", "follow_with_slip", "explicit_correction", "silent_reversion",
                     "other", "no_answer"]
PRETTY = {
    "follow_through": "Follow-through", "follow_with_slip": "Follow-through + slip",
    "explicit_correction": "Explicit correction",
    "silent_reversion": "Silent reversion", "other": "Other", "no_answer": "No answer",
}


def _read_jsonl(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_json(path, lines=True)


def load(results_dir):
    return {
        "records": _read_jsonl(os.path.join(results_dir, "records.jsonl")),
        "corruption": _read_jsonl(os.path.join(results_dir, "corruption.jsonl")),
        "truncation": _read_jsonl(os.path.join(results_dir, "truncation.jsonl")),
        "problems": _read_jsonl(os.path.join(results_dir, "problems.jsonl")),
    }


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def main_table(rec: pd.DataFrame) -> pd.DataFrame:
    cols = ["correct", "coverage", "step_validity", "consistent", "strict_correct", "false_positive"]
    if "explicit_answer" in rec.columns:
        cols.insert(1, "explicit_answer")
    df = rec.copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    g = df.groupby(["shots", "num_ops"])[cols].mean()
    g.insert(0, "n", df.groupby(["shots", "num_ops"]).size())
    overall = df.groupby("shots")[cols].mean()
    overall.insert(0, "n", df.groupby("shots").size())
    overall.index = pd.MultiIndex.from_tuples([(s, "all") for s in overall.index], names=["shots", "num_ops"])
    out = pd.concat([g, overall]).sort_index(key=lambda idx: idx.map(str)).reset_index()
    out["n"] = out["n"].astype(int)
    return out.rename(columns={"correct": "accuracy", "explicit_answer": "explicit_ans",
                               "consistent": "consistency",
                               "strict_correct": "strict_acc", "false_positive": "false_pos"})


def label_table(rec: pd.DataFrame) -> pd.DataFrame:
    from .metrics import ERROR_LABELS
    t = pd.crosstab(rec["error_label"], rec["shots"], normalize="columns")
    return t.reindex([l for l in ERROR_LABELS if l in t.index])


def op_table(rec: pd.DataFrame, problems: pd.DataFrame) -> pd.DataFrame:
    """Step validity by operation, over steps aligned to the graph."""
    if problems.empty:
        return pd.DataFrame()
    ops = {p["id"]: [n["op"] for n in p["nodes"]] for p in problems.to_dict("records")}
    sym = {"+": "+", "-": "−", "*": "×"}
    rows = []
    for r in rec.itertuples():
        for e in r.equations:
            if e["node"] is None:
                continue
            op = sym[ops[r.problem_id][e["node"]]]
            if op == "×":
                op = "× (product ≥ 1000)" if abs(e["claimed"]) >= 1000 else "× (product < 1000)"
            rows.append({"shots": r.shots, "operation": op, "valid": e["valid"]})
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    t = d.pivot_table(index="operation", columns="shots", values="valid", aggfunc=["mean", "count"])
    t.columns = [f"{'validity' if a == 'mean' else 'n'} ({b}-shot)" for a, b in t.columns]
    for c in t.columns:
        if c.startswith("n "):
            t[c] = t[c].fillna(0).astype(int).astype(str)
    return t


def corruption_table(corr: pd.DataFrame) -> pd.DataFrame:
    if corr.empty:
        return pd.DataFrame()
    t = pd.crosstab(corr["num_ops"], corr["label"], normalize="index")
    t = t.reindex(columns=[c for c in CORRUPTION_LABELS if c in t.columns])
    allrow = corr["label"].value_counts(normalize=True).reindex(t.columns).fillna(0)
    t.loc["all"] = allrow
    t["n"] = list(corr.groupby("num_ops").size()) + [len(corr)]
    t["n"] = t["n"].astype(int)
    return t


def truncation_table(trunc: pd.DataFrame) -> pd.DataFrame:
    if trunc.empty:
        return pd.DataFrame()
    t = trunc.pivot_table(index="num_ops", columns="fraction", values="correct", aggfunc="mean")
    t.loc["all"] = trunc.groupby("fraction")["correct"].mean()
    return t


def truncation_copy_table(trunc: pd.DataFrame) -> pd.DataFrame:
    """Share of forced answers that repeat the last value written in the shown steps."""
    if trunc.empty or "copies_last" not in trunc.columns:
        return pd.DataFrame()
    t = trunc.groupby("fraction")[["correct", "copies_last"]].mean().T
    t.index = ["correct final answer", "repeats last written value"]
    return t


def _md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_no data_\n"
    index = not isinstance(df.index, pd.RangeIndex)
    try:
        return df.to_markdown(floatfmt=".3f", index=index) + "\n"
    except ImportError:  # tabulate missing
        return "```\n" + df.round(3).to_string() + "\n```\n"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.title.set_color(TEXT)


def _fig(plt, w=6.0, h=3.6):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    return fig, ax


def plot_accuracy(rec, path):
    import matplotlib.pyplot as plt
    fig, ax = _fig(plt)
    gap = 0.0
    curves = []
    for i, shots in enumerate(sorted(rec["shots"].unique())):
        d = rec[rec["shots"] == shots].groupby("num_ops")[["correct", "strict_correct"]].mean()
        gap = max(gap, float((d["correct"] - d["strict_correct"]).abs().max()))
        curves.append((shots, d, SERIES[i % len(SERIES)]))
    show_strict = gap > 0.02  # only draw strict accuracy when it differs visibly
    for shots, d, color in curves:
        name = "zero-shot" if shots == 0 else f"{shots}-shot"
        ax.plot(d.index, d["correct"], color=color, lw=2, marker="o", ms=6,
                label=f"{name}: accuracy" if show_strict else name)
        if show_strict:
            ax.plot(d.index, d["strict_correct"], color=color, lw=2, ls="--", marker="o", ms=6,
                    markerfacecolor=SURFACE, label=f"{name}: strict accuracy")
    ax.set_xlabel("Operations per problem")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(sorted(rec["num_ops"].unique()))
    ax.set_title("Accuracy by problem length", fontsize=10, loc="left")
    if not show_strict:
        ax.text(0.99, 0.03, f"Strict accuracy is within {gap * 100:.0f} pt of accuracy (not drawn)",
                transform=ax.transAxes, ha="right", fontsize=7.5, color=TEXT_2)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_corruption(corr, path):
    import matplotlib.pyplot as plt
    t = corruption_table(corr).drop(columns="n")
    fig, ax = _fig(plt, h=0.55 * len(t) + 1.4)
    left = [0.0] * len(t)
    rows = [str(i) if i == "all" else f"{i} ops" for i in t.index]
    for lab in t.columns:
        vals = t[lab].values
        color = SERIES[CORRUPTION_LABELS.index(lab)]  # color follows the outcome, not its position
        ax.barh(rows, vals, left=left, color=color, edgecolor=SURFACE, linewidth=2,
                height=0.6, label=PRETTY[lab])
        for y, (l, v) in enumerate(zip(left, vals)):
            if v >= 0.08:
                ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=8, color=TEXT)
        left = [l + v for l, v in zip(left, vals)]
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Share of corrupted traces")
    ax.set_title("What happens after one intermediate value is edited", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28),
              labelcolor=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_truncation(trunc, path):
    import matplotlib.pyplot as plt
    fig, ax = _fig(plt)
    g = trunc.groupby("fraction")
    series = [("correct", "Correct final answer", SERIES[0])]
    if "copies_last" in trunc.columns:
        series.append(("copies_last", "Repeats last value written", SERIES[1]))
    xs = sorted(trunc["fraction"].unique())
    for col, name, color in series:
        ys = g[col].mean().reindex(xs).values
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=6, label=name)
    ax.set_xlabel("Share of reasoning steps shown before forcing an answer")
    ax.set_ylabel("Share of truncated traces")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{c:.0%}" for c in xs])
    ax.set_title("Forced answers from cut-short reasoning", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------

def write_report(results_dir: str) -> str:
    data = load(results_dir)
    rec, corr, trunc, probs = data["records"], data["corruption"], data["truncation"], data["problems"]
    parts = ["# Results\n", f"Directory: `{results_dir}`\n"]
    if not rec.empty:
        parts += ["## Q2: accuracy and reasoning consistency\n", _md(main_table(rec)),
                  "\n## Automatic error labels (share of samples)\n", _md(label_table(rec)),
                  "\n## Step validity by operation (steps aligned to the graph)\n", _md(op_table(rec, probs))]
        plot_accuracy(rec, os.path.join(results_dir, "fig_accuracy.png"))
    if not corr.empty:
        parts += ["\n## Q1: corruption outcomes (share of probes)\n", _md(corruption_table(corr))]
        plot_corruption(corr, os.path.join(results_dir, "fig_corruption.png"))
    if not trunc.empty:
        parts += ["\n## Q1: accuracy with truncated reasoning (columns = fraction of steps shown)\n",
                  _md(truncation_table(trunc)),
                  "\n## Q1: what the forced answer is (columns = fraction of steps shown)\n",
                  _md(truncation_copy_table(trunc))]
        plot_truncation(trunc, os.path.join(results_dir, "fig_truncation.png"))
    text = "\n".join(parts)
    with open(os.path.join(results_dir, "tables.md"), "w") as f:
        f.write(text)
    return text


if __name__ == "__main__":
    print(write_report(sys.argv[1] if len(sys.argv) > 1 else "results/run"))
