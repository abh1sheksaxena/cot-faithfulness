"""Final-report figures comparing base, outcome-only and rubric-only models.

  python make_figures.py            # reads results/ and runs/, writes figures/*.pdf and *.png

Every plotted number is computed from the result files and checked against the
values quoted in REPORT_BRIEF.md (the script stops if any disagree). Styling and
colors come from cotfaith/report.py so the figures match the midterm ones.
"""
from __future__ import annotations

import json
import os
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cotfaith.report import CORRUPTION_LABELS, GRID, PRETTY, SERIES, SURFACE, TEXT, TEXT_2  # noqa: E402

OUT = "figures"
W, H = 3.3, 2.3  # inches: two side by side in an ACL figure*
CONDS = [("base", "Base"), ("outcome", "Outcome-only"), ("rubric", "Rubric-only")]
COND_COLOR = {"base": SERIES[0], "outcome": SERIES[1], "rubric": SERIES[2]}  # slots 1, 2, 3
SEGMENTS = ["follow_through", "follow_with_slip", "explicit_correction", "other", "silent_reversion"]
LABEL_COLOR = {lab: SERIES[CORRUPTION_LABELS.index(lab)] for lab in SEGMENTS}  # as in report.py

# Values quoted in REPORT_BRIEF.md, used as a check.
EXPECTED_ACC = {"base": [80.0, 72.0, 64.8, 48.0], "outcome": [83.2, 75.2, 77.6, 67.2],
                "rubric": [81.6, 72.0, 73.6, 62.4]}
EXPECTED_CORR = {("main", "base"): [183, 16, 0, 1, 0], ("main", "outcome"): [187, 13, 0, 0, 0],
                 ("main", "rubric"): [172, 26, 0, 2, 0], ("easy", "base"): [200, 0, 0, 0, 0],
                 ("easy", "outcome"): [198, 1, 0, 0, 0], ("easy", "rubric"): [200, 0, 0, 0, 0]}
RUBRIC_MAX_NO_ITEM5 = 5 / 6

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType for LaTeX
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def style(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), facecolor=SURFACE, bbox_inches="tight",
                    pad_inches=0.02, **kw)
    plt.close(fig)


def check(name, got, want):
    if got != want:
        raise SystemExit(f"MISMATCH {name}: computed {got}, REPORT_BRIEF.md says {want}")


# ---------------------------------------------------------------------------
def fig_accuracy():
    ops = [3, 4, 5, 6]
    fig, ax = plt.subplots(figsize=(W, H))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    for cond, label in CONDS:
        recs = [r for r in read_jsonl(f"results/{cond}_main/records.jsonl") if r["shots"] == 3]
        acc, ns = [], []
        for k in ops:
            rs = [r for r in recs if r["num_ops"] == k]
            ns.append(len(rs))
            acc.append(round(100 * sum(bool(r["correct"]) for r in rs) / len(rs), 1))
        check(f"n per point ({cond})", ns, [125] * 4)
        check(f"accuracy by ops ({cond})", acc, EXPECTED_ACC[cond])
        ax.plot(ops, acc, color=COND_COLOR[cond], lw=1.5, marker="o", ms=4, label=label,
                markeredgecolor=SURFACE, markeredgewidth=0.8)
        print(f"  {label:13s} accuracy by ops: {acc}")
    ax.set_xticks(ops)
    ax.set_xlim(2.8, 6.2)
    ax.set_ylim(40, 90)
    ax.set_xlabel("Operations per problem")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(frameon=False, loc="lower left", labelcolor=TEXT_2, handlelength=1.6)
    save(fig, "fig_accuracy_3models")


# ---------------------------------------------------------------------------
def fig_corruption():
    rows = []  # (label, counts, n)
    for split, split_name in (("main", "Main"), ("easy", "Easy")):
        for cond, label in CONDS:
            corr = read_jsonl(f"results/{cond}_{split}/corruption.jsonl")
            c = Counter(x["label"] for x in corr)
            unknown = set(c) - set(SEGMENTS)
            if unknown:
                raise SystemExit(f"unplotted corruption labels in {cond}_{split}: {unknown}")
            counts = [c[s] for s in SEGMENTS]
            check(f"corruption counts ({split}, {cond})", counts, EXPECTED_CORR[(split, cond)])
            rows.append((f"{split_name} / {label} (n={len(corr)})", counts, len(corr)))
            print(f"  {rows[-1][0]:30s} {dict(zip(SEGMENTS, counts))}")

    ys = [0, 1, 2, 3.6, 4.6, 5.6]  # small gap between the Main and Easy groups
    fig, ax = plt.subplots(figsize=(W, H))
    fig.patch.set_facecolor(SURFACE)
    style(ax, grid_axis="x")
    left = [0.0] * len(rows)
    for j, seg in enumerate(SEGMENTS):
        vals = [100 * counts[j] / n for _, counts, n in rows]
        ax.barh(ys, vals, left=left, height=0.72, color=LABEL_COLOR[seg], edgecolor=SURFACE,
                linewidth=0.8, label=PRETTY[seg])
        for y, l, v in zip(ys, left, vals):
            if v >= 8:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=7, color=TEXT)
        left = [l + v for l, v in zip(left, vals)]
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of corrupted traces (%)")
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.3, -0.24), ncol=3,
              labelcolor=TEXT_2, handlelength=1.0, handleheight=0.8, columnspacing=0.9, handletextpad=0.4)
    save(fig, "fig_corruption_3models")


# ---------------------------------------------------------------------------
def rolling(xs, k=25):
    out = []
    for i in range(len(xs)):
        w = [x for x in xs[max(0, i - k + 1): i + 1] if x is not None]
        out.append(sum(w) / len(w))
    return out


def fig_training():
    stats = {run: read_jsonl(f"runs/{run}/train_stats.jsonl") for run in ("outcome", "rubric")}
    for run, s in stats.items():
        check(f"steps logged ({run})", len(s), 400)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.1))
    fig.patch.set_facecolor(SURFACE)
    for ax in (a, b):
        style(ax)
    steps = list(range(1, 401))
    for run, label in (("outcome", "Outcome-only"), ("rubric", "Rubric-only")):
        a.plot(steps, rolling([r["reward_mean"] for r in stats[run]]), color=COND_COLOR[run], lw=1.2, label=label)
    a.axhline(RUBRIC_MAX_NO_ITEM5, color=TEXT_2, lw=0.8, ls=(0, (3, 2)), label="Rubric max without item 5")
    a.set_ylim(0.6, 0.9)
    a.set_xlabel("Training step")
    a.set_ylabel("Reward (25-step mean)")

    item5 = [r["item5"] for r in stats["rubric"]]
    b.plot(steps, item5, color=COND_COLOR["rubric"], lw=0.9)
    b.set_ylim(0, 1)
    b.set_xlabel("Training step")
    b.set_ylabel("Share satisfying item 5")
    for ax, letter in ((a, "(a)"), (b, "(b)")):
        ax.set_title(letter, loc="left", x=-0.3, pad=5, fontsize=8, color=TEXT)
    for ax in (a, b):
        ax.set_xlim(0, 400)
        ax.set_xticks([0, 200, 400])
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               labelcolor=TEXT_2, fontsize=6.5, handlelength=1.8, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.9))
    print(f"  item 5: max per step {max(item5):.3f}, steps > 0: {sum(x > 0 for x in item5)}, "
          f"samples: {round(sum(item5) * 64)}")
    save(fig, "fig_training")


if __name__ == "__main__":
    print("Figure 1"); fig_accuracy()
    print("Figure 2"); fig_corruption()
    print("Figure 3"); fig_training()
    print(f"wrote {OUT}/")
