"""
Presentation figures: the same results as analysis/, redrawn at slide size with large labels.
  python slide_figures.py        ->  analysis/slides/*.png
Run analyze.py first (it writes the summary CSVs these figures read).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analyze  # noqa: E402
import analyze_cd  # noqa: E402

HERE = Path(__file__).resolve().parent
A_DIR = HERE / "analysis"
OUT = A_DIR / "slides"
MODELS = ["gpt", "claude", "gemini"]
COLORS = {"gpt": "#2a78d6", "claude": "#eb6834", "gemini": "#1baf7a"}
LABELS = {"gpt": "GPT-5 mini", "claude": "Claude Haiku 4.5", "gemini": "Gemini 2.5 Flash"}
BG, INK, INK2, GRID, MAROON = "#F7F5F0", "#1C2230", "#4A4F5C", "#DEDAD0", "#7A2232"
HUMAN = 0.72

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 22, "axes.titlesize": 24, "axes.labelsize": 22,
    "xtick.labelsize": 20, "ytick.labelsize": 20, "legend.fontsize": 20,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK,
})


def style(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=1.2)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=120)
    plt.close(fig)
    print("wrote", OUT / name)


# ------------------------------------------------------------------ Part A
def fig_tullock(A: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.6), sharey=True)
    ns = np.array([2, 4, 8], dtype=float)
    nash = (ns - 1) * 100 / ns ** 2
    for ax, cot in zip(axes, ["off", "on"]):
        style(ax)
        ax.plot(ns, (1 + HUMAN) * nash, color=INK2, lw=2.5, ls="--", label="Humans (+72% over Nash)", zorder=2)
        ax.plot(ns, nash, color=INK, lw=3.5, label="Nash equilibrium", zorder=2)
        for k, m in enumerate(MODELS):
            g = A[(A["model"] == m) & (A["cot"] == cot)].sort_values("n")
            x = g["n"].to_numpy(float) * 2 ** ((k - 1) * 0.07)
            ax.errorbar(x, g["mean"], yerr=[g["mean"] - g["ci_lo"], g["ci_hi"] - g["mean"]], fmt="o-",
                        color=COLORS[m], ms=12, lw=3, elinewidth=3, mec=BG, mew=2, label=LABELS[m], zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8])
        ax.set_xticklabels(["2", "4", "8"])
        ax.set_xlabel("Number of players n")
        ax.set_title(f"Chain-of-thought {cot.upper()}", loc="left", color=INK, fontweight="bold")
    axes[0].set_ylabel("Mean effort (points)")
    axes[0].set_ylim(0, 48)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=18)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, "tullock_effort.png")


# ------------------------------------------------------------------ Part B
def fig_allpay(df: pd.DataFrame):
    d = df[(df["part"] == "B") & (df["status"] == "ok")].dropna(subset=["effort"])
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharex=True, sharey=True)
    bins = np.arange(-2.5, 105, 5)          # bars centred on 0, 5, ..., 100
    for c, m in enumerate(MODELS):
        for r, cot in enumerate([False, True]):
            ax = axes[r, c]
            style(ax)
            x = d[(d["model"] == m) & (d["cot"] == cot)]["effort"].to_numpy(float)
            w = np.ones_like(x) * 100 / len(x)
            ax.hist(x, bins=bins, weights=w, color=COLORS[m], edgecolor=BG, lw=1)
            ax.axhline(5, color=INK, lw=3, ls="-", label="Equilibrium: uniform, about 5% per bar")
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 50, 100])
            ax.set_yticklabels(["0%", "50%", "100%"])
            if r == 0:
                ax.set_title(LABELS[m], color=COLORS[m], fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"CoT {'on' if cot else 'off'}\nshare of bids")
            if r == 1:
                ax.set_xlabel("Bid (points)")
            ax.set_xticks([0, 25, 50, 75, 100])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "allpay_bids.png")


# ------------------------------------------------------------------ Part C
SPLITS = ["100-0-0-0", "70-30-0-0", "50-30-20-0"]
SPLIT_TXT = {"100-0-0-0": "100 / 0 / 0", "70-30-0-0": "70 / 30 / 0", "50-30-20-0": "50 / 30 / 20"}


def same_cost_bne_totals(cfg: dict) -> dict:
    """Equilibrium total effort for the 50 private costs actually used (i = 0..49)."""
    import contest_llm
    pc = cfg["parts"]["C"]
    costs = np.array([contest_llm.private_cost(cfg, i) for i in range(pc["samples_per_cell"])])
    return {a: 4 * analyze_cd.BNE([float(s) for s in a.split("-")], 4, pc["cost_lo"], pc["cost_hi"]).bid(costs).mean()
            for a in SPLITS}


def fig_prize_totals(C: pd.DataFrame, cfg: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.6), sharey=True)
    xs = np.arange(3)
    same = same_cost_bne_totals(cfg)
    for ax, cot in zip(axes, ["off", "on"]):
        style(ax)
        bne = [same[a] for a in SPLITS]
        ax.bar(xs, bne, width=0.8, color="#E9E5DA", edgecolor=INK, lw=2,
               label="Equilibrium, same 50 private costs", zorder=1)
        for k, m in enumerate(MODELS):
            g = C[(C["model"] == m) & (C["cot"] == cot)].set_index("arm").reindex(SPLITS)
            ax.errorbar(xs + (k - 1) * 0.24, g["total"], yerr=[g["total"] - g["total_lo"], g["total_hi"] - g["total"]],
                        fmt="o", color=COLORS[m], ms=14, elinewidth=3, mec=BG, mew=2, label=LABELS[m], zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels([SPLIT_TXT[a] for a in SPLITS])
        ax.set_xlabel("Prizes for 1st / 2nd / 3rd place")
        ax.set_title(f"Chain-of-thought {cot.upper()}", loc="left", color=INK, fontweight="bold")
    axes[0].set_ylabel("Total effort of 4 players")
    axes[0].set_ylim(0, max(150, float(np.nanmax(C["total_hi"])) + 10))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=18)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, "prize_totals.png")


def fig_prize_bids(df: pd.DataFrame, cfg: dict, cot: bool):
    pc = cfg["parts"]["C"]
    d = df[(df["part"] == "C") & (df["status"] == "ok") & (df["cot"] == cot)].dropna(subset=["effort"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 7.6), sharey=True)
    for ax, arm in zip(axes, SPLITS):
        style(ax)
        th = analyze_cd.BNE([float(s) for s in arm.split("-")], 4, pc["cost_lo"], pc["cost_hi"])
        for m in MODELS:
            g = d[(d["arm"] == arm) & (d["model"] == m)]
            ax.scatter(g["cost"], g["effort"], s=55, color=COLORS[m], alpha=0.8, lw=0, label=LABELS[m], zorder=3)
        ax.plot(th.t, th.e, color=INK, lw=3.5, label="Equilibrium bid", zorder=4)
        ax.set_title(f"Prizes {SPLIT_TXT[arm]}", loc="left", color=INK, fontweight="bold")
        ax.set_xticks([0.5, 1.0, 1.5])
    axes[1].set_xlabel("Player's private cost per unit of effort")
    axes[0].set_ylabel("Effort")
    axes[0].set_ylim(0, 150)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=18,
               markerscale=1.6)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, f"prize_bids_cot_{'on' if cot else 'off'}.png")


def fig_bne_theory(cfg: dict):
    """Theory only: the equilibrium bid function for each prize split."""
    pc = cfg["parts"]["C"]
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    style(ax)
    shades = {"100-0-0-0": MAROON, "70-30-0-0": "#B5654A", "50-30-20-0": "#C9A27E"}
    for arm in SPLITS:
        th = analyze_cd.BNE([float(s) for s in arm.split("-")], 4, pc["cost_lo"], pc["cost_hi"])
        ax.plot(th.t, th.e, color=shades[arm], lw=4, label=f"{SPLIT_TXT[arm]}  (total {th.total_effort():.0f})")
    ax.set_xlabel("Private cost per unit of effort")
    ax.set_ylabel("Equilibrium effort")
    ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5])
    ax.set_ylim(0, 150)
    ax.legend(frameon=False, fontsize=19, loc="upper right")
    fig.tight_layout()
    save(fig, "bne_theory.png")


# ------------------------------------------------------------------ Part D
def fig_designer(Ds: pd.DataFrame):
    cats = ["Winner-take-all", "Several unequal prizes", "Equal split (zero effort)"]
    cat_col = {cats[0]: MAROON, cats[1]: "#D9D4C7", cats[2]: "#5B5F6B"}

    def cat(split):
        v = [float(x) for x in split.split("/")]
        if sum(x > 0 for x in v) == 1:
            return cats[0]
        return cats[2] if max(v) - min(v) < 1e-9 else cats[1]

    Ds = Ds.copy()
    Ds["cat"] = Ds["split"].map(cat)
    rows = [(m, c) for m in MODELS for c in ["off", "on"]]
    fig, ax = plt.subplots(figsize=(16, 6.2))
    style(ax, ygrid=False)
    ax.grid(axis="x", color=GRID, lw=1.2)
    y = np.arange(len(rows))[::-1]
    for yi, (m, c) in zip(y, rows):
        g = Ds[(Ds["model"] == m) & (Ds["cot"] == c)]
        tot = g["count"].sum()
        left = 0
        for k in cats:
            share = 100 * g[g["cat"] == k]["count"].sum() / tot if tot else 0
            ax.barh(yi, share, left=left, color=cat_col[k], edgecolor=BG, lw=2, height=0.72,
                    label=k if (m, c) == rows[0] else None)
            if share >= 8:
                ax.text(left + share / 2, yi, f"{share:.0f}%", ha="center", va="center", fontsize=20,
                        color=INK if k == cats[1] else BG)
            left += share
    ax.set_yticks(y)
    ax.set_yticklabels([f"{LABELS[m]}, CoT {c}" for m, c in rows])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of designs proposed (20 per row)")
    fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "designer_choices.png")


def main():
    cfg = json.load(open(HERE / "config.json", encoding="utf-8"))
    df = analyze.load(HERE / "results.jsonl")
    A = pd.read_csv(A_DIR / "summary_partA.csv")
    fig_tullock(A)
    fig_allpay(df)
    fig_bne_theory(cfg)
    if (A_DIR / "summary_partC.csv").exists():
        C = pd.read_csv(A_DIR / "summary_partC.csv")
        fig_prize_totals(C, cfg)
        fig_prize_bids(df, cfg, cot=False)
        fig_prize_bids(df, cfg, cot=True)
    if (A_DIR / "summary_partD_splits.csv").exists():
        fig_designer(pd.read_csv(A_DIR / "summary_partD_splits.csv"))


if __name__ == "__main__":
    main()
