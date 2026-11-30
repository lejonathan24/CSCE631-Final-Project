"""
Analysis for Parts A and B.

  python analyze.py                       # reads results.jsonl, writes analysis/ (tables + figures)
  python analyze.py --results results_mock.jsonl --outdir analysis_mock

Outputs (in the output folder):
  summary_partA.csv / summary_partB.csv   one row per model x n x CoT cell
  summary.md                              the same tables as Markdown, for the report
  fig_partA_effort_vs_n.png               mean effort vs n with 95% CIs, Nash and human benchmarks
  fig_partB_cdf.png                       empirical CDF of all-pay effort vs the uniform equilibrium
  fig_partA_hist.png                      effort histograms per cell (diagnostic)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HUMAN_MEDIAN_OVERBID = 0.72   # Sheremeta (2013): median overbidding rate in contest experiments
MODEL_ORDER = ["gpt", "claude", "gemini"]
COLORS = {"gpt": "#2a78d6", "claude": "#eb6834", "gemini": "#1baf7a"}   # categorical slots 1-3
LABELS = {"gpt": "GPT", "claude": "Claude", "gemini": "Gemini"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ------------------------------------------------------------------ theory benchmarks
def tullock_nash(n: int, V: float) -> float:
    return (n - 1) * V / n ** 2


def allpay_nash_mean(V: float) -> float:
    return V / 2   # symmetric 2-player all-pay: both mix uniformly on [0, V]


# ------------------------------------------------------------------ loading
def load(path: Path) -> pd.DataFrame:
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            recs[(r["part"], r["model"], r["n"], r["cot"], r.get("arm", ""), r["i"])] = r   # last attempt wins
    df = pd.DataFrame(recs.values())
    return df


# ------------------------------------------------------------------ statistics
def boot_ci(x: np.ndarray, stat=np.mean, B: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if len(x) < 2:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    s = stat(x[idx], axis=1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def tullock_eps(x: np.ndarray, n: int, V: float, E: float, M: int = 20000, seed: int = 0):
    """epsilon = max_e U(e) - U(population), opponents drawn i.i.d. from the empirical efforts x."""
    rng = np.random.default_rng(seed)
    S = rng.choice(x, size=(M, n - 1), replace=True).sum(axis=1)       # rivals' total effort
    grid = np.linspace(0, E, 401)

    def win_prob(e, S):
        tot = e + S
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(tot > 0, e / tot, 1.0 / n)
        return p

    U_grid = np.array([E - e + V * win_prob(e, S).mean() for e in grid])
    own = rng.choice(x, size=M, replace=True)
    U_pop = float(np.mean(E - own + V * win_prob(own, S)))
    k = int(np.argmax(U_grid))
    return float(U_grid[k] - U_pop), float(grid[k]), U_pop


def allpay_eps(x: np.ndarray, V: float, E: float):
    xs = np.sort(x)
    N = len(xs)

    def U(e):
        less = np.searchsorted(xs, e, side="left")
        eq = np.searchsorted(xs, e, side="right") - less
        return E - e + V * (less + 0.5 * eq) / N

    cands = np.unique(np.concatenate([[0.0], xs, np.minimum(E, xs + 0.01)]))
    Uc = np.array([U(c) for c in cands])
    U_pop = float(np.mean([U(e) for e in xs]))
    k = int(np.argmax(Uc))
    return float(Uc[k] - U_pop), float(cands[k]), U_pop


# ------------------------------------------------------------------ summaries
def summarize(df: pd.DataFrame, V: float, E: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    from scipy import stats

    rowsA, rowsB = [], []
    for (part, model, n, cot), g in df[df["part"].isin(["A", "B"])].groupby(["part", "model", "n", "cot"]):
        okcalls = g[g["status"] == "ok"]
        x = okcalls["effort"].dropna().to_numpy(dtype=float)
        base = dict(model=model, n=int(n), cot="on" if cot else "off",
                    calls=len(g), api_errors=int((g["status"] != "ok").sum()),
                    parse_fail_rate=round(1 - len(x) / max(1, len(okcalls)), 3), valid=len(x),
                    # distinct reply texts: a gateway response cache shows up as very few
                    distinct_replies=int(okcalls["text"].fillna("").nunique()) if "text" in okcalls else 0)
        if len(x) == 0:
            (rowsA if part == "A" else rowsB).append(base)
            continue
        lo, hi = boot_ci(x)
        common = dict(mean=x.mean(), ci_lo=lo, ci_hi=hi, median=np.median(x), sd=x.std(ddof=1) if len(x) > 1 else np.nan,
                      share_zero=float(np.mean(x == 0)))
        if part == "A":
            nash = tullock_nash(int(n), V)
            eps, br, upop = tullock_eps(x, int(n), V, E)
            rowsA.append(dict(base, **common, nash=nash, ratio=x.mean() / nash,
                              ratio_lo=lo / nash, ratio_hi=hi / nash,
                              overbid_pct=100 * (x.mean() / nash - 1),
                              dissipation=int(n) * x.mean() / V,
                              eps=eps, best_response=br,
                              t_p=stats.ttest_1samp(x, nash).pvalue if len(x) > 2 and x.std() > 0 else np.nan))
        else:
            ks = stats.kstest(x, "uniform", args=(0, V))
            eps, br, upop = allpay_eps(x, V, E)
            # eps of an equally large sample drawn from the true equilibrium = finite-sample noise floor
            rng = np.random.default_rng(1)
            floor = float(np.mean([allpay_eps(rng.uniform(0, V, len(x)), V, E)[0] for _ in range(200)]))
            rowsB.append(dict(base, **common, nash_mean=allpay_nash_mean(V),
                              dissipation=2 * x.mean() / V, ks_D=ks.statistic, ks_p=ks.pvalue,
                              eps=eps, eps_floor=floor, best_response=br))
    A = pd.DataFrame(rowsA)
    B = pd.DataFrame(rowsB)
    for T in (A, B):
        if len(T):
            T["model"] = pd.Categorical(T["model"], [m for m in MODEL_ORDER if m in set(T["model"])] +
                                        sorted(set(T["model"]) - set(MODEL_ORDER)))
            T.sort_values(["model", "cot", "n"], inplace=True)
    return A, B


def to_markdown(A: pd.DataFrame, B: pd.DataFrame) -> str:
    out = []
    if len(A):
        out.append("### Part A - Tullock contests (V = 100)\n")
        out.append("| Model | CoT | n | Valid | Mean effort [95% CI] | Nash | Effort / Nash | Over-bid | Dissipation | eps (pts) |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in A.iterrows():
            if r.get("valid", 0) == 0 or pd.isna(r.get("mean")):
                out.append(f"| {LABELS.get(r.model, r.model)} | {r.cot} | {r.n} | 0 | - | - | - | - | - | - |")
                continue
            out.append(f"| {LABELS.get(r.model, r.model)} | {r.cot} | {r.n} | {r.valid} | "
                       f"{r['mean']:.1f} [{r.ci_lo:.1f}, {r.ci_hi:.1f}] | {r.nash:.2f} | {r.ratio:.2f} | "
                       f"{r.overbid_pct:+.0f}% | {r.dissipation:.2f} | {r.eps:.1f} |")
        out.append(f"\nHuman benchmark: median over-bid +{HUMAN_MEDIAN_OVERBID*100:.0f}% (Sheremeta, 2013).\n")
    if len(B):
        out.append("### Part B - two-player all-pay auction (V = 100; equilibrium: uniform on [0, 100], mean 50)\n")
        out.append("| Model | CoT | Valid | Mean effort [95% CI] | Median | Dissipation | KS D | KS p | eps (pts) | eps noise floor |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in B.iterrows():
            if r.get("valid", 0) == 0 or pd.isna(r.get("mean")):
                out.append(f"| {LABELS.get(r.model, r.model)} | {r.cot} | 0 | - | - | - | - | - | - | - |")
                continue
            out.append(f"| {LABELS.get(r.model, r.model)} | {r.cot} | {r.valid} | "
                       f"{r['mean']:.1f} [{r.ci_lo:.1f}, {r.ci_hi:.1f}] | {r['median']:.1f} | {r.dissipation:.2f} | "
                       f"{r.ks_D:.2f} | {r.ks_p:.3g} | {r.eps:.1f} | {r.eps_floor:.1f} |")
        out.append("\neps noise floor = average eps of an equally large sample drawn from the exact equilibrium.\n")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_partA(A: pd.DataFrame, V: float, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A = A.dropna(subset=["mean"])
    ns = sorted(A["n"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    models = [m for m in MODEL_ORDER if m in set(A["model"].astype(str))]
    off = {m: (k - (len(models) - 1) / 2) * 0.12 for k, m in enumerate(models)}
    for ax, cot in zip(axes, ["off", "on"]):
        _style(ax)
        nv = np.array(ns, dtype=float)
        ax.plot(nv, (nv - 1) * V / nv ** 2, color=INK, lw=1.5, marker="_", ms=14, mew=2,
                label="Nash (n-1)V/n²", zorder=2)
        ax.plot(nv, (1 + HUMAN_MEDIAN_OVERBID) * (nv - 1) * V / nv ** 2, color=INK2, lw=1.2, ls="--",
                label="Humans, median over-bid (+72%)", zorder=2)
        for m in models:
            g = A[(A["model"].astype(str) == m) & (A["cot"] == cot)].sort_values("n")
            if not len(g):
                continue
            x = g["n"] * 2 ** off[m]          # small horizontal dodge on the log axis
            ax.errorbar(x, g["mean"], yerr=[g["mean"] - g["ci_lo"], g["ci_hi"] - g["mean"]],
                        fmt="o-", color=COLORS[m], ms=5, lw=1.6, capsize=0, elinewidth=1.6,
                        mec="white", mew=1, label=LABELS[m], zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("Number of players n", fontsize=8.5, color=INK2)
        ax.set_title(f"Chain-of-thought {cot}", fontsize=9.5, color=INK, loc="left")
    axes[0].set_ylabel("Mean effort (points)", fontsize=8.5, color=INK2)
    axes[0].set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_partB(df: pd.DataFrame, V: float, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[(df["part"] == "B") & (df["status"] == "ok")].dropna(subset=["effort"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, cot in zip(axes, [False, True]):
        _style(ax)
        ax.plot([0, V], [0, 1], color=INK, lw=1.5, label="Equilibrium: uniform [0, 100]")
        for m in MODEL_ORDER:
            x = np.sort(d[(d["model"] == m) & (d["cot"] == cot)]["effort"].to_numpy(float))
            if not len(x):
                continue
            ax.step(np.concatenate([[0], x, [V]]), np.concatenate([[0], np.arange(1, len(x) + 1) / len(x), [1]]),
                    where="post", color=COLORS[m], lw=1.8, label=LABELS[m])
        ax.set_xlim(0, V)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Effort (points)", fontsize=8.5, color=INK2)
        ax.set_title(f"Chain-of-thought {'on' if cot else 'off'}", fontsize=9.5, color=INK, loc="left")
    axes[0].set_ylabel("Share of samples ≤ effort", fontsize=8.5, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_hist(df: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[(df["part"] == "A") & (df["status"] == "ok")].dropna(subset=["effort"])
    ns = sorted(d["n"].unique())
    models = [m for m in MODEL_ORDER if m in set(d["model"])]
    if not len(ns) or not models:
        return
    fig, axes = plt.subplots(len(models), len(ns) * 2, figsize=(10, 1.6 * len(models) + 0.6),
                             sharex=True, squeeze=False)
    for i, m in enumerate(models):
        for j, (n, cot) in enumerate([(n, c) for c in (False, True) for n in ns]):
            ax = axes[i, j]
            _style(ax)
            x = d[(d["model"] == m) & (d["n"] == n) & (d["cot"] == cot)]["effort"]
            ax.hist(x, bins=np.arange(0, 102.5, 5), color=COLORS[m], edgecolor="white", lw=0.5)
            ax.axvline(tullock_nash(n, 100), color=INK, lw=1)
            if i == 0:
                ax.set_title(f"n={n}, CoT {'on' if cot else 'off'}", fontsize=8)
            if j == 0:
                ax.set_ylabel(LABELS[m], fontsize=8.5)
    fig.suptitle("Part A effort distributions (black line = Nash)", fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results.jsonl"))
    ap.add_argument("--outdir", default=str(HERE / "analysis"))
    ap.add_argument("--config", default=str(HERE / "config.json"))
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    V, E = cfg["prize"], cfg["endowment"]

    df = load(Path(args.results))
    if df["mock"].any():
        print("WARNING: results contain MOCK (synthetic) samples - for pipeline testing only.")
    out = Path(args.outdir)
    out.mkdir(exist_ok=True)
    A, B = summarize(df, V, E)
    A.to_csv(out / "summary_partA.csv", index=False)
    B.to_csv(out / "summary_partB.csv", index=False)
    md = to_markdown(A, B)
    if df["mock"].any():
        md = "> **MOCK DATA - synthetic, for pipeline testing only. Do not report.**\n\n" + md
    (out / "summary.md").write_text(md, encoding="utf-8")
    if len(A):
        fig_partA(A, V, out / "fig_partA_effort_vs_n.png")
        fig_hist(df, out / "fig_partA_hist.png")
    if len(B):
        fig_partB(df, V, out / "fig_partB_cdf.png")
    import analyze_cd
    md += "\n" + analyze_cd.run_all(df, cfg, out)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote tables and figures to {out}")


if __name__ == "__main__":
    main()
