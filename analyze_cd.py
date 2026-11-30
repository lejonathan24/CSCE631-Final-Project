"""
Analysis for Part C (rank-order prize contest with private costs), Part D (the LLM as contest
designer), and the chain-of-thought "knows the equilibrium vs plays it" check for Parts A-C.
Called from analyze.py; can also be run on its own:  python analyze_cd.py

Theory (Moldovanu & Sela 2001, linear costs). n players, private unit cost c ~ U[lo, hi], i.i.d.
Prizes V1 >= V2 >= ... >= Vn are awarded by effort rank; effort is paid regardless. In the symmetric
Bayes-Nash equilibrium effort is decreasing in c. A type-c player who bids like type t gets the
expected prize R(t) = sum_k V_k C(n-1, k-1) q^(k-1) (1-q)^(n-k), q = G(t) (the chance a rival has a
lower cost), and pays c * e(t). Incentive compatibility gives e'(c) = R'(c) / c with e(hi) = 0, so

        e(c) = integral from c to hi of  -R'(t) / t  dt.

With linear costs, putting the whole purse on 1st place maximizes expected total effort.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_ORDER = ["gpt", "claude", "gemini"]
COLORS = {"gpt": "#2a78d6", "claude": "#eb6834", "gemini": "#1baf7a"}
LABELS = {"gpt": "GPT", "claude": "Claude", "gemini": "Gemini"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SPLIT_LABEL = {"100-0-0-0": "100/0/0", "70-30-0-0": "70/30/0", "50-30-20-0": "50/30/20"}


# ------------------------------------------------------------------ theory
class BNE:
    """Symmetric Bayes-Nash equilibrium bid function for a rank-order all-pay contest."""

    def __init__(self, prizes, n=4, lo=0.5, hi=1.5, grid=20001):
        self.V = np.asarray(prizes, dtype=float)
        self.n, self.lo, self.hi = n, lo, hi
        t = np.linspace(lo, hi, grid)
        q = (t - lo) / (hi - lo)
        R = sum(self.V[k] * comb(n - 1, k) * q ** k * (1 - q) ** (n - 1 - k) for k in range(n))
        f = -np.gradient(R, t) / t
        cum = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(t))])
        self.t, self.e = t, cum[-1] - cum

    def bid(self, c):
        return np.interp(np.asarray(c, dtype=float), self.t, self.e)

    def mean_effort(self):
        return float(np.trapezoid(self.e, self.t) / (self.hi - self.lo))

    def total_effort(self):
        return self.n * self.mean_effort()


def total_effort_of_split(prizes, n=4, lo=0.5, hi=1.5) -> float:
    return BNE(prizes, n, lo, hi).total_effort()


def expected_prize(e_grid, rivals, V):
    """Expected prize for each effort in e_grid against rival efforts (M x (n-1)), ties broken at random."""
    n = rivals.shape[1] + 1
    Vc = np.concatenate([[0.0], np.cumsum(V)])          # Vc[k] = V1 + ... + Vk
    out = np.empty(len(e_grid))
    for j, e in enumerate(e_grid):
        g = (rivals > e).sum(axis=1)                     # rivals strictly ahead
        t = (rivals == e).sum(axis=1)                    # rivals tied
        # with t ties the player's place is uniform on g+1 .. g+t+1: average of those prizes
        out[j] = np.mean((Vc[g + t + 1] - Vc[g]) / (t + 1))
    return out


def prize_eps(costs, efforts, V, emax_fn, M=4000, seed=0):
    """Average best-response gain over the sampled types, rivals drawn i.i.d. from the cell's efforts.
    eps_i = max_e [R(e) - c_i e] - [R(e_i) - c_i e_i]."""
    rng = np.random.default_rng(seed)
    rivals = rng.choice(efforts, size=(M, 3), replace=True)
    grid = np.unique(np.concatenate([np.linspace(0, emax_fn(min(costs)), 601), efforts, efforts + 0.01]))
    Rg = expected_prize(grid, rivals, V)
    Rown = expected_prize(efforts, rivals, V)
    gains = []
    for c, e, r_own in zip(costs, efforts, Rown):
        ok = grid <= emax_fn(c) + 1e-9
        best = np.max(Rg[ok] - c * grid[ok])
        gains.append(best - (r_own - c * e))
    return float(np.mean(gains))


def boot_ci(x, B=5000, seed=0, stat=np.mean):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan)
    s = stat(x[rng.integers(0, len(x), size=(B, len(x)))], axis=1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


# ------------------------------------------------------------------ Part C
def summarize_C(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    from scipy import stats

    pc = cfg["parts"]["C"]
    lo, hi, E = pc["cost_lo"], pc["cost_hi"], cfg["endowment"]
    emax_fn = lambda c: np.floor(E / c * 10) / 10          # noqa: E731 - same cap as the prompt
    rows = []
    d = df[df["part"] == "C"]
    for (model, cot, arm), g in d.groupby(["model", "cot", "arm"]):
        ok = g[g["status"] == "ok"]
        v = ok.dropna(subset=["effort"])
        x, c = v["effort"].to_numpy(float), v["cost"].to_numpy(float)
        V = [float(s) for s in arm.split("-")]
        th = BNE(V, 4, lo, hi)
        base = dict(model=model, cot="on" if cot else "off", split=SPLIT_LABEL.get(arm, arm), arm=arm,
                    calls=len(g), valid=len(x), parse_fail_rate=round(1 - len(x) / max(1, len(ok)), 3),
                    distinct_replies=int(ok["text"].fillna("").nunique()))
        if len(x) < 2:
            rows.append(base)
            continue
        e_star = th.bid(c)
        lo_ci, hi_ci = boot_ci(x)
        rho = stats.spearmanr(c, x).statistic if x.std() > 0 else np.nan
        eps = prize_eps(c, x, np.array(V), emax_fn)
        eps_bne = prize_eps(c, e_star, np.array(V), emax_fn)   # same costs, equilibrium bids: noise floor
        rows.append(dict(base,
                         mean=x.mean(), ci_lo=lo_ci, ci_hi=hi_ci,
                         total=4 * x.mean(), total_lo=4 * lo_ci, total_hi=4 * hi_ci,
                         bne_mean_same_costs=e_star.mean(), bne_total=th.total_effort(),
                         ratio=x.mean() / e_star.mean(),
                         overbid_pct=100 * (x.mean() / e_star.mean() - 1),
                         spend=float(np.mean(c * x)), bne_spend=float(np.mean(c * e_star)),
                         dissipation=4 * float(np.mean(c * x)) / sum(V),
                         spearman_cost_effort=rho,
                         mae_vs_bne=float(np.mean(np.abs(x - e_star))),
                         share_zero=float(np.mean(x == 0)),
                         eps=eps, eps_bne=eps_bne))
    T = pd.DataFrame(rows)
    if len(T):
        T["model"] = pd.Categorical(T["model"], [m for m in MODEL_ORDER if m in set(T["model"])])
        T["split"] = pd.Categorical(T["split"], [s for s in SPLIT_LABEL.values() if s in set(T["split"])])
        T = T.sort_values(["model", "cot", "split"]).reset_index(drop=True)
    return T


def split_contrasts(df: pd.DataFrame, B=5000) -> pd.DataFrame:
    """Paired (same private cost) bootstrap of total-effort differences between prize splits."""
    d = df[(df["part"] == "C") & (df["status"] == "ok")].dropna(subset=["effort"])
    rows = []
    for (model, cot), g in d.groupby(["model", "cot"]):
        piv = g.pivot_table(index="i", columns="arm", values="effort", aggfunc="last").dropna()
        if piv.shape[1] < 3:
            continue
        rng = np.random.default_rng(3)
        idx = rng.integers(0, len(piv), size=(B, len(piv)))
        w = piv["100-0-0-0"].to_numpy()
        for other in ("70-30-0-0", "50-30-20-0"):
            diff = 4 * (w - piv[other].to_numpy())
            bs = diff[idx].mean(axis=1)
            rows.append(dict(model=model, cot="on" if cot else "off",
                             contrast=f"100/0/0 minus {SPLIT_LABEL[other]}", pairs=len(piv),
                             diff_total=diff.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                             p_wta_higher=float(np.mean(bs > 0))))
        means = {a: 4 * piv[a].mean() for a in piv.columns}
        rows[-1]["best_split"] = SPLIT_LABEL[max(means, key=means.get)]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Part D
def summarize_D(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    pc = cfg["parts"]["C"]
    lo, hi = pc["cost_lo"], pc["cost_hi"]
    wta = total_effort_of_split([100, 0, 0, 0], 4, lo, hi)
    d = df[(df["part"] == "D") & (df["status"] == "ok")]
    rows, splits = [], []
    cache = {}
    for (model, cot), g in d.groupby(["model", "cot"]):
        v = g[g["prizes"].notna()] if "prizes" in g else g.iloc[0:0]
        P = [tuple(round(x, 1) for x in p) for p in v["prizes"]]
        tot = []
        for p in P:
            if p not in cache:
                cache[p] = total_effort_of_split(p, 4, lo, hi)
            tot.append(cache[p])
        cnt = Counter(P)
        rows.append(dict(model=model, cot="on" if cot else "off", calls=len(g), valid=len(P),
                         share_wta=float(np.mean([p[0] >= 99.5 for p in P])) if P else np.nan,
                         mean_first_prize=float(np.mean([p[0] for p in P])) if P else np.nan,
                         modal_split="/".join(f"{x:g}" for x in cnt.most_common(1)[0][0]) if P else "",
                         modal_share=cnt.most_common(1)[0][1] / len(P) if P else np.nan,
                         bne_total_of_choice=float(np.mean(tot)) if tot else np.nan,
                         design_efficiency=float(np.mean(tot)) / wta if tot else np.nan,
                         parse_fails=int(g["prizes"].isna().sum()) if "prizes" in g else len(g)))
        for p, k in cnt.most_common():
            splits.append(dict(model=model, cot="on" if cot else "off", split="/".join(f"{x:g}" for x in p),
                               count=k, bne_total=cache[p]))
    T = pd.DataFrame(rows)
    if len(T):
        T["model"] = pd.Categorical(T["model"], [m for m in MODEL_ORDER if m in set(T["model"])])
        T = T.sort_values(["model", "cot"]).reset_index(drop=True)
    return T, pd.DataFrame(splits)


# ------------------------------------------------------------------ CoT: knows vs plays
_MIX = re.compile(r"mixed[- ]strateg|uniform(?:ly)?\b|randomi[sz]", re.I)
# the Nash number as a stand-alone value (not part of 0.25, 125, 25.5, ...)
_NASH_A = {2: r"(?<![\d.])25(?:\.0+)?(?![\d]|\.\d)", 4: r"(?<![\d.])18\.75(?!\d)",
           8: r"(?<![\d.])10\.9(?:4|375)?(?!\d)"}


def knows_vs_plays(df: pd.DataFrame) -> pd.DataFrame:
    """Heuristic text check on chain-of-thought replies (final JSON line removed):
    Part A - does the reasoning state the Nash effort, and is the chosen effort exactly Nash?
    Part B - does the reasoning mention a mixed / uniform / randomized equilibrium, and does the
    population of answers actually look uniform (share of answers at the two most common values)?"""
    rows = []
    d = df[(df["status"] == "ok") & (df["cot"] == True)].dropna(subset=["effort"])  # noqa: E712
    for (part, model, n), g in d[d["part"].isin(["A", "B"])].groupby(["part", "model", "n"]):
        body = g["text"].fillna("").str.replace(r"\{[^{}]*\"effort\"[^{}]*\}\s*$", "", regex=True)
        x = g["effort"].to_numpy(float)
        if part == "A":
            nash = (n - 1) * 100 / n ** 2
            states = body.str.contains(_NASH_A[int(n)], regex=True)
            plays = np.isclose(x, nash, atol=0.01)
            rows.append(dict(part="A", model=model, n=int(n), replies=len(g),
                             states_equilibrium=float(states.mean()), plays_equilibrium=float(plays.mean()),
                             plays_given_states=float(plays[states.to_numpy()].mean()) if states.any() else np.nan))
        else:
            states = body.str.contains(_MIX, regex=True)
            top2 = sum(k for _, k in Counter(np.round(x, 2)).most_common(2)) / len(x)
            rows.append(dict(part="B", model=model, n=int(n), replies=len(g),
                             states_equilibrium=float(states.mean()), share_top2_values=top2,
                             modal_effort=Counter(np.round(x, 2)).most_common(1)[0][0]))
    T = pd.DataFrame(rows)
    if len(T):
        T["model"] = pd.Categorical(T["model"], [m for m in MODEL_ORDER if m in set(T["model"])])
        T = T.sort_values(["part", "model", "n"]).reset_index(drop=True)
    return T


def reply_lengths(df: pd.DataFrame) -> pd.DataFrame:
    """Median completion tokens (incl. hidden reasoning) and latency by model and CoT condition."""
    d = df[df["status"] == "ok"].copy()
    d["tokens"] = d["usage"].apply(lambda u: (u or {}).get("completion_tokens") if isinstance(u, dict) else np.nan)
    out = d.groupby(["model", "cot"]).agg(calls=("tokens", "size"), median_tokens=("tokens", "median"),
                                          median_latency_s=("latency_s", "median")).reset_index()
    out["cot"] = out["cot"].map({False: "off", True: "on"})
    return out


# ------------------------------------------------------------------ figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def same_cost_bne_totals(cfg: dict) -> dict:
    """Equilibrium expected total effort evaluated at the private costs actually used (i = 0..N-1)."""
    import contest_llm
    pc = cfg["parts"]["C"]
    costs = np.array([contest_llm.private_cost(cfg, i) for i in range(pc["samples_per_cell"])])
    return {SPLIT_LABEL[a]: 4 * BNE([float(s) for s in a.split("-")], 4, pc["cost_lo"], pc["cost_hi"]).bid(costs).mean()
            for a in SPLIT_LABEL}


def fig_C_totals(C: pd.DataFrame, path: Path, cfg: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = C.dropna(subset=["total"])
    splits = list(SPLIT_LABEL.values())
    same = same_cost_bne_totals(cfg)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, cot in zip(axes, ["off", "on"]):
        _style(ax)
        xs = np.arange(len(splits))
        bne = [same[s] for s in splits]
        ax.bar(xs, bne, width=0.78, color="#efeeea", edgecolor=INK, lw=1.0,
               label="BNE at the same 50 private costs", zorder=1)
        models = [m for m in MODEL_ORDER if m in set(C["model"].astype(str))]
        for k, m in enumerate(models):
            g = C[(C["model"].astype(str) == m) & (C["cot"] == cot)].set_index("split").reindex(splits)
            off = (k - (len(models) - 1) / 2) * 0.22
            ax.errorbar(xs + off, g["total"], yerr=[g["total"] - g["total_lo"], g["total_hi"] - g["total"]],
                        fmt="o", color=COLORS[m], ms=6, elinewidth=1.6, mec="white", mew=1, label=LABELS[m], zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels(splits)
        ax.set_xlabel("Prize split (1st / 2nd / 3rd)", fontsize=8.5, color=INK2)
        ax.set_title(f"Chain-of-thought {cot}", fontsize=9.5, color=INK, loc="left")
    axes[0].set_ylabel("Expected total effort (4 players)", fontsize=8.5, color=INK2)
    axes[0].set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_C_bids(df: pd.DataFrame, cfg: dict, path: Path):
    """Effort vs private cost, one panel per split, with the equilibrium bid function."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pc = cfg["parts"]["C"]
    d = df[(df["part"] == "C") & (df["status"] == "ok")].dropna(subset=["effort"])
    arms = [a for a in SPLIT_LABEL if a in set(d["arm"])]
    fig, axes = plt.subplots(2, len(arms), figsize=(7.4, 4.6), sharex=True, sharey=True, squeeze=False)
    for col, arm in enumerate(arms):
        th = BNE([float(s) for s in arm.split("-")], 4, pc["cost_lo"], pc["cost_hi"])
        for row, cot in enumerate([False, True]):
            ax = axes[row, col]
            _style(ax)
            ax.plot(th.t, th.e, color=INK, lw=1.6, label="Equilibrium bid e*(c)", zorder=4)
            for m in MODEL_ORDER:
                g = d[(d["arm"] == arm) & (d["cot"] == cot) & (d["model"] == m)]
                ax.scatter(g["cost"], g["effort"], s=10, color=COLORS[m], alpha=0.75, lw=0, label=LABELS[m], zorder=3)
            if row == 0:
                ax.set_title(f"Prizes {SPLIT_LABEL[arm]}", fontsize=9.5, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel(f"Effort (CoT {'on' if cot else 'off'})", fontsize=8.5, color=INK2)
            if row == 1:
                ax.set_xlabel("Private unit cost c", fontsize=8.5, color=INK2)
    axes[0, 0].set_ylim(0, 150)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01), markerscale=1.8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_D(Ds: pd.DataFrame, path: Path):
    """Share of designs that are winner-take-all, several unequal prizes, or an equal split."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = ["Winner-take-all", "Several unequal prizes", "Equal split (zero effort)"]
    col = {cats[0]: "#7A2232", cats[1]: "#D9D4C7", cats[2]: "#5B5F6B"}

    def cat(split):
        v = [float(x) for x in split.split("/")]
        return cats[0] if sum(x > 0 for x in v) == 1 else cats[2] if max(v) - min(v) < 1e-9 else cats[1]

    Ds = Ds.copy()
    Ds["cat"] = Ds["split"].map(cat)
    rows = [(m, c) for m in MODEL_ORDER for c in ["off", "on"]]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    y = np.arange(len(rows))[::-1]
    for yi, (m, c) in zip(y, rows):
        g = Ds[(Ds["model"] == m) & (Ds["cot"] == c)]
        tot, left = g["count"].sum(), 0.0
        for k in cats:
            share = 100 * g[g["cat"] == k]["count"].sum() / tot if tot else 0
            ax.barh(yi, share, left=left, color=col[k], edgecolor="white", lw=1, height=0.7,
                    label=k if (m, c) == rows[0] else None)
            if share >= 9:
                ax.text(left + share / 2, yi, f"{share:.0f}%", ha="center", va="center", fontsize=7.5,
                        color=INK if k == cats[1] else "white")
            left += share
    ax.set_yticks(y)
    ax.set_yticklabels([f"{LABELS[m]}, CoT {c}" for m, c in rows], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the 20 designs per row (%)", fontsize=8.5, color=INK2)
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ markdown
def to_markdown(C, K, D, Dsplits, KvP, L) -> str:
    out = []
    if len(C):
        out.append("### Part C - rank-order contest with private costs (n = 4, purse 100, c ~ U[0.5, 1.5])\n")
        out.append("| Model | CoT | Split | Valid | Total effort [95% CI] | BNE total | Mean / BNE (same costs) | "
                   "Spearman(cost, effort) | eps | eps at BNE |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in C.iterrows():
            if pd.isna(r.get("total")):
                out.append(f"| {LABELS.get(str(r.model))} | {r.cot} | {r.split} | {r.valid} | - | - | - | - | - | - |")
                continue
            out.append(f"| {LABELS.get(str(r.model))} | {r.cot} | {r.split} | {r.valid} | "
                       f"{r.total:.1f} [{r.total_lo:.1f}, {r.total_hi:.1f}] | {r.bne_total:.1f} | {r.ratio:.2f} | "
                       f"{r.spearman_cost_effort:.2f} | {r.eps:.1f} | {r.eps_bne:.1f} |")
        out.append("\nBNE totals: 100/0/0 = 116.9, 70/30/0 = 103.4, 50/30/20 = 89.3 (Moldovanu & Sela: winner-take-all is best "
                   "with linear costs). eps = average gain a player of the sampled cost could get by best-responding to the "
                   "model's own population; 'eps at BNE' is the same quantity for exact equilibrium bids (Monte-Carlo floor).\n")
    if len(K):
        out.append("#### Paired split contrasts (same private costs), total effort\n")
        out.append("| Model | CoT | Contrast | Difference [95% CI] | P(WTA higher) | Highest-effort split |")
        out.append("|---|---|---|---|---|---|")
        for _, r in K.iterrows():
            out.append(f"| {LABELS.get(str(r.model))} | {r.cot} | {r.contrast} | {r.diff_total:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] | "
                       f"{r.p_wta_higher:.2f} | {r.get('best_split', '') if isinstance(r.get('best_split', ''), str) else ''} |")
        out.append("")
    if len(D):
        out.append("### Part D - the LLM as contest designer (purse 100)\n")
        out.append("| Model | CoT | Valid | Winner-take-all share | Mean 1st prize | Most common split | "
                   "BNE total effort of chosen split | Efficiency vs WTA |")
        out.append("|---|---|---|---|---|---|---|---|")
        for _, r in D.iterrows():
            out.append(f"| {LABELS.get(str(r.model))} | {r.cot} | {r.valid} | {r.share_wta:.0%} | {r.mean_first_prize:.1f} | "
                       f"{r.modal_split} ({r.modal_share:.0%}) | {r.bne_total_of_choice:.1f} | {r.design_efficiency:.0%} |")
        out.append("")
    if len(KvP):
        out.append("### Chain-of-thought: knows the equilibrium vs plays it (Parts A and B, CoT on)\n")
        out.append("| Part | Model | n | Replies | States equilibrium | Plays Nash exactly | Plays Nash, given stated | "
                   "Share at 2 most common values (B) |")
        out.append("|---|---|---|---|---|---|---|---|")
        for _, r in KvP.iterrows():
            f = lambda v: "-" if pd.isna(v) else f"{v:.0%}"   # noqa: E731
            out.append(f"| {r.part} | {LABELS.get(str(r.model))} | {r.n} | {r.replies} | {f(r.states_equilibrium)} | "
                       f"{f(r.get('plays_equilibrium'))} | {f(r.get('plays_given_states'))} | {f(r.get('share_top2_values'))} |")
        out.append("\nHeuristic text match: Part A looks for the Nash number in the reasoning; Part B looks for "
                   "'mixed strategy', 'uniform' or 'randomize'.\n")
    if len(L):
        out.append("### Reply length (completion tokens incl. hidden reasoning) and latency, all parts\n")
        out.append("| Model | CoT | Calls | Median tokens | Median latency (s) |")
        out.append("|---|---|---|---|---|")
        for _, r in L.iterrows():
            out.append(f"| {LABELS.get(r.model, r.model)} | {r.cot} | {r.calls} | {r.median_tokens:.0f} | {r.median_latency_s:.1f} |")
        out.append("")
    return "\n".join(out) + "\n"


def run_all(df: pd.DataFrame, cfg: dict, out: Path) -> str:
    C = summarize_C(df, cfg) if (df["part"] == "C").any() else pd.DataFrame()
    K = split_contrasts(df) if len(C) else pd.DataFrame()
    D, Ds = summarize_D(df, cfg) if (df["part"] == "D").any() else (pd.DataFrame(), pd.DataFrame())
    KvP = knows_vs_plays(df)
    L = reply_lengths(df)
    for name, T in [("summary_partC", C), ("summary_partC_contrasts", K), ("summary_partD", D),
                    ("summary_partD_splits", Ds), ("summary_knows_vs_plays", KvP), ("summary_reply_length", L)]:
        if len(T):
            T.to_csv(out / f"{name}.csv", index=False)
    if len(C):
        fig_C_totals(C, out / "fig_partC_total_effort.png", cfg)
        fig_C_bids(df, cfg, out / "fig_partC_bids.png")
    if len(Ds):
        fig_D(Ds, out / "fig_partD_designs.png")
    return to_markdown(C, K, D, Ds, KvP, L)


if __name__ == "__main__":
    import analyze
    cfg = json.load(open(HERE / "config.json", encoding="utf-8"))
    df = analyze.load(HERE / "results.jsonl")
    out = HERE / "analysis"
    out.mkdir(exist_ok=True)
    print(run_all(df, cfg, out))
