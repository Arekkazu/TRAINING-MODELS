"""Few-seed t-test, equivalence and Monte Carlo error (deviations D6, D7).

Rules fixed before the runs in results/localization_ddr/PROTOCOL.md, block C.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .statistical_tests import holm_adjust


def bootstrap_p(d) -> float:
    """Two-sided bootstrap p of a difference (same formula as D1/D4)."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    B = len(d)
    if B == 0:
        return float("nan")
    return float(min(1.0, 2 * min((1 + np.sum(d <= 0)) / (B + 1), (1 + np.sum(d >= 0)) / (B + 1))))


def mc_interval(p: float, n_boot: int, level: float = 0.95):
    """Monte Carlo interval of a two-sided bootstrap p: Clopper-Pearson on the count of the smaller tail, x 2."""
    if np.isnan(p):
        return float("nan"), float("nan")
    k = int(round(p * (n_boot + 1) / 2)) - 1
    k = min(max(k, 0), n_boot)
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else stats.beta.ppf(a, k, n_boot - k + 1)
    hi = 1.0 if k == n_boot else stats.beta.ppf(1 - a, k + 1, n_boot - k)
    return float(min(1.0, 2 * lo)), float(min(1.0, 2 * hi))


def holm_decisions(p, n_boot, alpha: float = 0.05) -> list[str]:
    """'significant' | 'not significant' | 'unresolved' for one Holm family.

    Step-down: at each rank the threshold is alpha / (hypotheses not yet rejected). If the Monte Carlo interval
    of p contains it, the decision is unresolved; later ranks can then be unresolved but not significant."""
    p = np.asarray(p, float)
    nb = np.broadcast_to(np.asarray(n_boot), p.shape)
    out = ["not significant"] * len(p)
    order = [i for i in np.argsort(p, kind="stable") if not np.isnan(p[i])]
    m, doubt = len(order), False
    for rank, i in enumerate(order):
        thr = alpha / (m - rank)
        lo, hi = mc_interval(p[i], int(nb[i]))
        if lo > thr:
            break
        if hi >= thr:
            doubt = True
        out[i] = "unresolved" if doubt else "significant"
    return out


def annotate_family(df: pd.DataFrame, p_col: str = "p_value", b_col: str = "n_boot",
                    family_col: str = "family") -> pd.DataFrame:
    """Adds Holm-adjusted p, Monte Carlo interval and decision per family."""
    df = df.copy()
    ci = [mc_interval(p, int(b)) for p, b in zip(df[p_col], df[b_col])]
    df["p_mc_low"], df["p_mc_high"] = [c[0] for c in ci], [c[1] for c in ci]
    df["p_adjusted"], df["decision"], df["family_size"] = np.nan, "", 0
    for _, g in df.groupby(family_col, sort=False):
        df.loc[g.index, "p_adjusted"] = holm_adjust(g[p_col].to_numpy())
        df.loc[g.index, "decision"] = holm_decisions(g[p_col].to_numpy(), g[b_col].to_numpy())
        df.loc[g.index, "family_size"] = int(g[p_col].notna().sum())
    return df


def variance_t(diff: float, var_img: float, df_img: float, seeds_a, seeds_b, level: float = 0.90) -> dict:
    """t-test with se^2 = var_img + s2_A/S_A + s2_B/S_B and Satterthwaite df.

    ``var_img``: variance of the estimated difference due to the test sample (already divided by n);
    ``seeds_a/b``: one value of the endpoint per training seed."""
    comps = [(float(var_img), float(df_img))]
    for s in (np.asarray(seeds_a, float), np.asarray(seeds_b, float)):
        if len(s) < 2:
            raise ValueError("at least two seeds per configuration are needed")
        comps.append((s.var(ddof=1) / len(s), len(s) - 1))
    v = sum(c for c, _ in comps)
    if v <= 0:
        raise ValueError("zero variance")
    dof = v ** 2 / sum(c ** 2 / d for c, d in comps)
    se = float(np.sqrt(v))
    h = stats.t.ppf(1 - (1 - level) / 2, dof) * se
    h95 = stats.t.ppf(0.975, dof) * se
    return {"t_se": se, "t_df": float(dof), "t_p": float(2 * stats.t.sf(abs(diff) / se, dof)),
            "t_ci95_low": diff - h95, "t_ci95_high": diff + h95, "t_ci90_low": diff - h, "t_ci90_high": diff + h}


def image_t(a: np.ndarray, b: np.ndarray) -> dict:
    """variance_t for per-image scores: a [S_A, n], b [S_B, n], same images."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a).any(0) | np.isnan(b).any(0))
    a, b = a[:, ok], b[:, ok]
    d = a.mean(0) - b.mean(0)
    n = len(d)
    return variance_t(float(d.mean()), d.var(ddof=1) / n, n - 1, a.mean(1), b.mean(1))


def equivalence(boot_diff, t_low: float, t_high: float, margin: float) -> dict:
    """TOST at 5 %: both 90 % CIs (bootstrap and t) must lie inside +-margin."""
    lo, hi = np.nanquantile(np.asarray(boot_diff, float), [0.05, 0.95])
    m_boot, m_t = max(abs(lo), abs(hi)), max(abs(t_low), abs(t_high))
    need = max(m_boot, m_t)
    return {"boot_ci90_low": float(lo), "boot_ci90_high": float(hi), "margin": margin,
            "min_margin_boot": float(m_boot), "min_margin_t": float(m_t), "min_margin": float(need),
            "equivalent": bool(need < margin)}
