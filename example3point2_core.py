"""
Example 3.2 calculations (exact prior-predictive coverage of FCCI, evidence /
likelihood-ordering violations), ported from example3point2.py so they can be
called for any (b, n list) without the Windows-only imports.

Definitions are unchanged from example3point2.py:
  * prior_predictive_pmf, find_t_max      : Gamma-Poisson prior predictive
  * exact_coverage                         : coverage of lambda, lambda -+ delta/2
                                             under the posterior mixture, weighted
                                             by the prior predictive P(t)
  * exact_rb_diagnostics                   : P(FCCI contains a value with RB < 1),
                                             P(RB at the two FC endpoints differs)
The only change: the RB ratio is passed in as a function instead of being
imported from utils.rb_ratio_fixed_b.
"""

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson, gamma as gamma_dist


def prior_predictive_pmf(t_max, alpha, scale, b, n):
    p_nb = 1.0 / (1.0 + n * scale)
    if b <= 0:
        pmf = nbinom.pmf(np.arange(t_max + 1), alpha, p_nb)
    else:
        k_bkg_max = int(poisson.ppf(0.99999, n * b)) + 1
        p_sig = nbinom.pmf(np.arange(0, t_max + k_bkg_max + 1), alpha, p_nb)
        p_bkg = poisson.pmf(np.arange(0, k_bkg_max + 1), n * b)
        pmf = np.convolve(p_sig, p_bkg)[:t_max + 1]
    pmf = np.maximum(pmf, 0.0)
    return pmf / pmf.sum()


def find_t_max(alpha, scale, b, n, tail_prob=1e-4, search_max=10_000):
    mean_s = n * alpha * scale
    var_t = mean_s + mean_s ** 2 / alpha + n * b
    t_max = int(np.ceil(mean_s + n * b + 10 * np.sqrt(var_t))) + 10
    while True:
        p_nb = 1.0 / (1.0 + n * scale)
        t = np.arange(t_max + 1)
        cdf = np.cumsum(np.convolve(nbinom.pmf(t, alpha, p_nb),
                                    poisson.pmf(t, n * b))[: t_max + 1])
        if cdf[-1] >= 1.0 - tail_prob or t_max >= search_max:
            break
        t_max *= 2
    return int(min(np.searchsorted(cdf, 1.0 - tail_prob), t_max))


def _mixture(t_val, alpha, scale, b, n):
    """Posterior lambda | t = sum_k w_k Gamma(alpha + k, s_post)."""
    s_post = scale / (1.0 + n * scale)
    k = np.arange(0, t_val + 1)
    p_nb = 1.0 / (1.0 + n * scale)
    log_w = nbinom.logpmf(k, alpha, p_nb) + poisson.logpmf(t_val - k, n * b)
    log_w -= log_w.max()
    w = np.exp(log_w)
    return w / w.sum(), alpha + k, s_post


def exact_coverage(alpha, scale, b, n, delta_arr, fc_lows, fc_highs, pmf):
    T = len(pmf)
    fc_lows = np.asarray(fc_lows, float)
    fc_highs = np.asarray(fc_highs, float)
    cache = {}

    def mix(t):
        if t not in cache:
            cache[t] = _mixture(t, alpha, scale, b, n)
        return cache[t]

    def cov(t, lo, hi):
        w, a, s = mix(t)
        return float(w @ (gamma_dist.cdf(hi, a=a, scale=s) - gamma_dist.cdf(lo, a=a, scale=s)))

    live = [t for t in range(T) if pmf[t] > 1e-14]
    cov_true_arr = np.zeros(T)
    for t in live:
        cov_true_arr[t] = cov(t, fc_lows[t], fc_highs[t])
    cov_true = float(pmf @ cov_true_arr)

    rows = []
    for h in np.asarray(delta_arr, float) / 2.0:
        clo, chi, cboth = np.zeros(T), np.zeros(T), np.zeros(T)
        for t in live:
            lo, hi = fc_lows[t], fc_highs[t]
            clo[t] = cov(t, lo + h, hi + h)
            chi[t] = cov(t, lo - h, hi - h)
            cboth[t] = max(cov(t, lo + h, hi - h), 0.0) if hi - h > lo + h else 0.0
        rows.append({
            "delta": 2 * h,
            "coverage_true": cov_true,
            "coverage_lo_shift": float(pmf @ clo),
            "coverage_hi_shift": float(pmf @ chi),
            "covers_both_shifts": float(pmf @ cboth),
            "covers_either_shift": float(pmf @ (clo + chi - cboth)),
        })
    return pd.DataFrame(rows)


def exact_rb_diagnostics(rb_ratio_fn, fc_lows, fc_highs, pmf, rb_tol=1e-6):
    """rb_ratio_fn(lams, t) -> array of RB(lams | t)."""
    T = len(pmf)
    ev, viol = np.zeros(T), np.zeros(T)
    for t in range(T):
        if pmf[t] < 1e-12:
            continue
        rb_lo, rb_hi = rb_ratio_fn(np.array([fc_lows[t], fc_highs[t]]), t)
        ev[t] = float((rb_lo < 1.0 - rb_tol) or (rb_hi < 1.0 - rb_tol))
        viol[t] = float(abs(round(rb_lo, 3) - round(rb_hi, 3)) > rb_tol)
    return {"prop_evidence_against": float(pmf @ ev),
            "prop_rb_violation": float(pmf @ viol)}


def tables_3point2(df_summary, example, prior_note, label_tag):
    """The LaTeX tables of example3point2.py, returned as {filename: tex}."""
    out = {}
    type_ii = df_summary.pivot(index="n_sample", columns="delta",
                               values="covers_either_shift").reset_index()
    type_ii = type_ii.rename(columns={
        "n_sample": r"$n$",
        **{d: rf"Coverage $\delta={d:g}$" for d in df_summary["delta"].unique()}})
    type_ii[r"$n$"] = type_ii[r"$n$"].astype(int)
    out["type_ii_fixedb.tex"] = type_ii.to_latex(
        index=False, escape=False, float_format="%.3f",
        caption=("Coverage of at least one of the meaningfully false values "
                 "$\\lambda_{true} \\pm \\delta/2$ for several values of "
                 f"$n$ and $\\delta$ in Example {example}. {prior_note}"),
        label=f"tab:type_ii_fixedb_{label_tag}",
        column_format="l" + "c" * (len(type_ii.columns) - 1), position="t")

    cov_rb = (df_summary.groupby("n_sample", as_index=False).first()
              [["n_sample", "conf_level", "prop_evidence_against", "prop_rb_violation"]].copy())
    cov_rb = cov_rb.rename(columns={
        "n_sample": r"$n$", "conf_level": "Confidence",
        "prop_evidence_against": "Prob. violates evidence",
        "prop_rb_violation": "Prob. violates likelihood ordering"})
    cov_rb[r"$n$"] = cov_rb[r"$n$"].astype(int)
    out["coverage_rb_fixedb.tex"] = cov_rb.to_latex(
        index=False, escape=False, float_format="%.3f",
        caption=("Prior probabilities that FCCI violates evidence "
                 "(includes values that have evidence against them) "
                 "and violates the likelihood ordering "
                 "(excludes values which have higher likelihoods than "
                 f"values included) in Example {example}. {prior_note}"),
        label=f"tab:coverage_rb_fixedb_{label_tag}", column_format="lccc", position="t")

    rename = {
        "n_sample": r"$n$", "coverage_true": r"Coverage of $\lambda$",
        "coverage_lo_shift": r"Coverage of $\lambda - \delta/2$",
        "coverage_hi_shift": r"Coverage of $\lambda + \delta/2$",
        "covers_both_shifts": r"Coverage of both shifts",
        "covers_either_shift": r"Coverage of either shift",
        "prop_evidence_against": r"Proportion evidence against",
        "prop_rb_violation": r"Proportion RB violation"}
    for d in sorted(df_summary["delta"].unique()):
        sub = (df_summary[df_summary["delta"] == d]
               .drop(columns=["delta", "conf_level"]).rename(columns=rename))
        sub[r"$n$"] = sub[r"$n$"].astype(int)
        sub = sub[[r"$n$"] + [c for c in sub.columns if c != r"$n$"]]
        out[f"exact_fixedb_delta_{int(d)}.tex"] = sub.round(4).to_latex(
            index=False, escape=False, float_format="%.4f",
            caption=f"Exact prior-predictive coverage for $\\delta = {d:g}$ "
                    f"in Example {example}. {prior_note}",
            label=f"tab:exact_fixedb_delta_{int(d)}_{label_tag}")
    return out
