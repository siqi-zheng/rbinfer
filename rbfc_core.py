"""
Core routines for comparing the relative-belief (RB) plausible interval and
the Feldman-Cousins confidence interval (FCCI) under

    T | lambda ~ Poisson(n * (lambda + b)),   lambda ~ Gamma(alpha, scale).

Self-contained (numpy/scipy only) so it runs without R.  The FC construction
is the standard likelihood-ratio ordering of Feldman & Cousins (1998); it is
validated against their published Table IV/V in `_selftest()`.
"""

import numpy as np
from scipy import integrate, optimize
from scipy.special import gammaincc, gammaln, xlogy
from scipy.stats import gamma as gamma_dist
from scipy.stats import poisson


# ---------------------------------------------------------------------------
# Prior elicitation (same as utils.elicit_exp_rate in Example 3.1)
# ---------------------------------------------------------------------------
def elicit_exp_rate(lower, upper, prob):
    """Rate beta of an Exponential prior with P(lower < lambda < upper) = prob
    (lower = 0 in Example 3.1)."""
    if lower != 0:
        raise NotImplementedError
    return -np.log(1.0 - prob) / upper


# ---------------------------------------------------------------------------
# Likelihood, prior predictive, RB ratio
# ---------------------------------------------------------------------------
def log_pois(t, mu):
    return xlogy(t, mu) - mu - gammaln(t + 1.0)


def log_marginal(t, alpha, scale, b, n):
    """log m(t) = log int Pois(t; n(lam+b)) Gamma(lam; alpha, scale) dlam."""
    beta = 1.0 / scale
    if alpha == 1.0:
        # closed form with u = lam + b
        x = (n + beta) * b
        q = gammaincc(t + 1.0, x) if x > 0 else 1.0
        if q > 1e-280:
            logq = np.log(q)
        else:   # Q(t+1, x) = P(Pois(x) <= t), summed in log space
            from scipy.special import logsumexp
            k = np.arange(int(t) + 1)
            logq = logsumexp(log_pois(k, x))
        return (np.log(beta) + beta * b + xlogy(t, n)
                - (t + 1.0) * np.log(n + beta) + logq)
    # generic numerical integration around the likelihood mode
    lam_hat = max(0.0, t / n - b)
    ref = log_pois(t, n * (lam_hat + b)) + gamma_dist.logpdf(
        max(lam_hat, 1e-12), alpha, scale=scale)
    f = lambda l: np.exp(log_pois(t, n * (l + b))
                         + gamma_dist.logpdf(l, alpha, scale=scale) - ref)
    val, _ = integrate.quad(f, 0, np.inf, points=None, limit=500)
    return np.log(val) + ref


def log_rb(lam, t, alpha, scale, b, n):
    """log RB(lam | t) = log f(t | lam) - log m(t)."""
    return log_pois(t, n * (np.asarray(lam) + b)) - log_marginal(t, alpha, scale, b, n)


def rb_plausible_interval(t, alpha, scale, b, n):
    """{lam >= 0 : RB(lam | t) > 1}.  The likelihood is unimodal in lam with
    mode max(0, t/n - b), so the set is an interval; endpoints by brentq."""
    lm = log_marginal(t, alpha, scale, b, n)
    g = lambda l: log_pois(t, n * (l + b)) - lm
    mode = max(0.0, t / n - b)
    if g(mode) <= 0:              # (cannot happen: max lik >= marginal)
        return mode, mode
    # lower
    if g(0.0) > 0:
        lo = 0.0
    else:
        lo = optimize.brentq(g, 0.0, mode, xtol=1e-12)
    # upper
    hi_br = max(mode, 1.0) * 2 + 10.0 / n
    while g(hi_br) > 0:
        hi_br *= 2
    hi = optimize.brentq(g, mode, hi_br, xtol=1e-12)
    return lo, hi


def rb_table(t_max, alpha, scale, b, n):
    lo = np.empty(t_max + 1)
    hi = np.empty(t_max + 1)
    for t in range(t_max + 1):
        lo[t], hi[t] = rb_plausible_interval(t, alpha, scale, b, n)
    return lo, hi


# ---------------------------------------------------------------------------
# Feldman-Cousins (Poisson with known background)
# ---------------------------------------------------------------------------
def fc_acceptance(mu_s, B, cl):
    """FC acceptance set [t_lo, t_hi] for signal mean mu_s, background B.
    t is ranked by R(t) = P(t | mu_s+B) / P(t | max(0, t-B)+B); exact ties
    (only at mu_s = 0, where R = 1 for every t <= B) enter as one block, so the
    acceptance region at mu_s = 0 always contains t = 0 and FC is never empty."""
    mean = mu_s + B
    t = np.arange(0, int(mean + 12.0 * np.sqrt(mean + 1.0) + 15) + 1)
    p = poisson.pmf(t, mean)
    s_best = np.maximum(0.0, t - B)
    logR = log_pois(t, mean) - log_pois(t, s_best + B)
    order = np.lexsort((-t, -logR))
    cum = np.cumsum(p[order])
    k = min(np.searchsorted(cum, cl - 1e-14) + 1, t.size)
    thr = logR[order[k - 1]] - 1e-12           # include the whole tie block
    acc = t[logR >= thr]
    return acc.min(), acc.max()


def fc_interval(t_obs, B, cl, step=None, mu_max=None):
    """FC interval for the TOTAL signal mu_s = n*lambda, refined by bisection.
    Interval = {mu_s : t_obs in A(mu_s)}."""
    if mu_max is None:
        mu_max = t_obs + 10 * np.sqrt(t_obs + 1) + 20
    if step is None:
        step = min(0.005, mu_max / 20000)
    grid = np.arange(0, mu_max + step, step)
    inside = np.empty(grid.size, bool)
    for i, m in enumerate(grid):
        a, c = fc_acceptance(m, B, cl)
        inside[i] = (a <= t_obs <= c)
    idx = np.flatnonzero(inside)
    if idx.size == 0:
        return np.nan, np.nan
    i_lo, i_hi = idx[0], idx[-1]

    def contains(m):
        a, c = fc_acceptance(m, B, cl)
        return a <= t_obs <= c

    # refine lower
    if i_lo == 0:
        lo = 0.0
    else:
        a, c = grid[i_lo - 1], grid[i_lo]
        for _ in range(40):
            mid = 0.5 * (a + c)
            a, c = (a, mid) if contains(mid) else (mid, c)
        lo = c
    a, c = grid[i_hi], grid[i_hi + 1] if i_hi + 1 < grid.size else grid[i_hi] + step
    for _ in range(40):
        mid = 0.5 * (a + c)
        a, c = (mid, c) if contains(mid) else (a, mid)
    hi = a
    return lo, hi


def fc_table(t_max, B, cl, mu_max, step, refine=25):
    """FC intervals (total-signal units) for every t = 0..t_max at once:
    scan acceptance sets over a mu grid, then refine every endpoint by
    bisection between neighbouring grid points (so coverage is exact)."""
    grid = np.arange(0, mu_max + step, step)
    acc = np.array([fc_acceptance(m, B, cl) for m in grid])
    lo = np.full(t_max + 1, np.nan)
    hi = np.full(t_max + 1, np.nan)

    def contains(m, t):
        a, c = fc_acceptance(m, B, cl)
        return a <= t <= c

    for t in range(t_max + 1):
        ok = np.flatnonzero((acc[:, 0] <= t) & (t <= acc[:, 1]))
        if not ok.size:
            continue
        i, j = ok[0], ok[-1]
        if i == 0:
            lo[t] = 0.0
        else:
            a, c = grid[i - 1], grid[i]
            for _ in range(refine):
                mid = 0.5 * (a + c)
                a, c = (a, mid) if contains(mid, t) else (mid, c)
            lo[t] = c
        a, c = grid[j], grid[j] + step
        for _ in range(refine):
            mid = 0.5 * (a + c)
            a, c = (mid, c) if contains(mid, t) else (a, mid)
        hi[t] = a
    return lo, hi, grid, acc


# ---------------------------------------------------------------------------
# Frequentist properties of an interval table {[lo(t), hi(t)]}
# ---------------------------------------------------------------------------
def coverage(lam, n, b, lo, hi):
    t = np.arange(lo.size)
    p = poisson.pmf(t, n * (lam + b))
    return np.dot(p, (lo <= lam) & (lam <= hi))


def expected_length(lam, n, b, lo, hi):
    t = np.arange(lo.size)
    p = poisson.pmf(t, n * (lam + b))
    return np.dot(p, np.nan_to_num(hi - lo))


def _selftest():
    # Feldman & Cousins (1998) Table IV (90% CL) for b = 0 and b = 3
    ref = {(0, 0.0): (0.00, 2.44), (1, 0.0): (0.11, 4.36), (2, 0.0): (0.53, 5.91),
           (3, 0.0): (1.10, 7.42), (5, 0.0): (1.84, 9.99), (0, 3.0): (0.00, 1.08),
           (3, 3.0): (0.00, 4.42), (6, 3.0): (0.15, 8.47), (10, 3.0): (2.33, 14.53)}
    for (n0, B), (rl, ru) in ref.items():
        l, u = fc_interval(n0, B, 0.90)
        print(f"FC n0={n0:2d} b={B}: [{l:.2f}, {u:.2f}]  ref [{rl:.2f}, {ru:.2f}]")


if __name__ == "__main__":
    _selftest()
