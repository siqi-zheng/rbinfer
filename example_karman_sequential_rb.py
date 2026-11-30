"""
sequential_rb.py
================
Sequential relative belief analysis for the Poisson(n·(λ+b)) model.

Round 1:  λ ~ Exp(β)  [= Gamma(1, 1/β)],  b ~ Gamma(α_b, scale_b)
          → uses existing rb_plausible_interval_variable_b unchanged.
          → returns the EXACT marginal posterior for λ on a grid.

Round 2:  π₂(λ) = exact marginal posterior from Round 1  (grid, interpolated)
          b  re-elicited fresh: b ~ Gamma(α_b2, scale_b2)
          → two new private helpers replace the Gamma-prior calls,
            then the same RB machinery runs as normal.

Strength at a point lambda_0 is the posterior probability of all values that has RB smaller 
than RB of lambda_0. 

New private helpers
-------------------
_log_prior_pred_vb_gridlam(t, lam_grid, log_prior_lam, alpha_b, scale_b, n)
    log m(t) with a grid prior for λ and analytic Gamma prior for b.

_posterior_log_probs_on_grid_gridlam(lam_grid, log_mlik_lam, log_prior_lam)
    Normalised log-posterior π(λ|t) when the prior is given as log-densities
    on the same grid.

New public function
-------------------
rb_plausible_interval_variable_b_sequential(
    t2, alpha_b2, scale_b2, n_sample2,
    round1_result, *,
    gamma_credible, lambda_min, lambda_max, n_grid)
    Full RB interval for Round 2.
"""

import numpy as np
from scipy.stats import gamma as gamma_dist
from scipy.special import logsumexp

# ── reuse these from your existing package ────────────────────────────────────
from utils import (
    _log_lik_vb,            # log ∫ f(t|λ,b) π_b(b) db  (analytic Gamma prior on b)
    _rb_credible_region,    # unchanged
    _auto_lambda_max,       # unchanged
)


# ══════════════════════════════════════════════════════════════════════════════
# Step 0 – extract the exact marginal posterior for λ from a Round-1 result
# ══════════════════════════════════════════════════════════════════════════════

def extract_posterior_lam(round1_result: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Derive the exact normalised marginal log-posterior for λ from a
    rb_plausible_interval_variable_b result dict.

    Inside rb_plausible_interval_variable_b the posterior is
        log π(λ|t) ∝ log m(t|λ) + log π(λ)
    where log m(t|λ) = _log_lik_vb(t, λ, α_b, scale_b, n)
    and   log π(λ)   = Gamma(α_lam, scale_lam).logpdf(λ).

    Both arrays are already computed in round1_result:
        "log_integrated_lik"  ← log m(t|λ)  on lambda_grid
        "log_prior_lam"       ← log π(λ)    on lambda_grid
    If your existing function does not store these, pass them in explicitly
    via rb_plausible_interval_variable_b_with_extras (see below).

    Parameters
    ----------
    round1_result : dict returned by rb_plausible_interval_variable_b_with_extras

    Returns
    -------
    lambda_grid      : 1-D array  (n_grid,)
    log_post_lam     : 1-D array  (n_grid,)  — normalised log-posterior for λ
    """
    lambda_grid        = round1_result["lambda_grid"]
    log_integrated_lik = round1_result["log_integrated_lik"]   # log m(t|λ)
    log_prior_lam      = round1_result["log_prior_lam"]        # log π(λ)

    log_post_unnorm = log_integrated_lik + log_prior_lam
    log_post_lam    = log_post_unnorm - logsumexp(log_post_unnorm)
    return lambda_grid, log_post_lam


# ══════════════════════════════════════════════════════════════════════════════
# Step 0b – augmented Round-1 wrapper that stores the extra arrays
# ══════════════════════════════════════════════════════════════════════════════

def rb_plausible_interval_variable_b_with_extras(
    t: int,
    alpha_lam: float, scale_lam: float,
    alpha_b: float,   scale_b: float,
    n_sample: float,
    *,
    gamma_credible: float | None = None,
    lambda_min: float = 0.0,
    lambda_max: float | None = None,
    n_grid: int = 5_000,
) -> dict:
    """
    Identical to rb_plausible_interval_variable_b but additionally stores
    'log_integrated_lik' and 'log_prior_lam' in the result dict so that
    extract_posterior_lam can recover the exact marginal posterior for λ.

    This is the function to call for Round 1 when sequential analysis is
    intended.  For a standalone (non-sequential) run it is a drop-in
    replacement.
    """
    from utils import _log_prior_pred_vb, _posterior_log_probs_on_grid

    if lambda_max is None:
        lambda_max = _auto_lambda_max(alpha_lam, scale_lam, t, n_sample)

    lambda_grid = np.linspace(lambda_min, lambda_max, n_grid)

    # log m(t|λ_i) for each grid point
    log_integrated_lik = np.array(
        [_log_lik_vb(t, lam, alpha_b, scale_b, n_sample) for lam in lambda_grid]
    )

    # log π(λ_i)
    log_prior_lam = gamma_dist.logpdf(lambda_grid, a=alpha_lam, scale=scale_lam)

    # log m(t) = log ∫ m(t|λ) π(λ) dλ
    log_m_t = _log_prior_pred_vb(t, alpha_lam, scale_lam, alpha_b, scale_b, n_sample)

    log_rb  = log_integrated_lik - log_m_t
    rb      = np.exp(log_rb)

    # plausible interval
    plausible_mask = rb > 1.0
    if np.any(plausible_mask):
        pl_lower = float(lambda_grid[np.argmax(plausible_mask)])
        pl_upper = float(lambda_grid[len(plausible_mask) - 1
                                     - np.argmax(plausible_mask[::-1])])
    else:
        pl_lower = pl_upper = float("nan")

    rb_estimate = float(lambda_grid[np.argmax(rb)])

    # posterior for strength
    log_post = _posterior_log_probs_on_grid(
        lambda_grid, log_integrated_lik, alpha_lam, scale_lam
    )
    post_probs = np.exp(log_post)
    strength   = float(post_probs[plausible_mask].sum())

    credible_region = None
    if gamma_credible is not None:
        if not 0 < gamma_credible < 1:
            raise ValueError("gamma_credible must be in (0, 1).")
        credible_region = _rb_credible_region(lambda_grid, rb, post_probs, gamma_credible)

    return {
        "interval":           (pl_lower, pl_upper),
        "rb_estimate":        rb_estimate,
        "strength":           strength,
        "rb_ratio":           rb,
        "lambda_grid":        lambda_grid,
        "log_m_t":            float(log_m_t),
        "credible_region":    credible_region,
        # extras for sequential chaining ↓
        "log_integrated_lik": log_integrated_lik,
        "log_prior_lam":      log_prior_lam,
    }


# ══════════════════════════════════════════════════════════════════════════════
# New private helpers for Round 2
# ══════════════════════════════════════════════════════════════════════════════

def _log_prior_pred_vb_gridlam(
    t: int,
    lambda_grid: np.ndarray,
    log_prior_lam: np.ndarray,
    alpha_b: float, scale_b: float,
    n_sample: float,
) -> float:
    """
    log m(t) when λ has a grid prior and b ~ Gamma(α_b, scale_b).

    log m(t) = log ∫ m(t|λ) π(λ) dλ
             ≈ logsumexp_i [ log m(t|λ_i) + log π(λ_i) ]

    where log π(λ_i) is supplied as log_prior_lam (the Round-1 posterior).
    The grid spacing Δλ is uniform and cancels in the RB ratio, so we omit it.

    Parameters
    ----------
    t             : observed count
    lambda_grid   : (n_grid,) λ values
    log_prior_lam : (n_grid,) log π(λ_i)  — the Round-1 marginal posterior
    alpha_b, scale_b : Gamma hyper-params for the re-elicited b prior
    n_sample      : exposure

    Returns
    -------
    float  log m(t)
    """
    log_mlik = np.array(
        [_log_lik_vb(t, lam, alpha_b, scale_b, n_sample) for lam in lambda_grid]
    )
    return float(logsumexp(log_mlik + log_prior_lam))


def _posterior_log_probs_on_grid_gridlam(
    log_integrated_lik: np.ndarray,
    log_prior_lam: np.ndarray,
) -> np.ndarray:
    """
    Normalised log-posterior π(λ|t) when the prior is given as a log-density
    array on the same grid.

        log π(λ_i | t) ∝ log m(t|λ_i) + log π(λ_i)

    This is the exact analogue of _posterior_log_probs_on_grid but for a
    grid prior instead of a parametric Gamma.

    Parameters
    ----------
    log_integrated_lik : (n_grid,)  log m(t|λ_i)
    log_prior_lam      : (n_grid,)  log π(λ_i)   — Round-1 posterior

    Returns
    -------
    log_post : (n_grid,)  normalised
    """
    log_post_unnorm = log_integrated_lik + log_prior_lam
    return log_post_unnorm - logsumexp(log_post_unnorm)


# ══════════════════════════════════════════════════════════════════════════════
# Round 2 – RB inference with exact λ posterior as prior
# ══════════════════════════════════════════════════════════════════════════════

def rb_plausible_interval_variable_b_sequential(
    t2: int,
    alpha_b2: float, scale_b2: float,
    n_sample2: float,
    round1_result: dict,
    *,
    gamma_credible: float | None = None,
    lambda_min: float = 0.0,
    lambda_max: float | None = None,
    n_grid: int | None = None,
    rb_cutoff: float = 1.0,
) -> dict:
    """
    RB plausible interval for λ — sequential Round 2.

    The prior for λ is the EXACT marginal posterior from Round 1, stored
    as a grid array in round1_result.  No parametric fitting is applied.
    The background b is re-elicited independently as Gamma(α_b2, scale_b2).

    Parameters
    ----------
    t2               : int    observed count for the second dataset
    alpha_b2, scale_b2 : float  re-elicited Gamma prior for b in Round 2
    n_sample2        : float  exposure for the second dataset
    round1_result    : dict   output of rb_plausible_interval_variable_b_with_extras
    gamma_credible   : float | None  optional γ-credible RB region
    lambda_min       : float  grid lower bound (default 0)
    lambda_max       : float | None  grid upper bound
                       defaults to the same upper bound used in Round 1
    n_grid           : int | None  grid size; defaults to Round-1 grid size
    rb_cutoff        : float  plausible-region threshold (default 1.0)

    Returns
    -------
    dict with keys matching rb_plausible_interval_variable_b:
        "interval"           : (lower, upper) plausible interval
        "rb_estimate"        : float  λ at argmax RB
        "strength"           : float  Π(Pl(t₂) | t₂)
        "rb_ratio"           : ndarray  RB(λ|t₂) on lambda_grid
        "lambda_grid"        : ndarray
        "log_m_t"            : float  log m(t₂)
        "credible_region"    : (lower, upper) | None
        "log_integrated_lik" : ndarray  log m(t₂|λ)  — for further chaining
        "log_prior_lam"      : ndarray  log π₂(λ)    — for further chaining
    """
    # ── Recover exact Round-1 marginal posterior for λ ────────────────────
    lambda_grid_r1, log_prior_lam = extract_posterior_lam(round1_result)

    # ── Build Round-2 lambda grid ─────────────────────────────────────────
    if lambda_max is None:
        lambda_max = float(lambda_grid_r1[-1])      # reuse Round-1 upper bound
    if n_grid is None:
        n_grid = len(lambda_grid_r1)                # reuse Round-1 resolution

    lambda_grid = np.linspace(lambda_min, lambda_max, n_grid)

    # Interpolate the Round-1 log-posterior onto the new grid
    # (If grids are identical this is a no-op up to floating-point noise.)
    log_prior_lam_interp = np.interp(lambda_grid, lambda_grid_r1, log_prior_lam)
    # Re-normalise after interpolation
    log_prior_lam_interp -= logsumexp(log_prior_lam_interp)

    # ── log m(t₂ | λ_i) = ∫ f(t₂|λ_i,b) π_b2(b) db  (analytic, Gamma on b) ─
    log_integrated_lik = np.array(
        [_log_lik_vb(t2, lam, alpha_b2, scale_b2, n_sample2) for lam in lambda_grid]
    )

    # ── log m(t₂) = logsumexp [ log m(t₂|λ_i) + log π₂(λ_i) ] ──────────
    log_m_t = float(logsumexp(log_integrated_lik + log_prior_lam_interp))

    # ── RB ratio ─────────────────────────────────────────────────────────
    log_rb = log_integrated_lik - log_m_t
    rb     = np.exp(log_rb)

    # ── Plausible interval ────────────────────────────────────────────────
    plausible_mask = rb > rb_cutoff
    if np.any(plausible_mask):
        pl_lower = float(lambda_grid[np.argmax(plausible_mask)])
        pl_upper = float(lambda_grid[len(plausible_mask) - 1
                                     - np.argmax(plausible_mask[::-1])])
    else:
        pl_lower = pl_upper = float("nan")

    # ── RB estimate ───────────────────────────────────────────────────────
    rb_estimate = float(lambda_grid[np.argmax(rb)])

    # ── Posterior for strength  π(λ|t₂) ∝ m(t₂|λ) · π₂(λ) ──────────────
    log_post = _posterior_log_probs_on_grid_gridlam(
        log_integrated_lik, log_prior_lam_interp
    )
    post_probs = np.exp(log_post)
    strength   = float(post_probs[plausible_mask].sum())

    # ── Optional γ-credible RB region ────────────────────────────────────
    credible_region = None
    if gamma_credible is not None:
        if not 0 < gamma_credible < 1:
            raise ValueError("gamma_credible must be in (0, 1).")
        credible_region = _rb_credible_region(lambda_grid, rb, post_probs, gamma_credible)

    return {
        "interval":           (pl_lower, pl_upper),
        "rb_estimate":        rb_estimate,
        "strength":           strength,
        "rb_ratio":           rb,
        "lambda_grid":        lambda_grid,
        "log_m_t":            float(log_m_t),
        "credible_region":    credible_region,
        # stored for potential Round-3 chaining ↓
        "log_integrated_lik": log_integrated_lik,
        "log_prior_lam":      log_prior_lam_interp,
    }





    # ── Round 3 (optional — chain further) ───────────────────────────────────
    # alpha_b3, rate_b3 = elicit_gamma_prior(...)
    # r3 = rb_plausible_interval_variable_b_sequential(
    #     t3, alpha_b3, 1/rate_b3, n3, round1_result=r2, gamma_credible=0.95
    # )


# ══════════════════════════════════════════════════════════════════════════════
# Sequential strength-at-a-point  (exact grid prior for λ, fresh Gamma for b)
# ══════════════════════════════════════════════════════════════════════════════

def _rb_ratio_at_point_gridlam(
    lambda_null: float,
    t: int,
    lambda_grid: np.ndarray,
    log_prior_lam: np.ndarray,
    alpha_b: float, scale_b: float,
    n_sample: float,
    log_m_t: float,
) -> float:
    """
    RB(λ_0 | t) = m(t | λ_0) / m(t)  with a grid prior for λ.

    m(t | λ_0) = ∫ f(t | λ_0, b) π_b(b) db  — computed via _log_lik_vb.
    m(t)        — supplied as log_m_t (already computed by the caller).

    Parameters
    ----------
    lambda_null   : the point λ_0 to evaluate
    t             : observed count
    lambda_grid   : (n_grid,) — only used to check interpolation range
    log_prior_lam : (n_grid,) normalised log prior for λ (Round-1 posterior)
    alpha_b, scale_b : Gamma hyper-params for b
    n_sample      : exposure
    log_m_t       : log m(t) pre-computed by _log_prior_pred_vb_gridlam

    Returns
    -------
    float  RB(λ_0 | t)
    """
    log_mlik_null = _log_lik_vb(t, lambda_null, alpha_b, scale_b, n_sample)
    return float(np.exp(log_mlik_null - log_m_t))


def strength_at_a_point_variable_b_sequential(
    t: int,
    alpha_b: float, scale_b: float,
    n_sample: float,
    round_result: dict,
    lambda_null: float,
    *,
    lambda_min: float = 0.0,
    lambda_max: float | None = None,
    n_grid: int | None = None,
) -> dict:
    """
    Relative belief ratio and strength of evidence at λ_0 — sequential model.

    The prior for λ is the EXACT marginal posterior from Round 1 (grid).
    The background b is re-elicited fresh as Gamma(α_b, scale_b).

    Mirrors strength_at_a_point_variable_b exactly, but replaces:
        • gamma.logpdf  →  log_prior_lam  (Round-1 grid posterior)
        • _log_prior_pred_vb  →  _log_prior_pred_vb_gridlam
        • _posterior_log_probs_on_grid  →  _posterior_log_probs_on_grid_gridlam

    Parameters
    ----------
    t                : int    observed count
    alpha_b, scale_b : float  re-elicited Gamma prior for b
    n_sample         : float  exposure
    round_result     : dict   output of rb_plausible_interval_variable_b_with_extras
    lambda_null      : float  λ_0 for H_0
    lambda_min       : float  grid lower bound (default 0)
    lambda_max       : float | None  defaults to Round-1 upper bound
    n_grid           : int  | None  defaults to Round-1 grid size

    Returns
    -------
    dict with keys
        "rb_ratio"   : float  RB(λ_0 | t)           — omitted if RB == 1
        "evidence"   : str    directional verdict
        "strength"   : float  Π({ λ : RB(λ|t) < RB(λ_0|t) } | t)
                              or None when RB(λ_0|t) == 1
    """
    # ── Recover exact Round-1 marginal posterior for λ ────────────────────
    lambda_grid_r1, log_prior_lam_r1 = extract_posterior_lam(round_result)

    # ── Build Round-2 λ grid ─────────────────────────────────────────────
    if lambda_max is None:
        lambda_max = float(lambda_grid_r1[-1])
    if n_grid is None:
        n_grid = len(lambda_grid_r1)

    lambda_grid = np.linspace(lambda_min, lambda_max, n_grid)

    # Interpolate Round-1 log-posterior onto the new grid and re-normalise
    log_prior_lam = np.interp(lambda_grid, lambda_grid_r1, log_prior_lam_r1)
    log_prior_lam -= logsumexp(log_prior_lam)

    # ── log m(t) with grid prior for λ ───────────────────────────────────
    # Compute once
    log_integrated_lik = np.array(
        [_log_lik_vb(t, lam, alpha_b, scale_b, n_sample) for lam in lambda_grid]
    )
    log_m_t = float(logsumexp(log_integrated_lik + log_prior_lam))

    # ── RB(λ_0 | t) ──────────────────────────────────────────────────────
    cutoff = _rb_ratio_at_point_gridlam(
        lambda_null, t, lambda_grid, log_prior_lam, alpha_b, scale_b, n_sample, log_m_t
    )

    # ── Early exit: λ_0 sits exactly on the prior-predictive boundary ────
    if float(cutoff) == 1.0:
        # Early-exit — consistent with normal-path callers
        return {
            "rb_ratio": None,
            "evidence": "Neither In Favor or Against",
            "strength": None,
        }
    rb = np.exp(log_integrated_lik - log_m_t)

    # ── Posterior π(λ | t) with grid prior ───────────────────────────────
    log_post   = _posterior_log_probs_on_grid_gridlam(log_integrated_lik, log_prior_lam)
    post_probs = np.exp(log_post)

    # ── Strength  S(λ_0, t) = Π({ λ : RB(λ|t) < RB(λ_0|t) } | t) ───────
    # Region of λ values with RB *at or above* the cutoff (same as original)
    eif_plausible_mask = rb >= cutoff
    strength = 1.0 - float(post_probs[eif_plausible_mask].sum())

    # ── Evidence string ───────────────────────────────────────────────────
    if cutoff > 1.0:
        e_string = "In Favor. Large value of strength indicates strong evidence in favor."
    else:
        e_string = "Against. Small value of strength indicates strong evidence against."

    return {
        "rb_ratio": cutoff,
        "evidence": e_string,
        "strength": strength,
    }

# ══════════════════════════════════════════════════════════════════════════════
# Example usage
# ══════════════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    from utils import elicit_exp_rate, elicit_gamma_prior

    # ── Prior elicitation for Round 1 ────────────────────────────────────────
    exp_rate  = elicit_exp_rate(x_lower=0, x_upper=5.0, target_prob=0.9)
    alpha_lam = 1.0
    scale_lam = 1.0 / exp_rate                          # Exp(β) = Gamma(1, 1/β)

    alpha_b1, rate_b1 = elicit_gamma_prior(
        mode_target=2.88, x_lower=2.88-0.13, x_upper=2.88+0.13, target_prob=0.95
    )
    scale_b1 = 1.0 / rate_b1

    print(f"Round 1 prior — λ: Exp(rate={exp_rate:.4f}), "
          f"b: Gamma(α={alpha_b1:.4f}, scale={scale_b1:.4f})\n")

    # ── Round 1 ───────────────────────────────────────────────────────────────
    t1, n1 = 0, 1.0
    r1 = rb_plausible_interval_variable_b_with_extras(
        t1, alpha_lam, scale_lam,
        alpha_b1, scale_b1, n1,
        gamma_credible=0.95,
        n_grid=5_000,
    )
    print("── Round 1 ──────────────────────────────────────")
    print(f"  Plausible interval : {r1['interval']}")
    print(f"  RB estimate (λ)    : {r1['rb_estimate']:.4f}")
    print(f"  Strength           : {r1['strength']:.4f}")
    print(f"  95% credible region: {r1['credible_region']}\n")

    rbr1 = strength_at_a_point_variable_b_sequential(
    t1,alpha_b1, scale_b1,n1,r1, 0)
    print(rbr1)
    # ── Re-elicit b prior for Round 2 ────────────────────────────────────────
    alpha_b2, rate_b2 = elicit_gamma_prior(
        mode_target=12.3, x_lower=12.3-0.6, x_upper=12.3+.6, target_prob=0.95
    )
    scale_b2 = 1.0 / rate_b2
    print(f"Round 2 prior — λ: exact Round-1 posterior (grid), "
          f"b: Gamma(α={alpha_b2:.4f}, scale={scale_b2:.4f})\n")

    # ── Round 2 ───────────────────────────────────────────────────────────────
    t2, n2 = 11, 1.0
    r2 = rb_plausible_interval_variable_b_sequential(
        t2, alpha_b2, scale_b2, n2,
        round1_result=r1,
        gamma_credible=0.95,
    )
    print("── Round 2 (exact sequential prior for λ) ───────")
    print(f"  Plausible interval : {r2['interval']}")
    print(f"  RB estimate (λ)    : {r2['rb_estimate']:.4f}")
    print(f"  Strength           : {r2['strength']:.4f}")
    print(f"  95% credible region: {r2['credible_region']}")
    rbr2 = strength_at_a_point_variable_b_sequential(
    t2,alpha_b2, scale_b2,n2,r2, 0)
    print(rbr2)