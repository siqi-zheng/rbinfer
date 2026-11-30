import math
from scipy.optimize import brentq
from scipy.stats import poisson, nbinom, gamma, norm
import numpy as np
from scipy.special import logsumexp
import warnings
import os
import winreg

# ── Relative Belief Inference (Evans Framework) ──────────────────────────────
# Reference: Evans, M. (2015). Measuring Statistical Evidence Using Relative
#            Belief. CRC Press / Chapman & Hall.
#
# Core identity:  RB_Ψ(ψ | x) = π_Ψ(ψ | x) / π_Ψ(ψ)
#                              = m(x | ψ)    / m(x)
#
# Plausible region:  Pl_Ψ(x) = { ψ : RB_Ψ(ψ | x) > 1 }
# Strength:          S(x)    = Π_Ψ( Pl_Ψ(x) | x )   [posterior prob. of Pl]
# ─────────────────────────────────────────────────────────────────────────────


# ── shared helpers ────────────────────────────────────────────────────────────

def _auto_lambda_max(alpha: float, scale: float,
                     t: int, n_sample: float,
                     factor: float = 8.0) -> float:
    """
    Heuristic upper bound for the λ grid.
    Posterior mean ≈ (α + t) / (1/scale + n_sample); take `factor` × that.
    """
    posterior_mean_approx = (alpha + t) / (1.0 / scale + n_sample)
    return max(posterior_mean_approx * factor, 1e-6)


def _posterior_log_probs_on_grid(lambda_grid: np.ndarray,
                                  log_integrated_lik: np.ndarray,
                                  alpha: float, scale: float) -> np.ndarray:
    """
    Normalised log-posterior on a grid:  π(λ | t) ∝ m(t | λ) · π(λ)

    Parameters
    ----------
    lambda_grid        : 1-D array of λ values
    log_integrated_lik : log m(t | λ) at each grid point
    alpha, scale       : Gamma(α, scale) prior hyper-parameters for λ

    Returns
    -------
    log_post : 1-D array of normalised log-posterior values
    """
    log_prior       = gamma.logpdf(lambda_grid, a=alpha, scale=scale)
    log_post_unnorm = log_integrated_lik + log_prior
    log_post_unnorm -= logsumexp(log_post_unnorm)   # normalise in log-space
    return log_post_unnorm


def _rb_credible_region_achive(lambda_grid: np.ndarray,
                         rb: np.ndarray,
                         post_probs: np.ndarray,
                         gamma: float) -> tuple[float, float]:
    """
    γ-credible relative belief region  { λ : RB(λ | t) ≥ c_γ }.

    Grid points are sorted from highest to lowest RB; posterior mass is
    accumulated until ≥ γ is reached.  The bounding interval is returned.

    Parameters
    ----------
    lambda_grid : grid of λ values
    rb          : relative belief ratios on the same grid
    post_probs  : normalised posterior probabilities on the same grid
    gamma       : desired posterior coverage in (0, 1)

    Returns
    -------
    (lower, upper) of the γ-credible relative belief interval
    """
    sorted_idx = np.argsort(rb)[::-1]          # descending RB
    cumulative  = np.cumsum(post_probs[sorted_idx])
    cut         = np.searchsorted(cumulative, gamma)
    included    = sorted_idx[: cut + 1]
    return float(lambda_grid[included].min()), float(lambda_grid[included].max())

def _rb_credible_region(lambda_grid: np.ndarray,
                         rb: np.ndarray,
                         post_probs: np.ndarray,
                         gamma: float) -> tuple[float, float]:
    """
    γ-credible relative belief region  { λ : RB(λ | t) ≥ c_γ }.
    Grid points are sorted from highest to lowest RB; posterior mass is
    accumulated until ≥ γ is reached to find the threshold c_gamma.
    
    The bounding interval is returned by interpolating the exact points
    where RB(λ) == c_gamma, ensuring equal RB ratios at both endpoints.

    Parameters
    ----------
    lambda_grid : grid of λ values
    rb          : relative belief ratios on the same grid
    post_probs  : normalised posterior probabilities on the same grid
    gamma       : desired posterior coverage in (0, 1)

    Returns
    -------
    (lower, upper) of the γ-credible relative belief interval
    """
    # 1. Find the RB threshold (c_gamma) that meets the posterior coverage
    sorted_idx = np.argsort(rb)[::-1]          # descending RB
    cumulative = np.cumsum(post_probs[sorted_idx])
    cut        = np.searchsorted(cumulative, gamma)
    
    # Safety catch for numerical edges
    cut = min(cut, len(rb) - 1)
    c_gamma    = rb[sorted_idx[cut]]

    # 2. Find the exact boundaries via interpolation
    mode_idx = np.argmax(rb)
    
    # -- Left Boundary --
    if rb[0] >= c_gamma:
        # Truncated at zero
        lam_L = float(lambda_grid[0])
    else:
        # np.interp needs the x-coordinates (RB) to be monotonically increasing
        # On the left side of the mode, RB is increasing
        rb_left = rb[:mode_idx + 1]
        lam_left = lambda_grid[:mode_idx + 1]
        lam_L = float(np.interp(c_gamma, rb_left, lam_left))
        
    # -- Right Boundary --
    if rb[-1] >= c_gamma:
        # Hits the upper limit of the defined grid
        lam_U = float(lambda_grid[-1])
    else:
        # On the right side of the mode, RB is decreasing.
        # We must reverse the arrays so RB becomes monotonically increasing for np.interp
        rb_right = rb[mode_idx:][::-1]
        lam_right = lambda_grid[mode_idx:][::-1]
        lam_U = float(np.interp(c_gamma, rb_right, lam_right))
        
    return lam_L, lam_U
# ── Case 1: Fixed (known) background ─────────────────────────────────────────

def rb_ratio_fixed_b(
    lambda_grid, t: int,
    alpha: float, scale: float,
    b: float, n_sample: float,
) -> tuple[np.ndarray, float]:
    """
    Relative belief ratio RB(λ | t) on a grid — fixed-background model.

    Model
    -----
    T | λ  ~  Poisson( n_sample · (λ + b) )
    λ      ~  Gamma(α, scale=1/rate)

    Identity
    --------
    log RB(λ | t) = log f(t | λ) − log m(t)
      log f(t | λ) = _log_lik(t, λ, b, n_sample)
      log m(t)     = _log_prior_pred(t, α, scale, b, n_sample)

    Parameters
    ----------
    lambda_grid : array-like  grid of λ values (≥ 0)
    t           : int         observed count
    alpha       : float       Gamma prior shape
    scale       : float       Gamma prior scale (= 1/rate)
    b           : float       known background rate
    n_sample    : float       exposure / sample size

    Returns
    -------
    rb      : np.ndarray  RB(λ | t) at each grid point
    log_m_t : float       log prior predictive log m(t)
    """
    lambda_grid = np.asarray(lambda_grid, dtype=float)
    log_m_t     = _log_prior_pred(t, alpha, scale, b, n_sample)
    log_rb      = np.array(
        [_log_lik(t, lam, b, n_sample) - log_m_t for lam in lambda_grid]
    )
    return np.exp(log_rb), float(log_m_t)

def rb_plausible_interval_fixed_b(
    t: int,
    alpha: float, scale: float,
    b: float, n_sample: float,
    *,
    gamma_credible: float | None = None,
    lambda_min: float = 0.0,
    lambda_max: float | None = None,
    n_grid: int = 5_0000,
    rb_cutoff: float = 1.0,
    strength_in_favor_cutoff: float | None = None
) -> dict:
    """
    Relative belief plausible interval for λ — fixed-background model.

    Plausible region  Pl(t) = { λ : RB(λ | t) > 1 }
                             = { λ : f(t | λ)  > m(t) }

    Optionally also returns a γ-credible RB region, i.e. the smallest set
    { λ : RB(λ | t) ≥ c } whose posterior probability is ≥ γ.

    Parameters
    ----------
    t              : int           observed count
    alpha          : float         Gamma prior shape for λ
    scale          : float         Gamma prior scale for λ
    b              : float         known background rate
    n_sample       : float         exposure
    gamma_credible : float | None  if given (e.g. 0.95), compute γ-credible RB
                                   region in addition to the plausible interval
    lambda_min     : float         grid lower bound  (default 0)
    lambda_max     : float         grid upper bound  (auto if None)
    n_grid         : int           number of grid points (default 5 000)

    Returns
    -------
    dict with keys
      "interval"        : (lower, upper)  plausible interval
      "rb_estimate"     : float           λ at argmax RB  (= MLE)
      "strength"        : float           Π( Pl(t) | t )
      "rb_ratio"        : np.ndarray      RB values on the grid
      "lambda_grid"     : np.ndarray      λ grid
      "log_m_t"         : float           log m(t)
      "credible_region" : (lower, upper) | None
    """
    if lambda_max is None:
        lambda_max = _auto_lambda_max(alpha, scale, t, n_sample)

    lambda_grid = np.linspace(lambda_min, lambda_max, n_grid)
    rb, log_m_t = rb_ratio_fixed_b(lambda_grid, t, alpha, scale, b, n_sample)

    # plausible region
    plausible_mask = rb > rb_cutoff
    if np.any(plausible_mask):
        pl_lower = lambda_grid[np.argmax(plausible_mask)]
        pl_upper = lambda_grid[len(plausible_mask) - 1
                                - np.argmax(plausible_mask[::-1])]
    else:
        pl_lower = pl_upper = float("nan")

    # RB estimate
    rb_estimate = float(lambda_grid[np.argmax(rb)])

    # strength  S(t) = Π( Pl(t) | t )
    log_integrated_lik = np.array(
        [_log_lik(t, lam, b, n_sample) for lam in lambda_grid]
    )
    log_post  = _posterior_log_probs_on_grid(lambda_grid, log_integrated_lik,
                                              alpha, scale)
    post_probs = np.exp(log_post)
    strength   = float(post_probs[plausible_mask].sum())

    # optional γ-credible RB region
    credible_region = None
    if gamma_credible is not None:
        if not 0 < gamma_credible < 1:
            raise ValueError("gamma_credible must be in (0, 1).")
        credible_region = _rb_credible_region(
            lambda_grid, rb, post_probs, gamma_credible
        )

    # optional evidence in favor RB region
    strength_in_favor = None
    eif_pl_lower = None
    eif_pl_upper = None
    if strength_in_favor_cutoff is not None:
        # plausible region
        if strength_in_favor_cutoff <= 1:
            raise ValueError("strength_in_favor_cutoff must be > 1 for evidence in favor.")
        eif_plausible_mask = rb >= strength_in_favor_cutoff
        if np.any(eif_plausible_mask):                          # ← fixed mask
            eif_pl_lower = lambda_grid[np.argmax(eif_plausible_mask)]
            eif_pl_upper = lambda_grid[len(eif_plausible_mask) - 1
                                    - np.argmax(eif_plausible_mask[::-1])]
        else:
            eif_pl_lower = eif_pl_upper = float("nan")
        strength_in_favor = 1-float(post_probs[eif_plausible_mask].sum())
        
    return {
        "interval":        (float(pl_lower), float(pl_upper)),
        "rb_estimate":     rb_estimate,
        "strength":        strength,
        "rb_ratio":        rb,
        "lambda_grid":     lambda_grid,
        "log_m_t":         log_m_t,
        "credible_region": credible_region,
        "eif_interval":    (eif_pl_lower, eif_pl_upper),
        "strength_in_favor": strength_in_favor,
    }

def strength_at_a_point_fixed_b(
    t: int,
    alpha_lam: float, scale_lam: float,
    b: float, n_sample: float,
    lambda_null: float | None = None,
    *,
    lambda_min: float = 0.0,
    lambda_max: float | None = None,
    n_grid: int = 5_000
) -> dict:
    """
    Relative belief ratio and evidence for/against a \\lambda_0 
    for λ — fixed-background model.

    Strength of evidence  Pl(t) = { λ : RB(λ | t) < RB(λ_0 | t) }
                                
    Parameters
    ----------
    t              : int           observed count
    alpha_lam      : float         Gamma prior shape for λ
    scale_lam      : float         Gamma prior scale for λ
    b              : float         known background rate
    n_sample       : float         exposure
    lambda_min     : float         grid lower bound  (default 0)
    lambda_max     : float         grid upper bound  (auto if None)
    n_grid         : int           number of grid points (default 5 000)
    lambda_null    : float         lambda value for H_0

    Returns
    -------
    dict  
    """
    
    if lambda_max is None:
        lambda_max = _auto_lambda_max(alpha_lam, scale_lam, t, n_sample)

    lambda_grid = np.linspace(lambda_min, lambda_max, n_grid)
    cutoff = rb_ratio_fixed_b(
    [lambda_null],t,
    alpha_lam, scale_lam,
    b, n_sample)[0][0]
    print(cutoff)
    rb, log_m_t = rb_ratio_fixed_b(
        lambda_grid, t, alpha_lam, scale_lam, b, n_sample
    )
    log_integrated_lik = np.array(
        [_log_lik(t, lam, b, n_sample)
         for lam in lambda_grid]
    )
    log_post   = _posterior_log_probs_on_grid(lambda_grid, log_integrated_lik,
                                               alpha_lam, scale_lam)
    post_probs = np.exp(log_post)

    strength = None
    e_string = "Neither In Favor or Against"
    eif_pl_lower = None
    eif_pl_upper = None
    if float(cutoff) == 1.0:
        return {
        "evidence":        e_string,
        "eif_interval":    (eif_pl_lower, eif_pl_upper),
        "strength": strength,
        }

    # plausible region
    eif_plausible_mask = rb >= cutoff
    if np.any(eif_plausible_mask):                          # ← fixed mask
        eif_pl_lower = lambda_grid[np.argmax(eif_plausible_mask)]
        eif_pl_upper = lambda_grid[len(eif_plausible_mask) - 1
                                - np.argmax(eif_plausible_mask[::-1])]
    else:
        eif_pl_lower = eif_pl_upper = float("nan")
    
    strength = 1-float(post_probs[eif_plausible_mask].sum())
    e_string = "Against. Small value of strength indicates strong evidence against."
    if cutoff > 1:    
        e_string = "In Favor. Large value of strength indicates strong evidence in favor."
    return {
        "rb_ratio": cutoff,
        "evidence": e_string,
        "strength": strength,
    }

# ── Case 2: Variable (unknown) background ────────────────────────────────────

def rb_ratio_variable_b(
    lambda_grid, t: int,
    alpha_lam: float, scale_lam: float,
    alpha_b: float, scale_b: float,
    n_sample: float,
) -> tuple[np.ndarray, float]:
    """
    Relative belief ratio RB(λ | t) on a grid — variable-background model.

    Model
    -----
    T | λ, b  ~  Poisson( n_sample · (λ + b) )
    λ         ~  Gamma(α_λ, scale_λ)
    b         ~  Gamma(α_b, scale_b)

    RB is obtained by marginalising over b:
        log RB(λ | t) = log m(t | λ) − log m(t)

      log m(t | λ) = _log_lik_vb(t, λ, α_b, scale_b, n_sample)
      log m(t)     = _log_prior_pred_vb(t, α_λ, scale_λ, α_b, scale_b, n)

    Parameters
    ----------
    lambda_grid : array-like  grid of λ values (≥ 0)
    t           : int         observed count
    alpha_lam   : float       Gamma prior shape for λ
    scale_lam   : float       Gamma prior scale for λ
    alpha_b     : float       Gamma prior shape for b
    scale_b     : float       Gamma prior scale for b
    n_sample    : float       exposure / sample size

    Returns
    -------
    rb      : np.ndarray  RB(λ | t) at each grid point
    log_m_t : float       log m(t)
    """
    lambda_grid = np.asarray(lambda_grid, dtype=float)
    log_m_t = _log_prior_pred_vb(t, alpha_lam, scale_lam,
                                   alpha_b, scale_b, n_sample)
    log_rb = np.array(
        [_log_lik_vb(t, lam, alpha_b, scale_b, n_sample) - log_m_t
         for lam in lambda_grid]
    )
    return np.exp(log_rb), float(log_m_t)


def rb_plausible_interval_variable_b(
    t: int,
    alpha_lam: float, scale_lam: float,
    alpha_b: float, scale_b: float,
    n_sample: float,
    *,
    gamma_credible: float | None = None,
    lambda_min: float = 0.0,
    lambda_max: float | None = None,
    n_grid: int = 5_000,
    strength_in_favor_cutoff: float | None = None
) -> dict:
    """
    Relative belief plausible interval for λ — variable-background model.

    Plausible region  Pl(t) = { λ : RB(λ | t) > 1 }
                             = { λ : m(t | λ)  > m(t) }

    m(t | λ) = ∫ f(t | λ, b) π(b) db  is the b-marginalised likelihood.

    Parameters
    ----------
    t              : int           observed count
    alpha_lam      : float         Gamma prior shape for λ
    scale_lam      : float         Gamma prior scale for λ
    alpha_b        : float         Gamma prior shape for b
    scale_b        : float         Gamma prior scale for b
    n_sample       : float         exposure
    gamma_credible : float | None  optional γ-credible RB region
    lambda_min     : float         grid lower bound  (default 0)
    lambda_max     : float         grid upper bound  (auto if None)
    n_grid         : int           number of grid points (default 5 000)

    Returns
    -------
    dict  (same keys as rb_plausible_interval_fixed_b)
    """
    if lambda_max is None:
        lambda_max = _auto_lambda_max(alpha_lam, scale_lam, t, n_sample)

    lambda_grid = np.linspace(lambda_min, lambda_max, n_grid)
    rb, log_m_t = rb_ratio_variable_b(
        lambda_grid, t, alpha_lam, scale_lam, alpha_b, scale_b, n_sample
    )

    # plausible region
    plausible_mask = rb > 1.0
    if np.any(plausible_mask):
        pl_lower = lambda_grid[np.argmax(plausible_mask)]
        pl_upper = lambda_grid[len(plausible_mask) - 1
                                - np.argmax(plausible_mask[::-1])]
    else:
        pl_lower = pl_upper = float("nan")

    # RB estimate
    rb_estimate = float(lambda_grid[np.argmax(rb)])

    # strength
    log_integrated_lik = np.array(
        [_log_lik_vb(t, lam, alpha_b, scale_b, n_sample)
         for lam in lambda_grid]
    )
    log_post   = _posterior_log_probs_on_grid(lambda_grid, log_integrated_lik,
                                               alpha_lam, scale_lam)
    post_probs = np.exp(log_post)
    strength   = float(post_probs[plausible_mask].sum())

    # optional γ-credible RB region
    credible_region = None
    if gamma_credible is not None:
        if not 0 < gamma_credible < 1:
            raise ValueError("gamma_credible must be in (0, 1).")
        credible_region = _rb_credible_region(
            lambda_grid, rb, post_probs, gamma_credible
        )
    
    # optional evidence in favor RB region
    strength_in_favor = None
    eif_pl_lower = None
    eif_pl_upper = None
    if strength_in_favor_cutoff is not None:
        # plausible region
        if strength_in_favor_cutoff <= 1:
            raise ValueError("strength_in_favor_cutoff must be > 1 for evidence in favor.")
        eif_plausible_mask = rb >= strength_in_favor_cutoff
        if np.any(eif_plausible_mask):                          # ← fixed mask
            eif_pl_lower = lambda_grid[np.argmax(eif_plausible_mask)]
            eif_pl_upper = lambda_grid[len(eif_plausible_mask) - 1
                                    - np.argmax(eif_plausible_mask[::-1])]
        else:
            eif_pl_lower = eif_pl_upper = float("nan")
        strength_in_favor = 1-float(post_probs[eif_plausible_mask].sum())
    return {
        "interval":        (float(pl_lower), float(pl_upper)),
        "rb_estimate":     rb_estimate,
        "strength":        strength,
        "rb_ratio":        rb,
        "lambda_grid":     lambda_grid,
        "log_m_t":         log_m_t,
        "credible_region": credible_region,
        "eif_interval":    (eif_pl_lower, eif_pl_upper),
        "strength_in_favor": strength_in_favor,
    }

def strength_at_a_point_variable_b(
    t: int,
    alpha_lam: float, scale_lam: float,
    alpha_b: float, scale_b: float,
    n_sample: float,
    lambda_null: float | None = None,
    *,
    lambda_min: float = 0.0,
    lambda_max: float | None = None,
    n_grid: int = 5_000
) -> dict:
    """
    Relative belief ratio and evidence for/against a \\lambda_0 
    for λ — variable-background model.

    Strength of evidence  Pl(t) = { λ : RB(λ | t) < RB(λ_0 | t) }


    m(t | λ) = ∫ f(t | λ, b) π(b) db  is the b-marginalised likelihood.

    Parameters
    ----------
    t              : int           observed count
    alpha_lam      : float         Gamma prior shape for λ
    scale_lam      : float         Gamma prior scale for λ
    alpha_b        : float         Gamma prior shape for b
    scale_b        : float         Gamma prior scale for b
    n_sample       : float         exposure
    lambda_min     : float         grid lower bound  (default 0)
    lambda_max     : float         grid upper bound  (auto if None)
    n_grid         : int           number of grid points (default 5 000)
    lambda_null    : float         lambda value for H_0

    Returns
    -------
    dict  
    """
    
    if lambda_max is None:
        lambda_max = _auto_lambda_max(alpha_lam, scale_lam, t, n_sample)

    lambda_grid = np.linspace(lambda_min, lambda_max, n_grid)
    cutoff = rb_ratio_variable_b(
    [lambda_null],t,
    alpha_lam, scale_lam,
    alpha_b, scale_b,
    n_sample)[0][0]
    print(cutoff)
    rb, log_m_t = rb_ratio_variable_b(
        lambda_grid, t, alpha_lam, scale_lam, alpha_b, scale_b, n_sample
    )
    log_integrated_lik = np.array(
        [_log_lik_vb(t, lam, alpha_b, scale_b, n_sample)
         for lam in lambda_grid]
    )
    log_post   = _posterior_log_probs_on_grid(lambda_grid, log_integrated_lik,
                                               alpha_lam, scale_lam)
    post_probs = np.exp(log_post)

    strength = None
    e_string = "Neither In Favor or Against"
    eif_pl_lower = None
    eif_pl_upper = None
    if float(cutoff) == 1.0:
        return {
        "evidence":        e_string,
        "eif_interval":    (eif_pl_lower, eif_pl_upper),
        "strength": strength,
        }

    # plausible region
    eif_plausible_mask = rb >= cutoff
    if np.any(eif_plausible_mask):                          # ← fixed mask
        eif_pl_lower = lambda_grid[np.argmax(eif_plausible_mask)]
        eif_pl_upper = lambda_grid[len(eif_plausible_mask) - 1
                                - np.argmax(eif_plausible_mask[::-1])]
    else:
        eif_pl_lower = eif_pl_upper = float("nan")
    
    strength = 1-float(post_probs[eif_plausible_mask].sum())
    e_string = "Against. Small value of strength indicates strong evidence against."
    if cutoff > 1:    
        e_string = "In Favor. Large value of strength indicates strong evidence in favor."
    return {
        "rb_ratio": cutoff,
        "evidence": e_string,
        "strength": strength,
    }
# Prior Elicitation

def elicit_exp_rate(x_lower, x_upper, target_prob, which="left"):
    """
    Find the rate β of Exp(β) such that P(x_lower < X < x_upper) = target_prob.

    P(β) = e^(−x_lower·β) − e^(−x_upper·β) is unimodal in β with maximum
    p_max at β* = log(x_upper/x_lower) / (x_upper − x_lower).
    For target_prob < p_max, two solutions exist:
      - "left"  (β < β*): lighter concentration, heavier tail — default
      - "right" (β > β*): higher concentration near 0

    Note: when x_lower ≈ 0, the right root is degenerate (β → ∞) and "left"
    is the only meaningful choice.

    Parameters
    ----------
    x_lower     : float ≥ 0 — lower bound of the credible interval
    x_upper     : float > x_lower — upper bound
    target_prob : float in (0, 1) — desired probability content
    which       : {"left", "right"} — which root to return (default "left")

    Returns
    -------
    float : rate β
    """
    if x_lower < 0 or x_upper <= x_lower:
        raise ValueError(f"Need 0 ≤ x_lower < x_upper, got ({x_lower}, {x_upper}).")
    if not 0 < target_prob < 1:
        raise ValueError(f"target_prob must be in (0, 1), got {target_prob}.")

    # ── Degenerate case: x_lower = 0 → single root ───────────────────────
    if x_lower == 0:
        return -math.log(1.0 - target_prob) / x_upper

    def prob_content(beta):
        return math.exp(-x_lower * beta) - math.exp(-x_upper * beta)

    beta_star = math.log(x_upper / x_lower) / (x_upper - x_lower)
    p_max     = prob_content(beta_star)

    if target_prob >= p_max - 1e-12:
        if abs(target_prob - p_max) < 1e-10:
            return beta_star
        raise ValueError(
            f"target_prob={target_prob:.6f} is infeasible; "
            f"maximum achievable is p_max={p_max:.6f} at β*={beta_star:.6f}."
        )

    def f(beta):
        return prob_content(beta) - target_prob

    # ── Dynamic upper bound: double from β* until P drops below target ───
    beta_upper = 2.0 * beta_star
    for _ in range(200):                        # hard cap — avoids infinite loop
        if prob_content(beta_upper) <= target_prob:
            break
        beta_upper *= 2.0

    roots = {}
    try:
        roots["left"]  = brentq(f, 1e-14, beta_star - 1e-12, xtol=1e-14)
    except ValueError:
        pass
    try:
        roots["right"] = brentq(f, beta_star + 1e-12, beta_upper, xtol=1e-14)
    except ValueError:
        pass

    if not roots:
        return beta_star

    if which in roots:
        return roots[which]

    available = next(iter(roots))
    warnings.warn(
        f"Root '{which}' not found; returning '{available}' root. "
        f"When x_lower ≈ 0 the right root is very large and numerically "
        f"indistinct — use which='left' for this scenario."
    )
    return roots[available]

def elicit_gamma_prior(mode_target, x_lower, x_upper,
                       target_prob=0.99, verbose=False):
    """
    Find Gamma(α, rate) parameters such that mode = mode_target and
    P(x_lower < X < x_upper) = target_prob.

    Uses brentq on P(α) = target_prob directly (more robust than minimising
    the squared residual, which fails when P plateaus numerically at 1.0).

    Parameters
    ----------
    mode_target : float > 0 — desired mode of the Gamma prior
    x_lower     : float ≥ 0 — lower bound of the credible interval
    x_upper     : float > x_lower — upper bound
    target_prob : float in (0, 1) — desired probability content (default 0.99)
    verbose     : bool — print solved (α, scale, rate) if True (default False)

    Returns
    -------
    (alpha, beta) : tuple[float, float]
        Shape α and rate (= 1/scale) of the Gamma prior.

    Raises
    ------
    ValueError if inputs are invalid or no solution exists in the search range.
    """
    if mode_target <= 0:
        raise ValueError(f"mode_target must be > 0, got {mode_target}.")
    if x_lower < 0 or x_upper <= x_lower:
        raise ValueError(f"Need 0 ≤ x_lower < x_upper, got ({x_lower}, {x_upper}).")
    if not 0 < target_prob < 1:
        raise ValueError(f"target_prob must be in (0, 1), got {target_prob}.")

    def prob_content(alpha):
        scale = mode_target / (alpha - 1)
        return (gamma.cdf(x_upper, a=alpha, scale=scale)
              - gamma.cdf(x_lower, a=alpha, scale=scale))

    # ── Adaptive upper bound via normal approximation (×20 safety) ────────
    z = norm.ppf(target_prob)
    spread = max(x_upper - mode_target, x_upper * 0.05)   # avoid /0
    alpha_upper = max(200.0, (1 + (z * mode_target / spread) ** 2) * 20)

    # Verify feasibility (P must cross target_prob within search range)
    p_lo = prob_content(1.01)
    p_hi = prob_content(alpha_upper)
    if p_lo >= target_prob:
        raise ValueError(
            f"target_prob={target_prob:.4f} is already exceeded at α=1.01 "
            f"(P={p_lo:.4f}). Lower target_prob or widen the interval."
        )
    if p_hi < target_prob:
        raise ValueError(
            f"target_prob={target_prob:.4f} is not reachable up to α={alpha_upper:.0f} "
            f"(max P={p_hi:.6f}). Check that mode_target is inside [x_lower, x_upper]."
        )

    alpha_sol = brentq(
        lambda a: prob_content(a) - target_prob,
        1.01, alpha_upper,
        xtol=1e-12,
    )
    scale_sol = mode_target / (alpha_sol - 1)

    if verbose:
        print(f"Gamma prior: α={alpha_sol:.4f}, scale={scale_sol:.4f}, "
              f"rate={1/scale_sol:.4f}, mode={mode_target:.4f}")

    return alpha_sol, 1/scale_sol
# b_mode = 8.0
# b_lower = b_mode-.2*b_mode
# b_upper = b_mode+.2*b_mode
# target_prob = 0.99
# a,b=elicit_gamma_prior(mode_target=b_mode, x_lower=b_lower, x_upper=b_upper, target_prob=target_prob)
# print(a,b)
# import numpy as np
# import scipy.stats as stats
# import matplotlib.pyplot as plt

# # Define x-axis range
# x = np.linspace(0, 15, 100)

# # Compute the PDF (shape=5, scale=3)
# y = stats.gamma.pdf(x, a=a, scale=1/b)

# plt.plot(x, y)
# plt.title("Gamma Distribution PDF")
# plt.xlabel("x")
# plt.ylabel("Probability Density")
# plt.show()


def _log_lik(t, lambda_val, b, n_sample):
    """Log-likelihood of observing t given lambda, b, and n_sample."""
    mu = n_sample * (lambda_val + b)
    if mu < 0:
        return -np.inf
    return poisson(mu=mu).logpmf(t)

def _log_prior_pred(t, alpha, scale, b, n_sample):
    """
    Exact log marginal probability m(t) using the convolution of 
    a Negative Binomial and a Poisson distribution.
    """
    # Z ~ NB(alpha, 1/(1 + n_sample * scale))
    p = 1.0 / (1.0 + n_sample * scale)
    k_vals = np.arange(0, t + 1)
    
    # log PMFs for Z and Y where X = Z + Y
    log_z = nbinom.logpmf(k_vals, alpha, p)
    log_y = poisson.logpmf(t - k_vals, mu=n_sample * b)
    
    # logsumexp computes the log of the sum of the probabilities exactly
    return logsumexp(log_z + log_y)

def _log_lik_vb(t, lambda_val, alpha_b, scale_b, n_sample):
    """Exact log m(t | λ_0) using Poisson ⊛ Negative Binomial convolution."""
    if lambda_val < 0:          # ← add this guard
        return -np.inf
    p_b = 1.0 / (1.0 + n_sample * scale_b)
    k_vals = np.arange(0, t + 1)
    
    log_z_lam = poisson.logpmf(k_vals, mu=n_sample * lambda_val)
    log_z_b   = nbinom.logpmf(t - k_vals, alpha_b, p_b)
    
    return logsumexp(log_z_lam + log_z_b)

def _log_prior_pred_vb(t, alpha_lam, scale_lam, alpha_b, scale_b, n_sample):
    """Exact full log m(t) using NB ⊛ NB convolution."""
    p_lam = 1.0 / (1.0 + n_sample * scale_lam)
    p_b   = 1.0 / (1.0 + n_sample * scale_b)
    k_vals = np.arange(0, t + 1)
    
    log_z_lam = nbinom.logpmf(k_vals, alpha_lam, p_lam)
    log_z_b   = nbinom.logpmf(t - k_vals, alpha_b, p_b)
    
    return logsumexp(log_z_lam + log_z_b)


    # Fixed-background case
    result = rb_plausible_interval_fixed_b(
        t=12, alpha=3.0, scale=2, b=2.0, n_sample=1.0,
          # also get a 95% credible RB region
    )
    print(result["interval"])        # plausible interval (RB > 1)
    print(result["rb_estimate"])     # MLE / argmax RB
    print(result["strength"])        # posterior prob. of plausible region
    # print(result["credible_region"]) # 95% γ-credible interval

    # Variable-background case
    result_vb = rb_plausible_interval_variable_b(
        t=12, alpha_lam=3.0, scale_lam=2.0, alpha_b=1.0, scale_b=2.0,
        n_sample=1.0,
    )
    print(result_vb["interval"])        # plausible interval (RB > 1)
    print(result_vb["rb_estimate"])     # MLE / argmax RB
    print(result_vb["strength"])        # posterior prob. of plausible region
    # print(result["credible_region"]) # 95% γ-credible interval

### test

def _log_cdf_pred(t_obs, alpha, scale, b, n_sample):
    """
    Exact log CDF log(P(T <= t_obs)) using logsumexp.
    T = Z + Y, so P(T <= t) = \\sum P(Z = k) * P(Y <= t - k)
    """
    p = 1.0 / (1.0 + n_sample * scale)
    mu_b = n_sample * b
    
    k_vals = np.arange(0, t_obs + 1)
    
    # log P(Z = k)
    log_z = nbinom.logpmf(k_vals, alpha, p)
    # log P(Y <= t_obs - k)
    log_cdf_y = poisson.logcdf(t_obs - k_vals, mu=mu_b)
    
    # log(\sum \exp(log_z + log_cdf_y))
    return logsumexp(log_z + log_cdf_y)

def bisect_log_quantile(target_log_p, alpha, scale, b, n_sample, max_t=1_000_000):
    """
    Find the exact quantile (smallest t where log_cdf(t) >= target_log_p) using binary search.
    """
    low, high = 0, max_t
    
    while low < high:
        mid = (low + high) // 2
        log_cdf_mid = _log_cdf_pred(mid, alpha, scale, b, n_sample)
        
        if log_cdf_mid < target_log_p:
            low = mid + 1
        else:
            high = mid
            
    return low

def check_prior_data_conflict_nuisance_exact(t_obs, alpha, scale, b, n_sample):
    """Prior Predictive Check using exact Log-Space Bisection."""
    
    # 1. Exact log p-value: log(P(T <= t_obs))
    log_pvalue = _log_cdf_pred(t_obs, alpha, scale, b, n_sample)
    pvalue = np.exp(log_pvalue)
    
    # 2. Exact quantiles via binary search
    log_q_lower_target = np.log(0.025)
    log_q_upper_target = np.log(0.975)
    
    q_lower = bisect_log_quantile(log_q_lower_target, alpha, scale, b, n_sample)
    q_upper = bisect_log_quantile(log_q_upper_target, alpha, scale, b, n_sample)
    
    in_central = bool(q_lower <= t_obs <= q_upper)
    
    return pvalue, in_central, q_lower, q_upper

def _log_cdf_pred_vb(t_obs, alpha_lam, scale_lam, alpha_b, scale_b, n_sample):
    """
    Exact log CDF log(P(T <= t_obs)) using NB ⊛ NB convolution.
    T = Z_lam + Z_b, so P(T <= t) = \\sum_{k=0}^t P(Z_lam = k) * P(Z_b <= t - k)
    """
    p_lam = 1.0 / (1.0 + n_sample * scale_lam)
    p_b   = 1.0 / (1.0 + n_sample * scale_b)
    
    k_vals = np.arange(0, t_obs + 1)
    
    # log P(Z_lam = k)
    log_z_lam = nbinom.logpmf(k_vals, alpha_lam, p_lam)
    
    # log P(Z_b <= t_obs - k)
    # nbinom.logcdf handles the right-side CDF sum perfectly in log-space
    log_cdf_z_b = nbinom.logcdf(t_obs - k_vals, alpha_b, p_b)
    
    # log(\sum \exp(log_z_lam + log_cdf_z_b))
    return logsumexp(log_z_lam + log_cdf_z_b)

def bisect_log_quantile_vb(target_log_p, alpha_lam, scale_lam, alpha_b, scale_b, n_sample, max_t=1_000_000):
    """
    Find the exact quantile (smallest t where log_cdf(t) >= target_log_p) using binary search.
    """
    low, high = 0, max_t
    
    while low < high:
        mid = (low + high) // 2
        log_cdf_mid = _log_cdf_pred_vb(mid, alpha_lam, scale_lam, alpha_b, scale_b, n_sample)
        
        if log_cdf_mid < target_log_p:
            low = mid + 1
        else:
            high = mid
            
    return low

def check_prior_data_conflict_nuisance_vb_exact(t_obs, alpha_lam, scale_lam, alpha_b, scale_b, n_sample):
    """Prior Predictive Check using exact Log-Space Bisection (NB ⊛ NB)."""
    
    # 1. Exact log p-value: log(P(T <= t_obs))
    log_pvalue = _log_cdf_pred_vb(t_obs, alpha_lam, scale_lam, alpha_b, scale_b, n_sample)
    pvalue = np.exp(log_pvalue)
    
    # 2. Exact quantiles via binary search
    log_q_lower_target = np.log(0.025)
    log_q_upper_target = np.log(0.975)
    
    q_lower = bisect_log_quantile_vb(log_q_lower_target, alpha_lam, scale_lam, alpha_b, scale_b, n_sample)
    q_upper = bisect_log_quantile_vb(log_q_upper_target, alpha_lam, scale_lam, alpha_b, scale_b, n_sample)
    
    in_central = bool(q_lower <= t_obs <= q_upper)
    
    return float(pvalue), in_central, float(q_lower), float(q_upper)

# Helper Functions for Sim
def rb_plausible_interval_fixed_b_fast_accurate(
    t: int,
    alpha: float, scale: float,
    b: float, n_sample: float,
    *,
    lambda_min: float = 0.0,
    lambda_max: float | None = None,
    n_grid: int = 50_000,
    n_grid_coarse: int = 500,       # new: coarse grid for strength
    refine_width: float = 0.05,     # new: fraction of grid range to refine around boundaries
    rb_cutoff: float = 1.0,
) -> dict:
    if lambda_max is None:
        lambda_max = _auto_lambda_max(alpha, scale, t, n_sample)

    # ── Phase 1: COARSE grid — find interval endpoints ──────────────────────
    grid_coarse = np.linspace(lambda_min, lambda_max, n_grid_coarse)
    rb_coarse, _ = rb_ratio_fixed_b(grid_coarse, t, alpha, scale, b, n_sample)

    plausible_mask_c = rb_coarse > rb_cutoff
    idx_c = np.where(plausible_mask_c)[0]

    if idx_c.size:
        # Bracket the true boundaries: one step outside on each side
        lo_idx = max(idx_c[0] - 1, 0)
        hi_idx = min(idx_c[-1] + 1, n_grid_coarse - 1)
        coarse_step = (lambda_max - lambda_min) / (n_grid_coarse - 1)
        refine_half = max(refine_width * (lambda_max - lambda_min), coarse_step * 2)

        lo_bracket = (
            max(lambda_min, grid_coarse[lo_idx] - refine_half),
            min(lambda_max, grid_coarse[lo_idx] + refine_half),
        )
        hi_bracket = (
            max(lambda_min, grid_coarse[hi_idx] - refine_half),
            min(lambda_max, grid_coarse[hi_idx] + refine_half),
        )

        # ── Phase 2: FINE grid — refine each boundary independently ─────────
        n_refine = n_grid // 10          # e.g. 5 000 pts per boundary
        lo_fine  = np.linspace(*lo_bracket, n_refine)
        hi_fine  = np.linspace(*hi_bracket, n_refine)

        rb_lo, _ = rb_ratio_fixed_b(lo_fine, t, alpha, scale, b, n_sample)
        rb_hi, _ = rb_ratio_fixed_b(hi_fine, t, alpha, scale, b, n_sample)

        mask_lo = rb_lo > rb_cutoff
        mask_hi = rb_hi > rb_cutoff

        idx_lo = np.where(mask_lo)[0]
        idx_hi = np.where(mask_hi)[0]

        pl_lower = float(lo_fine[idx_lo[0]])  if idx_lo.size else float("nan")
        pl_upper = float(hi_fine[idx_hi[-1]]) if idx_hi.size else float("nan")

    else:
        pl_lower = pl_upper = float("nan")

    return {
        "interval": (pl_lower, pl_upper),
    }


def rb_plausible_interval_fixed_b_fast_accurate2(
    t,
    alpha,
    scale,
    b,
    n_sample,
    *,
    lambda_min=0.0,
    lambda_max=None,
    rb_cutoff=1.0,
    xtol=1e-10,
):
    """
    Find the RB plausible interval

        {lambda >= 0 : RB(lambda | t) > rb_cutoff}

    using root finding instead of a dense grid.

    Assumes rb_ratio_fixed_b(lambda, ...) returns
    (rb_values, ...), as in the existing code.
    """

    if lambda_max is None:
        lambda_max = _auto_lambda_max(
            alpha,
            scale,
            t,
            n_sample
        )

    # ------------------------------------------------------------
    # Function whose zeros are the RB boundaries
    # ------------------------------------------------------------

    def f(lam):
        rb, _ = rb_ratio_fixed_b(
            np.array([lam]),
            t,
            alpha,
            scale,
            b,
            n_sample,
        )

        return float(rb[0] - rb_cutoff)

    # ------------------------------------------------------------
    # RB has same ordering as likelihood.
    #
    # Poisson MLE:
    #
    # lambda_hat = max(0, t/n - b)
    # ------------------------------------------------------------

    lambda_hat = max(
        lambda_min,
        t / n_sample - b,
    )

    lambda_hat = min(
        lambda_hat,
        lambda_max,
    )

    f_hat = f(lambda_hat)

    # If even maximum RB <= cutoff, plausible set is empty
    if f_hat <= 0:
        return {
            "interval": (
                float("nan"),
                float("nan")
            )
        }

    # ------------------------------------------------------------
    # LEFT boundary
    # ------------------------------------------------------------

    f_left = f(lambda_min)

    if f_left > 0:
        # Plausible set reaches physical boundary lambda=0
        lower = lambda_min

    else:
        lower = brentq(
            f,
            lambda_min,
            lambda_hat,
            xtol=xtol,
        )

    # ------------------------------------------------------------
    # RIGHT boundary
    # ------------------------------------------------------------

    f_right = f(lambda_max)

    # Normally RB eventually drops below 1.
    # But auto_lambda_max might occasionally be too small.
    if f_right > 0:

        right = lambda_max

        # Dynamically expand until RB < cutoff
        for _ in range(50):

            right = max(
                2.0 * right,
                right + 1.0,
            )

            f_right = f(right)

            if f_right <= 0:
                break

        else:
            raise RuntimeError(
                f"Could not bracket RB upper boundary: "
                f"t={t}, n={n_sample}, b={b}"
            )

        lambda_max = right

    upper = brentq(
        f,
        lambda_hat,
        lambda_max,
        xtol=xtol,
    )

    return {
        "interval": (
            float(lower),
            float(upper)
        )
    }

def rb_plausible_interval_variable_b_fast_accurate(
    t: int,
    alpha_lam: float, scale_lam: float,
    alpha_b: float, scale_b: float,
    n_sample: float,
    *,
    lambda_min: float = 0.0,
    lambda_max: float | None = None,
    n_grid: int = 5_000,
    n_grid_coarse: int = 300,
    refine_width: float = 0.05,
) -> dict:
    if lambda_max is None:
        lambda_max = _auto_lambda_max(alpha_lam, scale_lam, t, n_sample)

    # ── Phase 1: COARSE grid — find boundary brackets ───────────────────────
    grid_coarse = np.linspace(lambda_min, lambda_max, n_grid_coarse)
    rb_coarse, _ = rb_ratio_variable_b(
        grid_coarse, t, alpha_lam, scale_lam, alpha_b, scale_b, n_sample
    )

    plausible_mask_c = rb_coarse > 1.0
    idx_c = np.where(plausible_mask_c)[0]

    if idx_c.size:
        coarse_step  = (lambda_max - lambda_min) / (n_grid_coarse - 1)
        refine_half  = max(refine_width * (lambda_max - lambda_min), coarse_step * 2)

        lo_idx = max(idx_c[0]  - 1, 0)
        hi_idx = min(idx_c[-1] + 1, n_grid_coarse - 1)

        lo_bracket = (
            max(lambda_min, grid_coarse[lo_idx] - refine_half),
            min(lambda_max, grid_coarse[lo_idx] + refine_half),
        )
        hi_bracket = (
            max(lambda_min, grid_coarse[hi_idx] - refine_half),
            min(lambda_max, grid_coarse[hi_idx] + refine_half),
        )

        # ── Phase 2: FINE grid — refine each boundary ───────────────────────
        n_refine = max(n_grid // 10, 200)
        lo_fine  = np.linspace(*lo_bracket, n_refine)
        hi_fine  = np.linspace(*hi_bracket, n_refine)

        rb_lo, _ = rb_ratio_variable_b(lo_fine, t, alpha_lam, scale_lam, alpha_b, scale_b, n_sample)
        rb_hi, _ = rb_ratio_variable_b(hi_fine, t, alpha_lam, scale_lam, alpha_b, scale_b, n_sample)

        idx_lo = np.where(rb_lo > 1.0)[0]
        idx_hi = np.where(rb_hi > 1.0)[0]

        pl_lower = float(lo_fine[idx_lo[0]])  if idx_lo.size else float("nan")
        pl_upper = float(hi_fine[idx_hi[-1]]) if idx_hi.size else float("nan")

    else:
        pl_lower = pl_upper = float("nan")

    return {
        "interval": (pl_lower, pl_upper),
    }

def find_rscript() -> str:
    """
    Find Rscript.exe on Windows by checking:
      1. System PATH  (works if R was added to PATH during install)
      2. Windows Registry  HKLM / HKCU  R-core keys
      3. Common default install locations as a last resort
    """
    import shutil

    # ── 1. Try PATH first ──────────────────────────────────────────────────────
    on_path = shutil.which("Rscript")
    if on_path:
        return on_path

    # ── 2. Check Windows Registry for R install location ──────────────────────
    reg_keys = [
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\R-core\R"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\R-core\R"),
        (winreg.HKEY_CURRENT_USER,  r"SOFTWARE\R-core\R"),
    ]
    for hive, key_path in reg_keys:
        try:
            with winreg.OpenKey(hive, key_path) as key:
                install_path, _ = winreg.QueryValueEx(key, "InstallPath")
                rscript = os.path.join(install_path, "bin", "Rscript.exe")
                if os.path.isfile(rscript):
                    return rscript
        except (FileNotFoundError, OSError):
            continue

    # ── 3. Fallback: scan C:\Program Files\R\ for any installed version ────────
    base_dirs = [
        r"C:\Program Files\R",
        r"C:\Program Files (x86)\R",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\R"),
    ]
    candidates = []
    for base in base_dirs:
        if os.path.isdir(base):
            for version_dir in os.listdir(base):
                rscript = os.path.join(base, version_dir, "bin", "Rscript.exe")
                if os.path.isfile(rscript):
                    candidates.append(rscript)
    if candidates:
        # Pick the latest version (lexicographic sort is fine for R-4.x.y names)
        return sorted(candidates)[-1]

    raise FileNotFoundError(
        "Rscript.exe not found. Make sure R is installed, or add "
        r"'C:\Program Files\R\R-x.y.z\bin' to your system PATH."
    )
if __name__ == "__main__":

    print(rb_plausible_interval_fixed_b_fast_accurate2(1,1,1,1,1))
