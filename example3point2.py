"""
Exact prior-predictive coverage for FC confidence intervals.

Strategy
--------
1. Compute t_max covering 1 - 1e-4 of the Gamma-Poisson prior predictive.
2. Build FCCI lookup table once for [0, t_max].
3. For each t, use the Gamma CDF to get exact coverage under the prior.
4. Weight by prior-predictive P(t) and sum → exact marginal coverage.
"""
from tqdm import tqdm
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson, gamma as gamma_dist
from utils import elicit_exp_rate
from pathlib import Path
import shutil

# Everything (FC interval CSVs, R input, results, LaTeX tables) lives here
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR    = SCRIPT_DIR / "output" / "example3.2"
FC_DIR     = OUT_DIR / "fc_intervals"     # new FC tables are stored here
TEX_DIR    = OUT_DIR / "tables"
EXACT_DIR  = OUT_DIR / "exact"

# ════════════════════════════════════════════════════════════════════════════
# 1. Prior-predictive PMF  P(t | alpha, scale, b, n)
# ════════════════════════════════════════════════════════════════════════════
def prior_predictive_pmf(
    t_max: int,
    alpha: float,
    scale: float,
    b: float,
    n: float,
) -> np.ndarray:
    p_nb     = 1.0 / (1.0 + n * scale)

    if b <= 0:
        t_vals   = np.arange(0, t_max + 1)
        pmf      = nbinom.pmf(t_vals, alpha, p_nb)
    else:
        k_bkg_max = int(poisson.ppf(0.99999, n * b)) + 1
        # Signal PMF needs to cover 0..t_max+k_bkg_max for valid convolution
        t_sig  = np.arange(0, t_max + k_bkg_max + 1)
        p_sig  = nbinom.pmf(t_sig, alpha, p_nb)
        k_bkg  = np.arange(0, k_bkg_max + 1)
        p_bkg  = poisson.pmf(k_bkg, n * b)
        conv   = np.convolve(p_sig, p_bkg)       # length: t_max + 2*k_bkg_max + 2
        pmf    = conv[:t_max + 1]

    pmf = np.maximum(pmf, 0.0)
    pmf /= pmf.sum()
    return pmf
# ════════════════════════════════════════════════════════════════════════════
# 2. Find t_max that covers (1 - tail_prob) of the prior predictive
# ════════════════════════════════════════════════════════════════════════════
def find_t_max(
    alpha: float,
    scale: float,
    b: float,
    n: float,
    tail_prob: float = 1e-4,
    search_max: int = 10_000,
) -> int:
    """
    Binary-search for the smallest t_max such that
    P(T <= t_max) >= 1 - tail_prob.

    Uses a coarse NB upper bound on the full (signal+background) distribution.
    """
    mean_s = n * alpha * scale
    var_t  = mean_s + mean_s**2 / alpha + n * b       # NB var + Poisson var
    t_max  = int(np.ceil(mean_s + n * b + 10 * np.sqrt(var_t))) + 10

    while True:                                        # widen until the tail is covered
        p_nb = 1.0 / (1.0 + n * scale)
        t = np.arange(t_max + 1)
        sig = nbinom.pmf(t, alpha, p_nb)
        bkg = poisson.pmf(t, n * b)
        cdf = np.cumsum(np.convolve(sig, bkg)[: t_max + 1])   # NOT normalised
        if cdf[-1] >= 1.0 - tail_prob or t_max >= search_max:
            break
        t_max *= 2
    return int(min(np.searchsorted(cdf, 1.0 - tail_prob), t_max))


# ════════════════════════════════════════════════════════════════════════════
# 3. Exact coverage computation — vectorized over t and delta
# ════════════════════════════════════════════════════════════════════════════
def exact_coverage(
    alpha: float,
    scale: float,
    b: float,
    n: float,
    delta_arr: np.ndarray,       # shape (D,)
    fc_lows:  np.ndarray,        # shape (T,) in λ-units (already /n)
    fc_highs: np.ndarray,        # shape (T,)
    pmf: np.ndarray,             # shape (T,) prior-predictive P(t)
) -> pd.DataFrame:
    """
    Correct marginal coverage via posterior reweighting.

    For each t, the weight is the prior-predictive P(t).
    The inner integral uses the POSTERIOR p(λ|t), not the prior.

    Posterior: λ|t ~ Gamma(alpha + t_signal_part, scale / (1 + n*scale))
    
    With background b and exposure n, the total observed t ~ Poisson(n*(λ+b)).
    The signal count k ~ Poisson(n*λ) is unobserved, but the posterior of λ
    given total t integrates over k=0..t:

        p(λ|t) ∝ p(λ) * p(t|λ)
                = Gamma(α,s) * Σ_k Poisson(k|nλ)*Poisson(t-k|nb)  -- NO
    
    Actually p(t|λ) = Poisson(t | n*(λ+b)), so:

        p(λ|t) ∝ Gamma(α, s) * Poisson(t | n*(λ+b))
               ∝ λ^(α-1) exp(-λ/s) * exp(-n*(λ+b)) * (n*(λ+b))^t

    This is NOT a standard Gamma when b>0. It must be handled numerically.

    For b=0: posterior is Gamma(α + t, scale/(1 + n*scale)) — analytic.
    For b>0: decompose via the signal-background split (sum over k).
    """
    T = len(pmf)

    def posterior_coverage_interval(t_val: int, lo: float, hi: float) -> float:
        """
        P(lo ≤ λ ≤ hi | t) where λ|t has posterior:
            p(λ|t) ∝ λ^(α-1) e^{-λ/s} * e^{-n*(λ+b)} * (n*(λ+b))^t

        Use signal-count decomposition:
            P(t|λ) = Σ_{k=0}^{t} P(k|nλ) * P(t-k|nb)
            p(λ|t) = Σ_{k=0}^{t} w_k * Gamma(α+k, s/(1+ns))

        where  w_k ∝ P(t-k|nb) * NB(k|α, 1/(1+ns))  (mixture weights)
        """
        if t_val == 0 and b == 0:
            # posterior is Gamma(alpha, scale/(1+n*scale))
            s_post = scale / (1.0 + n * scale)
            return float(gamma_dist.cdf(hi, a=alpha, scale=s_post)
                         - gamma_dist.cdf(lo, a=alpha, scale=s_post))

        s_post = scale / (1.0 + n * scale)
        k_vals = np.arange(0, t_val + 1)

        # Mixture weights (unnormalised): P(t-k | nb) * NB(k | alpha, p_nb)
        p_nb = 1.0 / (1.0 + n * scale)
        log_w = (nbinom.logpmf(k_vals, alpha, p_nb)
                 + poisson.logpmf(t_val - k_vals, n * b))
        log_w -= log_w.max()          # numerical stability
        w = np.exp(log_w)
        w /= w.sum()

        # Each component is Gamma(alpha + k, s_post)
        # P(lo ≤ λ ≤ hi | component k)
        cdf_hi = gamma_dist.cdf(hi, a=alpha + k_vals, scale=s_post)
        cdf_lo = gamma_dist.cdf(lo, a=alpha + k_vals, scale=s_post)
        return float(w @ (cdf_hi - cdf_lo))

    def posterior_coverage_shifted(
        t_val: int, lo: float, hi: float, half_delta: float
    ) -> tuple[float, float]:
        """
        Returns:
            cov_lo_shift: P(L ≤ λ - h ≤ H | t) = P(L+h ≤ λ ≤ H+h | t)
            cov_hi_shift: P(L ≤ λ + h ≤ H | t) = P(L-h ≤ λ ≤ H-h | t)
        using the same Gamma mixture posterior.
        """
        s_post = scale / (1.0 + n * scale)
        k_vals = np.arange(0, t_val + 1)
        p_nb   = 1.0 / (1.0 + n * scale)
        log_w  = (nbinom.logpmf(k_vals, alpha, p_nb)
                  + poisson.logpmf(t_val - k_vals, n * b))
        log_w -= log_w.max()
        w = np.exp(log_w);  w /= w.sum()

        h = half_delta
        a_k = alpha + k_vals                             # shape (K,)

        # lo-shift: λ ∈ [lo+h, hi+h]
        clo = (gamma_dist.cdf(hi + h, a=a_k, scale=s_post)
               - gamma_dist.cdf(lo + h, a=a_k, scale=s_post))

        # hi-shift: λ ∈ [lo-h, hi-h]
        chi = (gamma_dist.cdf(hi - h, a=a_k, scale=s_post)
               - gamma_dist.cdf(lo - h, a=a_k, scale=s_post))

        # both: λ ∈ [lo+h, hi-h]  (only when hi-h > lo+h)
        cboth = np.maximum(
            gamma_dist.cdf(hi - h, a=a_k, scale=s_post)
            - gamma_dist.cdf(lo + h, a=a_k, scale=s_post), 0.0)

        return float(w @ clo), float(w @ chi), float(w @ cboth)

    # ── main loop over t ──────────────────────────────────────────────────────
    # Pre-compute true coverage for all t
    cov_true_arr = np.array([
        posterior_coverage_interval(t, fc_lows[t], fc_highs[t])
        if pmf[t] > 1e-14 else 0.0
        for t in range(T)
    ])
    cov_true = float(pmf @ cov_true_arr)

    rows = []
    for h in delta_arr / 2.0:
        cov_lo_arr     = np.zeros(T)
        cov_hi_arr     = np.zeros(T)
        cov_both_arr     = np.zeros(T)
        cov_either_arr = np.zeros(T)

        for t in range(T):
            if pmf[t] < 1e-14:
                continue
            cl, ch, cb = posterior_coverage_shifted(
                t, fc_lows[t], fc_highs[t], h
            )
            cov_lo_arr[t]     = cl
            cov_hi_arr[t]     = ch
            cov_both_arr[t]   = cb  
            cov_either_arr[t] = cl + ch - cb   # inclusion-exclusion

        rows.append({
            "delta":               2 * h,
            "coverage_true":       cov_true,
            "coverage_lo_shift":   float(pmf @ cov_lo_arr),
            "coverage_hi_shift":   float(pmf @ cov_hi_arr),
            "covers_both_shifts": float(pmf @ cov_both_arr),
            "covers_either_shift": float(pmf @ cov_either_arr),
        })

    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════════════
# 4. RB pathology — exact, over all meaningful t values
# ════════════════════════════════════════════════════════════════════════════
def exact_rb_diagnostics(
    alpha: float,
    scale: float,
    b: float,
    n: float,
    fc_lows:  np.ndarray,
    fc_highs: np.ndarray,
    pmf: np.ndarray,
    rb_tol: float = 1e-6,
) -> dict:
    """
    Compute P(evidence_against) and P(rb_violation) exactly by evaluating
    rb_ratio_fixed_b at each t and weighting by P(t).
    """
    from utils import rb_ratio_fixed_b

    T = len(pmf)
    ev_against = np.zeros(T)
    rb_viol    = np.zeros(T)

    for t in range(T):
        if pmf[t] < 1e-12:           # negligible weight — skip
            continue
        lo_t = fc_lows[t]
        hi_t = fc_highs[t]
        rb_lo = rb_ratio_fixed_b(np.array([lo_t]), t, alpha, scale, b, n)[0][0]
        rb_hi = rb_ratio_fixed_b(np.array([hi_t]), t, alpha, scale, b, n)[0][0]
        ev_against[t] = float((rb_lo < 1.0 - rb_tol) or (rb_hi < 1.0 - rb_tol))
        rb_viol[t]    = float(abs(round(rb_lo, 3) - round(rb_hi, 3)) > rb_tol)

    return {
        "prop_evidence_against": float(pmf @ ev_against),
        "prop_rb_violation":     float(pmf @ rb_viol),
    }

import winreg   # built-in, Windows only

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

# ════════════════════════════════════════════════════════════════════════════
# 5. Top-level sweep
# ════════════════════════════════════════════════════════════════════════════
def run_exact_sweep(
    n_sample_list: list[float],
    delta_list:    list[float],
    b: float,
    alpha_prior: float,
    scale_prior: float,
    conf_level: list[float],
    tail_prob: float = 1e-4,        # t_max covers 1 - tail_prob of prior predictive
    compute_rb: bool = True,
    output_dir: str | None = None,
) -> pd.DataFrame:
    """
    Fully deterministic sweep. Builds FCCI table once per n_sample, then
    dot-products with the prior-predictive PMF.
    """
    delta_arr = np.array(delta_list, dtype=float)
    all_dfs   = []

    

    # ── 1. Your data ───────────────────────────────────────────────────────────────
    n_obs = []
    b_exp = []
    for n in n_sample_list:
        print(f"\n── n={n} ──────────────────────────────────────────")

        # (a) Find t_max under prior predictive
        t_max = find_t_max(alpha_prior, scale_prior, b, n, tail_prob)
        print(f"   t_max = {t_max}  (covers {100*(1-tail_prob):.2f}% of prior predictive)")
        n_obs.append(t_max+1)
        b_exp.append(int(b*n))
    
    n_obs = np.array(n_obs)
    b_exp = np.array(b_exp)
    conf  = np.array(conf_level)

    assert len(n_obs) == len(b_exp) == len(conf), "All vectors must be the same length!"

    FC_DIR.mkdir(parents=True, exist_ok=True)
    input_csv = FC_DIR / "fcci_input.csv"
    r_script  = SCRIPT_DIR / "run_fcci.R"
    print("FC tables folder:", FC_DIR)
    print("R script exists:", r_script.is_file())

    # ── 2. Find existing FC tables anywhere under output/example3.2 ─────────
    def csv_basename(n_obs_i: int, b_exp_i: int) -> str:
        return f"fc_intervals_{n_obs_i}_{b_exp_i}.csv"   # name written by run_fcci.R

    def conf_matches(path: Path, c_i: float) -> bool:
        """True if the CSV was built at confidence c_i (or has no conf column)."""
        try:
            df = pd.read_csv(path, nrows=1)
        except Exception:
            return False
        if "conf" not in df.columns:
            return True
        return abs(float(df["conf"].iloc[0]) - c_i) <= 1e-9

    def find_fc_csv(n_obs_i: int, b_exp_i: int, c_i: float) -> Path | None:
        name = csv_basename(n_obs_i, b_exp_i)
        for path in sorted(OUT_DIR.rglob(name)):          # recursive search
            if conf_matches(path, c_i):
                return path
        return None

    fc_paths = [find_fc_csv(n_i, b_i, c_i) for n_i, b_i, c_i in zip(n_obs, b_exp, conf)]
    missing_mask = np.array([p is None for p in fc_paths])
    for n_i, p in zip(n_sample_list, fc_paths):
        print(f"   n={n_i}: {'found ' + str(p.relative_to(OUT_DIR)) if p else 'missing'}")

    # ── 3. Run R only for the missing tables, then move them into FC_DIR ─────
    if missing_mask.any():
        pd.DataFrame({
            "n_obs": n_obs[missing_mask],
            "b_exp": b_exp[missing_mask],
            "conf":  conf[missing_mask],
        }).to_csv(input_csv, index=False)
        print(f"Wrote {missing_mask.sum()} pending row(s) to '{input_csv}'")

        rscript_exe = find_rscript()
        print(f"Using Rscript: {rscript_exe}")
        result = subprocess.run(
            [rscript_exe, str(r_script), str(input_csv)],
            cwd=str(SCRIPT_DIR),          # run_fcci.R writes its CSVs here
            capture_output=True,
            text=True,
            errors="replace",
        )
        print("R return code:", result.returncode)
        print("R stdout:", repr(result.stdout))
        print("R stderr:", repr(result.stderr))
        if result.returncode != 0:
            raise RuntimeError(f"R execution failed with code {result.returncode}")
        print("R execution finished successfully.")

        for i in np.flatnonzero(missing_mask):
            name = csv_basename(n_obs[i], b_exp[i])
            written = SCRIPT_DIR / name
            if not written.is_file():
                raise RuntimeError(f"R did not write {written}")
            dest = FC_DIR / name
            shutil.move(str(written), str(dest))
            fc_paths[i] = dest
            print(f"   moved {name} -> {dest.relative_to(SCRIPT_DIR)}")
    else:
        print("All FC tables found under output/example3.2 — skipping R entirely.")

    for i,n in enumerate(n_sample_list):
        print(f"\n── n={n} ──────────────────────────────────────────")

        # (a) Find t_max under prior predictive
        t_max = find_t_max(alpha_prior, scale_prior, b, n, tail_prob)
        print(f"   t_max = {t_max}  (covers {100*(1-tail_prob):.2f}% of prior predictive)")
        # (b) Build prior-predictive PMF
        pmf = prior_predictive_pmf(t_max, alpha_prior, scale_prior, b, n)

        # (c) Build FCCI lookup table for t = 0..t_max
        print(f"   Building FCCI table for t in [0, {t_max}]...")
        fc_bands = pd.read_csv(fc_paths[i])
        fc_lows  = fc_bands['lower'] / n    # λ units
        print(fc_lows[0])
        fc_highs = fc_bands['upper'] / n
        # (d) Exact coverage
        df_cov = exact_coverage(
            alpha_prior, scale_prior, b, n,
            delta_arr, fc_lows, fc_highs, pmf
        )
        df_cov["n_sample"] = n
        df_cov["conf_level"] = float(conf[i])

        # (e) RB diagnostics (optional)
        if compute_rb:
            rb_stats = exact_rb_diagnostics(
                alpha_prior, scale_prior, b, n,
                fc_lows, fc_highs, pmf
            )
            for k, v in rb_stats.items():
                df_cov[k] = v

        all_dfs.append(df_cov)
        print(df_cov.to_string(index=False))

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            df_cov.to_csv(f"{output_dir}/exact_n{int(n)}.csv", index=False)

    return pd.concat(all_dfs, ignore_index=True)


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════
# 6. FC confidence levels = plausible-interval confidence (Example 3.1 table)
# ════════════════════════════════════════════════════════════════════════════
def plausible_interval_conf_levels(n_sample_list, alpha, scale, b,
                                   decimals: int | None = 3,
                                   grid_step: float = 0.1) -> list[float]:
    """
    conf(n) = 1 - max_{lambda_0} BiasAgainst(lambda_0; n), the "Frequentist
    Conf." column of the Example 3.1 bias-against table.

    Reads output/example3.1/alpha{alpha}_b{b}/baga_N{n}/bias_against_summary.csv
    written by example3point1.py, so the two tables always agree. Any n
    without that file is computed here with rbinfer on the same lambda_0 grid.
    """
    src = SCRIPT_DIR / "output" / "example3.1" / f"alpha{alpha:g}_b{b:g}"
    levels = []
    for n in n_sample_list:
        f = src / f"baga_N{n}" / "bias_against_summary.csv"
        if f.is_file():
            summ = pd.read_csv(f).set_index("Metric")["Value"]
            max_bias = float(summ["max_bias"])
            where = f"read from {f.relative_to(SCRIPT_DIR)}"
        else:
            from rbinfer.simulation import run_baga_sweep
            low  = max(1e-10, gamma_dist.ppf(0.0001, a=alpha, scale=scale))
            high = gamma_dist.ppf(0.9999, a=alpha, scale=scale)
            grid = np.append(np.arange(low, high, grid_step), high)
            df = run_baga_sweep(lambda_grid=grid, alpha=alpha, scale=scale, b=b,
                                n_sample=n, output_dir=str(OUT_DIR / "conf_levels" / f"baga_N{n}"))
            max_bias = float(df["bias_against"].max())
            where = "computed with rbinfer"
        conf_n = 1.0 - max_bias
        if decimals is not None:
            conf_n = round(conf_n, decimals)
        levels.append(conf_n)
        print(f"   n={n}: confidence {conf_n}  ({where})")
    return levels


if __name__ == "__main__":
    B_BOUND_FOR_PRIOR = 10
    alpha_prior       = 1.0
    beta_elicited     = elicit_exp_rate(0, B_BOUND_FOR_PRIOR, 0.95)
    scale_prior       = 1.0 / beta_elicited
    b                 = 1.0
    EXAMPLE           = "3.2"                          # used in captions
    prior_note        = f"Known background $b={b:g}$."

    n_sample_list = [1, 5, 10, 25, 50, 100]

    # FC confidence levels = Frequentist Conf. of the plausible interval
    # (0.702, 0.860, 0.904, 0.945, 0.964, 0.974 for alpha = 1, b = 1)
    print("FC confidence levels from the plausible interval:")
    conf_level = plausible_interval_conf_levels(n_sample_list, alpha_prior,
                                                scale_prior, b)

    df_summary = run_exact_sweep(
        n_sample_list = n_sample_list,
        delta_list    = [1, 2, 3],
        b             = b,
        alpha_prior   = alpha_prior,
        scale_prior   = scale_prior,
        conf_level    = conf_level,
        tail_prob     = 1e-4,        # t_max covers 99.99%
        compute_rb    = True,
        output_dir    = str(EXACT_DIR),
    )
    df_summary.to_csv(OUT_DIR / "exact_summary.csv", index=False)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    # ── Table 1: Type II error, all deltas in one table ───────────────────────
    type_ii = df_summary.pivot(
        index="n_sample", columns="delta", values="covers_either_shift"
    ).reset_index()
    type_ii = type_ii.rename(columns={
        "n_sample": r"$n$",
        **{d: rf"Coverage $\delta={d:g}$" for d in df_summary["delta"].unique()},
    })
    type_ii[r"$n$"] = type_ii[r"$n$"].astype(int)
    tex = type_ii.to_latex(
        index=False,
        escape=False,
        float_format="%.3f",
        caption=(
            "Coverage of at least one of the meaningfully false values "
            "$\\lambda_{true} \\pm \\delta/2$ for several values of "
            f"$n$ and $\\delta$ in Example {EXAMPLE}. {prior_note}"
        ),
        label="tab:type_ii_fixedb",
        column_format="l" + "c" * (len(type_ii.columns) - 1),
        position="t",
    )
    print("\n% --- Type II error ---")
    print(tex)
    (TEX_DIR / "type_ii_fixedb.tex").write_text(tex, encoding="utf-8")

    # ── Table 2: Coverage and LR diagnostics ──────────────────────────────────
    cov_rb = (
        df_summary.groupby("n_sample", as_index=False).first()
        [["n_sample", "conf_level", "prop_evidence_against", "prop_rb_violation"]]
        .copy()
    )
    cov_rb = cov_rb.rename(columns={
        "n_sample": r"$n$",
        "conf_level": "Confidence",
        "prop_evidence_against": "Prob. violates evidence",
        "prop_rb_violation": "Prob. violates likelihood ordering",
    })
    cov_rb[r"$n$"] = cov_rb[r"$n$"].astype(int)
    tex = cov_rb.to_latex(
        index=False,
        escape=False,
        float_format="%.3f",
        caption=(
            "Prior probabilities that FCCI violates evidence "
            "(includes values that have evidence against them) "
            "and violates the likelihood ordering "
            "(excludes values which have higher likelihoods than "
            f"values included) in Example {EXAMPLE}. {prior_note}"
        ),
        label="tab:coverage_rb_fixedb",
        column_format="lccc",
        position="t",
    )
    print("\n% --- Coverage and LR diagnostics ---")
    print(tex)
    (TEX_DIR / "coverage_rb_fixedb.tex").write_text(tex, encoding="utf-8")

    # ── Full results per delta (all coverage columns) ─────────────────────────
    rename_dict = {
        "n_sample":              r"$n$",
        "coverage_true":         r"Coverage of $\lambda$",
        "coverage_lo_shift":     r"Coverage of $\lambda - \delta/2$",
        "coverage_hi_shift":     r"Coverage of $\lambda + \delta/2$",
        "covers_both_shifts":    r"Coverage of both shifts",
        "covers_either_shift":   r"Coverage of either shift",
        "prop_evidence_against": r"Proportion evidence against",
        "prop_rb_violation":     r"Proportion RB violation",
    }
    for delta_val in sorted(df_summary["delta"].unique()):
        subset = (df_summary[df_summary["delta"] == delta_val]
                  .drop(columns=["delta", "conf_level"]).rename(columns=rename_dict))
        subset[r"$n$"] = subset[r"$n$"].astype(int)
        subset = subset[[r"$n$"] + [c for c in subset.columns if c != r"$n$"]]
        tex = subset.round(4).to_latex(
            index=False, escape=False, float_format="%.4f",
            caption=f"Exact prior-predictive coverage for $\\delta = {delta_val:g}$ "
                    f"in Example {EXAMPLE}. {prior_note}",
            label=f"tab:exact_fixedb_delta_{int(delta_val)}",
        )
        (TEX_DIR / f"exact_fixedb_delta_{int(delta_val)}.tex").write_text(tex, encoding="utf-8")

    print(f"\nAll results and tables saved under {OUT_DIR}")