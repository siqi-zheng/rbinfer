import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import subprocess
import os
import winreg
from scipy.stats import gamma
from utils import rb_plausible_interval_fixed_b_fast_accurate, elicit_exp_rate, rb_plausible_interval_fixed_b, rb_ratio_fixed_b
from rbinfer.bias import compute_baga, compute_bif
from rbinfer.simulation import summarise_bif, run_bif_sweep, summarise_baga, run_baga_sweep
from pathlib import Path

# ==========================================
# 1. SCENARIO CONFIGURATION
# ==========================================
# Physics Context: L = 100 fb^-1
# Signal (lambda): 1 fb -> 100 events
# Background (b): 2 fb -> 200 events
np.random.seed(42)

N_SAMPLE = 10        # Integrated Luminosity (fb^-1)
MU_TRUE = 5           # True Signal Cross-section (fb)
B_BG_NOMINAL = 1     # Nominal Background Cross-section (fb)
DELTA = 2
# Prior Beliefs
B_BOUND_FOR_PRIOR = 10 # Signal is likely < 10 fb
ALPHA_PRIOR = 1.0        # Exponential signal prior

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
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

def FC_poisson_R(n, b, cl):
    rscript_exe = find_rscript()

    script_dir = Path(__file__).resolve().parent
    r_script = script_dir / "example3point1.R"

    if not r_script.is_file():
        raise FileNotFoundError(
            f"R script not found: {r_script}"
        )

    cmd = [
        str(rscript_exe),
        "--vanilla",
        str(r_script),
        str(int(n)),
        str(float(b)),
        str(float(cl)),
    ]

    result = subprocess.run(
        cmd,
        cwd=str(script_dir),
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Rscript failed (exit code {result.returncode})\n"
            f"Command: {cmd}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    try:
        values = np.fromstring(
            result.stdout.strip(),
            sep=",",
        )
        if values.shape != (2,) or not np.all(np.isfinite(values)):
            raise ValueError("Expected two finite endpoints")
        return values
    except ValueError as exc:
        raise RuntimeError(
            f"Unexpected R output: {result.stdout!r}"
        ) from exc
    
def check_prior_data_conflict_nuisance(t_obs, s_alpha, s_scale, B_BG_NOMINAL, n_sample, n_mc_samples=100000):
    """Prior Predictive Check including Background Uncertainty."""
    lam_samples = np.random.gamma(shape=s_alpha, scale=s_scale, size=n_mc_samples)
    
    mu_samples = n_sample * (lam_samples + B_BG_NOMINAL)
    t_samples = np.random.poisson(mu_samples)
    
    pvalue = (t_samples <= t_obs).mean()
    q_lower = np.percentile(t_samples, 2.5)
    q_upper = np.percentile(t_samples, 97.5)
    in_central = (q_lower <= t_obs <= q_upper)
    
    return pvalue, in_central, q_lower, q_upper, t_samples

def plot_prior_predictive(t_obs, t_samples, bins=50):
    """
    Plots the prior predictive distribution with a stepped outline and 
    fills the tail area based on the observed value.
    """

    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate weights to normalize the histogram (probability density/mass)
    weights = np.ones_like(t_samples) / len(t_samples)
    
    # 3. Plot the outline (The "No filled connected histogram")
    # histtype='step' draws the outline
    counts, bin_edges, _ = ax.hist(t_samples, bins=bins, weights=weights, 
                                   histtype='step', color='black', linewidth=1.5, 
                                   label='Prior Predictive Distribution')

    # 4. Determine which tail to fill "based on the obs"
    # If obs is below median, shade left. If above, shade right.
    median_t = np.median(t_samples)
    
    if t_obs < median_t:
        # Left Tail Case
        tail_mask = t_samples <= t_obs
        tail_label = rf'Tail ($T \leq {t_obs}$)'
        tail_color = 'tab:blue'
        p_val_display = np.mean(tail_mask) # The p-value from your snippet
    else:
        # Right Tail Case
        tail_mask = t_samples >= t_obs
        tail_label = rf'Tail ($T \geq {t_obs}$)'
        tail_color = 'tab:red'
        p_val_display = np.mean(tail_mask) # The complementary p-value

    # 5. Plot the filled tail
    # We plot a second histogram of ONLY the tail samples, utilizing the same bins
    # histtype='stepfilled' fills the area
    
    # We must ensure the weights align with the original sample size to keep height correct
    tail_weights = np.ones_like(t_samples[tail_mask]) / len(t_samples)
    
    ax.hist(t_samples[tail_mask], bins=bin_edges, weights=tail_weights,
            histtype='stepfilled', color=tail_color, alpha=0.4,
            label=tail_label)

    # 6. Add Visuals (Observed Line, Intervals)
    ax.axvline(t_obs, color='k', linestyle='--', linewidth=2, 
               label=rf'Observed $t_{{obs}}={t_obs}$')

    # Optional: Plot 95% Central Region interval lines for context
    q_lower = np.percentile(t_samples, 2.5)
    q_upper = np.percentile(t_samples, 97.5)
    ax.axvline(q_lower, color='gray', linestyle=':', alpha=0.6, label='95% Central Region interval')
    ax.axvline(q_upper, color='gray', linestyle=':', alpha=0.6)
    
    # 7. Final Formatting
    ax.set_title(f'Prior Predictive Check\nTail Prob: {p_val_display:.4f}', fontsize=14)
    ax.set_xlabel('Count')
    ax.set_ylabel('Probability')
    ax.legend()
    ax.grid(alpha=0.2)
    
    return fig, ax
# ==========================================
# 4. EXECUTION FLOW
# ==========================================
if __name__ == '__main__':
    print("--- 1. Elicitation ---")
    # Signal Prior
    beta_elicited = elicit_exp_rate(0, B_BOUND_FOR_PRIOR, 0.95)
    s_scale = 1.0 / beta_elicited
    print(f"Signal Prior: Gamma(1, {beta_elicited:.2f})")

    # One lambda_0 grid for every sweep (true-data sweep and tables),
    # built exactly as in example3point5.py
    GRID_STEP = 0.1
    low  = max(1e-10, gamma.ppf(0.0001, a=ALPHA_PRIOR, scale=s_scale))
    high = gamma.ppf(0.9999, a=ALPHA_PRIOR, scale=s_scale)
    lambda_grid = np.append(np.arange(low, high, GRID_STEP), high)

    # Output folder tagged by prior settings
    tag = f"alpha{ALPHA_PRIOR:g}_b{B_BG_NOMINAL:g}"
    label_tag = tag.replace(".", "p")
    SCRIPT_DIR = Path(__file__).resolve().parent
    output_base = SCRIPT_DIR / "output" / "example3.1" / tag
    output_base.mkdir(parents=True, exist_ok=True)

    print("\n--- 2. Bias Calculation (Pre-Data) ---")
    bias_against = compute_baga(0.0, ALPHA_PRIOR, s_scale, 
                                    B_BG_NOMINAL, N_SAMPLE)
    # Alternative hypothesis: Lambda=5 (significant signal)
    bias_favor = np.max(compute_bif(DELTA, ALPHA_PRIOR, s_scale, 
                                        B_BG_NOMINAL, N_SAMPLE, DELTA))
    print(f"Bias Against H0 (lambda=0): {bias_against:.4f}")
    print(f"Bias In Favor of H0 (vs lambda=5): {bias_favor:.4f}")

    print("\n--- 3. Data Generation ---")
    # Generate Obs from mixture (True Signal + Nominal BG)
    # Note: In a real run, Nature picks one specific b. 
    # But for "expected" behavior we usually simulate from the nominal rates.
    t_obs = 57
    print(f"Observation: {t_obs}")
    #     plt.show()
    print("\n--- 4. Analysis ---")
    # Prior Predictive Check
    pval, in_central, qL, qU, t_samples = check_prior_data_conflict_nuisance(
        t_obs, ALPHA_PRIOR, s_scale, B_BG_NOMINAL, N_SAMPLE
        )
    pval = np.min([pval,1-pval])
    print(f"Prior Predictive Check: {pval}")
    # pval, in_central, qL, qU = check_prior_data_conflict_nuisance_exact(
    #     t_obs, ALPHA_PRIOR, s_scale, B_BG_NOMINAL, N_SAMPLE)[0]
    # print(f"Prior Predictive Check (Non-MC): {pval}")
    fig_pp, _ = plot_prior_predictive(t_obs, t_samples)
    fig_pp.savefig(output_base / "prior_predictive.pdf", bbox_inches="tight")
    plt.close(fig_pp)
    # Interval and RB Curve
    # lam_plot_grid = np.linspace(0, 15, 1000) # Plot range relevant to signal
    
    rb_info = rb_plausible_interval_fixed_b(
        t_obs,ALPHA_PRIOR, s_scale, B_BG_NOMINAL, N_SAMPLE
    )

    lam_L, lam_U = rb_info['interval']
    rb_vec = rb_info['rb_ratio']
    lam_plot_grid = rb_info['lambda_grid']
    rb_at_0 = np.interp(0.0, lam_plot_grid, rb_vec)
    strength = rb_info['strength']

    out_dir_baga = str(output_base / "true_data")
    df_baga = run_baga_sweep(
        lambda_grid=lambda_grid, alpha=ALPHA_PRIOR, scale=s_scale, 
        b=B_BG_NOMINAL, n_sample=N_SAMPLE, output_dir=out_dir_baga
    )
    # BagA is typically the maximum probability of false evidence against the null
    summary_baga = summarise_baga(df_baga, out_dir_baga, ALPHA_PRIOR, s_scale)
    baga_val = summary_baga['max_bias']
    baga_val_avg = summary_baga['average_bias']
    baga_val0 = summary_baga['bias_at_zero']

        # Posterior Content
    # Unnormalized Post ~ RB * Prior
    prior_dens = gamma.pdf(lam_plot_grid, a=ALPHA_PRIOR, scale=s_scale)
    post_unnorm = rb_vec * prior_dens
    norm_const = np.trapezoid(post_unnorm, lam_plot_grid)
    post_dens = post_unnorm / norm_const

    mask_int = (lam_plot_grid >= lam_L) & (lam_plot_grid <= lam_U)
    post_content = np.trapezoid(post_dens[mask_int], lam_plot_grid[mask_int])
    
    print(f"RB(0): {rb_at_0:.3f}")
    print(f"Interval: [{lam_L}, {lam_U}]")
    print(f"Content: {post_content:.3f}")
    rb_info2 = rb_plausible_interval_fixed_b_fast_accurate(
        t_obs,ALPHA_PRIOR, s_scale, B_BG_NOMINAL, N_SAMPLE
    )
    print(f"Interval_fa_method: {rb_info2['interval']}")
    mask_int = (lam_plot_grid >= rb_info2['interval'][0]) & (lam_plot_grid <= rb_info2['interval'][1])
    post_content = np.trapezoid(post_dens[mask_int], lam_plot_grid[mask_int])
    print(f"Content_fa_method: {post_content:.3f}")
    print(f"Strength: {strength:.3f}")



    FCCI_LL, FCCI_UL = (
    FC_poisson_R(
        t_obs,
        B_BG_NOMINAL * N_SAMPLE,
        1 - baga_val
    )
    / N_SAMPLE
    )
    print(f"FCCI Interval: [{FCCI_LL}, {FCCI_UL}]")
    FCCI_rb_ratio = rb_ratio_fixed_b([FCCI_LL, FCCI_UL],t_obs,ALPHA_PRIOR,s_scale,B_BG_NOMINAL,N_SAMPLE)[0]
    print(f"FCCI Interval RB Ratio: [{FCCI_rb_ratio[0]}, {FCCI_rb_ratio[1]}]")    
    FCCI_mask_int = (lam_plot_grid >= FCCI_LL) & (lam_plot_grid <= FCCI_UL)
    FCCI_post_content = np.trapezoid(post_dens[FCCI_mask_int], lam_plot_grid[FCCI_mask_int])
    print(f"FCCI Interval Posterior Probability: {FCCI_post_content}")

    rb_info2 = rb_plausible_interval_fixed_b(
        t_obs,ALPHA_PRIOR, s_scale, B_BG_NOMINAL, N_SAMPLE, gamma_credible=FCCI_post_content
    )
    print(rb_info2)
    bci_lower = rb_info2['credible_region'][0]
    bci_upper = rb_info2['credible_region'][1]
    print(rb_ratio_fixed_b([bci_lower],t_obs,ALPHA_PRIOR, s_scale, B_BG_NOMINAL, N_SAMPLE))
    print(rb_ratio_fixed_b([bci_upper],t_obs,ALPHA_PRIOR, s_scale, B_BG_NOMINAL, N_SAMPLE))
    print(rb_ratio_fixed_b([rb_info['interval'][0]],t_obs,ALPHA_PRIOR, s_scale, B_BG_NOMINAL, N_SAMPLE))
    print(rb_ratio_fixed_b([rb_info['interval'][1]],t_obs,ALPHA_PRIOR, s_scale, B_BG_NOMINAL, N_SAMPLE))
    
    bci_mask_int = (lam_plot_grid >= bci_lower) & (lam_plot_grid <= bci_upper)
    bci_post_content = np.trapezoid(post_dens[bci_mask_int], lam_plot_grid[bci_mask_int])
    print(bci_post_content)
    # ==========================================
    # 5. PLOTTING
    # ==========================================
    plt.rcParams.update({
        "font.family": "serif", "font.size": 14, "axes.labelsize": 16, "axes.titlesize": 16,
        "axes.linewidth": 1.2, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True #, "legend.frameon": False
    })

    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    # Plot 1

    # --- Plot 1: Densities ---

    # --- Plot 1: Densities ---
    # 1. Signal Prior: Changed from Gray to Green for better visibility
    ax[0].plot(lam_plot_grid, prior_dens, linestyle='--', color='#2ca02c', lw=2,
               label=r'Signal Prior $\pi(\lambda)$')
               
    # 2. Background: Red Dash-Dot
    ax[0].axvline(B_BG_NOMINAL, color='#cc0000', linestyle=':', alpha=0.6, lw=2,
                  label=r'Background')
                  
    # 3. Posterior: Blue Solid
    ax[0].plot(lam_plot_grid, post_dens, linestyle='-', color='#0033cc', lw=2.5,
               label=r'Posterior $\pi(\lambda|\bar{{x}})$')
               
    # # 4. Fill Plausible Region
    # ax[0].fill_between(lam_plot_grid, 0, post_dens, where=mask_int, color='#0033cc', alpha=0.15,
    #                    label='Plausible Region')
                       
    # # 5. Fill FCCI Region: Changed from Gray to Orange
    # ax[0].fill_between(lam_plot_grid, 0, post_dens, where=FCCI_mask_int, color='#ff7f0e', alpha=0.15,
    #                    label='FCCI Region', hatch="//")
                       
    # 6. NEW: Add dashed vertical lines for both intervals in Plot 1
    ax[0].axvline(lam_L, color='#0033cc', linestyle='--', alpha=0.6, label='Plausible Limits')
    ax[0].axvline(lam_U, color='#0033cc', linestyle='--', alpha=0.6)
    ax[0].axvline(FCCI_LL, color='#ff7f0e', linestyle='-.', alpha=0.6, label='FCCI Limits')
    ax[0].axvline(FCCI_UL, color='#ff7f0e', linestyle='-.', alpha=0.6)

    # Decoration
    ax[0].set_xlabel(r'Parameters ($\lambda$ and $b$)') 
    ax[0].set_ylabel('Probability Density')
    
    # Text Box
    ax[0].text(0.95, 0.95,
               f'N = {N_SAMPLE:.0f}\n'
               f'$\\bar{{x}}={t_obs/N_SAMPLE}$\n'
               f'$b={B_BG_NOMINAL}$',
               transform=ax[0].transAxes, ha='right', va='top', fontsize=12,
               bbox=dict(facecolor='white', edgecolor='black', alpha=.8))
               
    ax[0].set_ylim(bottom=0)
    ax[0].set_xlim(0, 8) 
    ax[0].legend(loc='best', fontsize=10, facecolor="white", framealpha=1.0, edgecolor='black')
    ax[0].set_box_aspect(1)

    # --- Plot 2: Relative Belief Ratio ---
    ax[1].plot(lam_plot_grid, rb_vec, '-', color='#cc0000', lw=2.5, label='RB Ratio')
    ax[1].axhline(1.0, color='black', linestyle=':', lw=1.5, label='Evidence Threshold')
    
    # Updated to match Plot 1's blue color for the Plausible Interval
    ax[1].axvline(lam_L, color='#0033cc', linestyle='--', alpha=0.6, label='Plausible Interval')
    ax[1].axvline(lam_U, color='#0033cc', linestyle='--', alpha=0.6)
    
    # Updated to match Plot 1's orange color for the FCCI Interval
    ax[1].axvline(FCCI_LL, color='#ff7f0e', linestyle='-.', alpha=0.6, label='FCCI Interval')
    ax[1].axvline(FCCI_UL, color='#ff7f0e', linestyle='-.', alpha=0.6)
    
    # ax[1].scatter([0], [rb_at_0], s=50, color='black', zorder=5, label=f'$RB(0)={rb_at_0:.2f}$')
    ax[1].set_xlabel(r'Signal Rate $\lambda$')
    ax[1].set_ylabel(r'RB Ratio')
    ax[1].set_xlim(0, 8)
    ax[1].legend(loc='upper left', fontsize=10, facecolor="white", framealpha=1.0, edgecolor='black')
    ax[1].set_box_aspect(1)
    
    plt.tight_layout()
    fig.savefig(output_base / "posterior_rb.pdf", bbox_inches="tight")
    plt.close(fig)

    # # 1. Signal Prior: Grey Dashed
    # ax[0].plot(lam_plot_grid, prior_dens, linestyle='--', color='gray', lw=2, 
    #            label=r'Signal Prior $\pi(\lambda)$')

    # # 2. Background: Red Dash-Dot (Distinct style)
    # # We plot b here to compare the uncertainty of b vs lambda
    # ax[0].axvline(B_BG_NOMINAL, color='#cc0000', linestyle='--', alpha=0.4,
    #               label=r'Background')

    # # 3. Posterior: Blue Solid
    # ax[0].plot(lam_plot_grid, post_dens, linestyle='-', color='#0033cc', lw=2.5, 
    #            label=r'Posterior $\pi(\lambda|\bar{{x}})$')

    # # 4. Fill Plausible Region
    # ax[0].fill_between(lam_plot_grid, 0, post_dens, where=mask_int, color='#0033cc', alpha=0.15, 
    #                    label='Plausible Region')
    # ax[0].fill_between(lam_plot_grid, 0, post_dens, where=FCCI_mask_int, color='gray', alpha=0.15, 
    #                    label='FCCI')

    # # Decoration
    # ax[0].set_xlabel(r'Parameters ($\lambda$ and $b$)') # Updated label since we plot both
    # ax[0].set_ylabel('Probability Density')
    # # ax[0].set_title(r'Bayesian Inference', loc='left')

    # # Text Box
    # ax[0].text(0.95, 0.95, 
    #            f'N = {N_SAMPLE:.0f}\n'
    #            f'$\\bar{{x}}={t_obs/N_SAMPLE}$\n'
    #            f'$B={B_BG_NOMINAL}$', 
    #            transform=ax[0].transAxes, ha='right', va='top', fontsize=12, 
    #            bbox=dict(facecolor='white', edgecolor='none', alpha=.8))

    # ax[0].set_ylim(bottom=0)
    # ax[0].set_xlim(0, 8) # Adjusted to see details
    # ax[0].legend(loc='best', fontsize=11)
    # ax[0].set_box_aspect(1)

    # # Plot 2
    # # Plot 2: Relative Belief Ratio
    # ax[1].plot(lam_plot_grid, rb_vec, '-', color='#cc0000', lw=2.5, label='RB Ratio')
    # ax[1].axhline(1.0, color='black', linestyle=':', lw=1.5, label='Evidence Thereshold')
    # ax[1].axvline(lam_L, color='#cc0000', linestyle='--', alpha=0.4, label='Plausible Interval')
    # ax[1].axvline(lam_U, color='#cc0000', linestyle='--', alpha=0.4)
    # ax[1].axvline(FCCI_LL, color='gray', linestyle='--', alpha=0.4, label='FCCI Interval')
    # ax[1].axvline(FCCI_UL, color='gray', linestyle='--', alpha=0.4)
    # ax[1].scatter([0], [rb_at_0], s=50, color='black', zorder=5, label=f'$RB(0)={rb_at_0:.2f}$')

    # ax[1].set_xlabel(r'Signal Rate $\lambda$')
    # ax[1].set_ylabel(r'RB Ratio')
    # # ax[1].set_title(r'Evidence Analysis', loc='right')
    # ax[1].set_xlim(0, 8)
    # ax[1].legend(loc='upper left', fontsize=11) # Added Legend
    # ax[1].set_box_aspect(1)

    # plt.tight_layout()
    # plt.show()

    # # ==========================================
    # # 6. REPORT
    # # ==========================================
    evidence_str = "favoring" if rb_at_0 > 1 else "against"
    conflict_str = (
        "no significant conflict"
        if in_central else "potential conflict"
    )

    latex_paragraph = rf"""
    \textbf{{Results Analysis:}}
    The experiment analyzed an experiment with sample size
    $N={N_SAMPLE:.0f}$, observing $T(x)={t_obs}$ events,
    $\bar{{x}}={t_obs/N_SAMPLE}$.
    The background is $b={B_BG_NOMINAL}$.

    An exponential signal prior $\pi(\lambda)$ was elicited
    such that $P(\lambda<{B_BOUND_FOR_PRIOR})=0.95$.

    The prior predictive check (tail probability
    $p={pval:.3f}$) indicates {conflict_str}
    between the model and the data.

    The bias against $H_0$ is {bias_against:.3f},
    and the bias in favor of $H_0$ (practical significance
    $\delta={DELTA}$) is {bias_favor:.3f}, corresponding
    to a Bayesian statistical power of {1-bias_favor:.3f}.

    The relative belief ratio at the null hypothesis
    ($H_0:\lambda=0$) is $RB(0)={rb_at_0:.3f}$,
    providing evidence \textbf{{{evidence_str}}}
    the null hypothesis.

    The resulting plausible interval is
    $\lambda\in[{lam_L:.3f},{lam_U:.3f}]$,
    containing {post_content*100:.1f}\%
    of the posterior probability.

    For comparison, the Feldman--Cousins confidence interval
    at nominal confidence level {100*(1-baga_val):.1f}\%
    is $\lambda\in[{FCCI_LL:.3f},{FCCI_UL:.3f}]$.
    The relative belief ratios at its lower and upper endpoints
    are $RB({FCCI_LL:.3f})={FCCI_rb_ratio[0]:.3f}$
    and $RB({FCCI_UL:.3f})={FCCI_rb_ratio[1]:.3f}$,
    respectively.
    The Feldman--Cousins interval contains
    {FCCI_post_content*100:.1f}\%
    of the posterior probability.
    """
    # # ==========================================
    # # Generate Sweeps and LaTeX Tables
    # # ==========================================
    print("\n" + "=" * 40 + "\nLATEX REPORT\n" + "=" * 40)
    print(latex_paragraph)
    (output_base / "report.tex").write_text(latex_paragraph, encoding="utf-8")


    # Uniform lambda_0 grid with step 0.1
    N_SAMPLES_LIST = [1, 5, 10, 25, 50, 100]
    DELTAS_LIST = [1, 2, 3]
    # ==========================================
    # 7. TABLES
    # ==========================================
    baga_rows = []
    bif_results = {}

    # Table 1: Bias Against
    for n_sample in N_SAMPLES_LIST:
        out_dir_baga = output_base / f"baga_N{n_sample}"

        df_baga = run_baga_sweep(
            lambda_grid=lambda_grid, alpha=ALPHA_PRIOR, scale=s_scale,
            b=B_BG_NOMINAL, n_sample=n_sample, output_dir=str(out_dir_baga)
        )
        summary_baga = summarise_baga(df_baga, str(out_dir_baga),
                                      ALPHA_PRIOR, s_scale)

        baga_rows.append({
            "n": n_sample,
            "freq_conf": 1.0 - summary_baga["max_bias"],
            "bayes_conf": 1.0 - summary_baga["average_bias"],
            # exactly at lambda_0 = 0, not the first grid point
            "ba_h0": compute_baga(0.0, ALPHA_PRIOR, s_scale, B_BG_NOMINAL, n_sample),
        })

    # Table 2: Bias In Favor
    for delta in DELTAS_LIST:
        bif_results[delta] = {}
        for n_sample in N_SAMPLES_LIST:
            out_dir_bif = output_base / f"bif_N{n_sample}_d{delta}"

            df_bif = run_bif_sweep(
                lambda_grid=lambda_grid, alpha=ALPHA_PRIOR, scale=s_scale,
                b=B_BG_NOMINAL, n_sample=n_sample, delta=delta,
                output_dir=str(out_dir_bif)
            )
            summary_bif = summarise_bif(df_bif, str(out_dir_bif),
                                        ALPHA_PRIOR, s_scale)

            bif_results[delta][n_sample] = {
                "h0": max(compute_bif(0.0, ALPHA_PRIOR, s_scale,
                                      B_BG_NOMINAL, n_sample, delta)),
                "avg": summary_bif["average_bias"],
            }

    prior_caption = rf"($\alpha={ALPHA_PRIOR:g}$, $b={B_BG_NOMINAL:g}$)"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"$n$ & Frequentist Conf. & Bayesian Conf. & $H_0:\lambda=0$ \\",
        r"\midrule",
    ]
    for r in baga_rows:
        lines.append(
            f'{r["n"]} & {r["freq_conf"]:.3f} & '
            f'{r["bayes_conf"]:.3f} & {r["ba_h0"]:.3f} \\\\'
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Frequentist confidence and Bayesian confidence "
        r"for the plausible interval, and bias against for $H_0$, "
        rf"for several values of $n$ in Example 3.1 {prior_caption}.}}",
        rf"\label{{tab:bias_against_{label_tag}}}",
        r"\end{table}",
    ])
    latex_baga = "\n".join(lines)
    print("\n" + latex_baga)

    blocks = []
    for delta in DELTAS_LIST:
        block = [
            r"\begin{tabular}{lcc}",
            rf"\multicolumn{{3}}{{c}}{{$\delta={delta}$}} \\",
            r"\midrule",
            r"$n$ & $H_0$ & Bif \\",
            r"\midrule",
        ]
        for n_sample in N_SAMPLES_LIST:
            r = bif_results[delta][n_sample]
            block.append(f'{n_sample} & {r["h0"]:.3f} & {r["avg"]:.3f} \\\\')
        block.append(r"\bottomrule")
        block.append(r"\end{tabular}")
        blocks.append("\n".join(block))

    latex_bif = "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        "\n\\hspace{.5cm}\n".join(blocks),
        r"\caption{Bias in favor for $H_0$ and the plausible "
        r"interval (Bif) for several values of $n$ and "
        rf"$\delta$ in Example 3.1 {prior_caption}.}}",
        rf"\label{{tab:bias_in_favor_split_{label_tag}}}",
        r"\end{table}",
    ])
    print("\n" + latex_bif)

    (output_base / "bias_against.tex").write_text(latex_baga, encoding="utf-8")
    (output_base / "bias_in_favor.tex").write_text(latex_bif, encoding="utf-8")
    print(f"\nLaTeX tables saved to {output_base}")