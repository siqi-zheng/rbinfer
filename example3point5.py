"""
Example 3.5 -- signal lambda with an uncertain background b.

Same workflow and tables as example3point1.py. The only modelling difference
is that b now has a Gamma prior, elicited from a mode and a +/- relative
uncertainty, and every rbinfer call receives b = [alpha_b, scale_b] instead of
a fixed number. rbinfer then switches to the exact NB (x) NB / Poisson (x) NB
convolutions internally.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import gamma

from rbinfer.priors import elicit_exp_rate, elicit_gamma_prior
from rbinfer.inference import (
    rb_plausible_interval_variable_b,
    rb_plausible_interval_variable_b_fast_accurate,
    rb_ratio_variable_b,
    strength_at_a_point_variable_b,
)
from rbinfer.bias import compute_baga, compute_bif
from rbinfer.simulation import (
    summarise_bif, run_bif_sweep, summarise_baga, run_baga_sweep
)
# Reuse the R Feldman-Cousins wrapper and the plot helper from Example 3.1
# (example3point1.R must sit next to example3point1.py).
from example3point1 import FC_poisson_R, plot_prior_predictive

# ==========================================
# 1. SCENARIO CONFIGURATION
# ==========================================
np.random.seed(42)

N_SAMPLE = 10            # Integrated luminosity (fb^-1)
MU_TRUE = 1              # True signal cross-section (fb)
B_BG_NOMINAL = 5         # Background prior mode (fb)
B_UNCERTAINTY = 0.1      # +/- 10% systematic, 95% prior content
DELTA = 2
# Prior beliefs
B_BOUND_FOR_PRIOR = 10   # Signal is likely < 10 fb
ALPHA_PRIOR = 1.0        # Exponential signal prior

# Tables
N_SAMPLES_LIST = [1, 5, 10, 25, 50, 100]
DELTAS_LIST = [1, 2, 3]
GRID_STEP = 0.1
N_GRID_RB = 50_000       # same resolution as the fixed-b example


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def check_prior_data_conflict_nuisance_vb(t_obs, s_alpha, s_scale,
                                          alpha_b, scale_b, n_sample,
                                          n_mc_samples=100000):
    """Prior predictive check with a Gamma prior on the background."""
    lam_samples = np.random.gamma(shape=s_alpha, scale=s_scale, size=n_mc_samples)
    b_samples = np.random.gamma(shape=alpha_b, scale=scale_b, size=n_mc_samples)
    mu_samples = n_sample * (lam_samples + b_samples)
    t_samples = np.random.poisson(mu_samples)

    pvalue = (t_samples <= t_obs).mean()
    q_lower = np.percentile(t_samples, 2.5)
    q_upper = np.percentile(t_samples, 97.5)
    in_central = (q_lower <= t_obs <= q_upper)

    return pvalue, in_central, q_lower, q_upper, t_samples


def make_lambda_grid(alpha, scale, step=GRID_STEP):
    """Uniform lambda_0 grid between the 0.01% and 99.99% prior quantiles."""
    low = max(1e-10, gamma.ppf(0.0001, a=alpha, scale=scale))
    high = gamma.ppf(0.9999, a=alpha, scale=scale)
    grid = np.arange(low, high, step)
    return np.append(grid, high)


# ==========================================
# 4. EXECUTION FLOW
# ==========================================
if __name__ == '__main__':
    print("--- 1. Elicitation ---")
    # Signal prior
    beta_elicited = elicit_exp_rate(0, B_BOUND_FOR_PRIOR, 0.95)
    s_scale = 1.0 / beta_elicited
    print(f"Signal Prior: Gamma(1, rate={beta_elicited:.4f})")

    # Background prior: mode B_BG_NOMINAL, 95% in [b(1-u), b(1+u)]
    alpha_b, beta_b = elicit_gamma_prior(
        B_BG_NOMINAL,
        B_BG_NOMINAL * (1 - B_UNCERTAINTY),
        B_BG_NOMINAL * (1 + B_UNCERTAINTY),
        0.95,
    )
    scale_b = 1.0 / beta_b
    B_PRIOR = [alpha_b, scale_b]          # what rbinfer expects for random b
    print(f"Background Prior: Gamma(shape={alpha_b:.3f}, rate={beta_b:.3f}), "
          f"mean={alpha_b * scale_b:.4f}, mode={B_BG_NOMINAL}")

    # One lambda_0 grid for every sweep (true-data sweep and tables)
    lambda_grid = make_lambda_grid(ALPHA_PRIOR, s_scale)

    # Output folder tagged by prior settings
    tag = f"alpha{ALPHA_PRIOR:g}_b{B_BG_NOMINAL:g}_unc{B_UNCERTAINTY:g}"
    label_tag = tag.replace(".", "p")
    SCRIPT_DIR = Path(__file__).resolve().parent
    output_base = SCRIPT_DIR / "output" / "example3.5" / tag
    output_base.mkdir(parents=True, exist_ok=True)

    print("\n--- 2. Bias Calculation (Pre-Data) ---")
    bias_against = compute_baga(0.0, ALPHA_PRIOR, s_scale, B_PRIOR, N_SAMPLE)
    # Same convention as Example 3.1 (evaluated at lambda_0 = DELTA)
    bias_favor = np.max(compute_bif(DELTA, ALPHA_PRIOR, s_scale,
                                    B_PRIOR, N_SAMPLE, DELTA))
    print(f"Bias Against H0 (lambda=0): {bias_against:.4f}")
    print(f"Bias In Favor (delta={DELTA}): {bias_favor:.4f}")

    print("\n--- 3. Data Generation ---")
    # First RNG call after the seed, so this reproduces the old 3.5 draw.
    # Once you know the value, hard-code it as in Example 3.1.
    t_obs = 57
    print(f"Observation: {t_obs}")

    print("\n--- 4. Analysis ---")
    # Prior predictive check
    pval, in_central, qL, qU, t_samples = check_prior_data_conflict_nuisance_vb(
        t_obs, ALPHA_PRIOR, s_scale, alpha_b, scale_b, N_SAMPLE
    )
    pval = np.min([pval, 1 - pval])
    print(f"Prior Predictive Check: {pval}")
    fig_pp, _ = plot_prior_predictive(t_obs, t_samples)
    fig_pp.savefig(output_base / "prior_predictive.pdf", bbox_inches="tight")
    plt.close(fig_pp)

    # Plausible interval and RB curve (b marginalised out)
    rb_info = rb_plausible_interval_variable_b(
        t_obs, ALPHA_PRIOR, s_scale, alpha_b, scale_b, N_SAMPLE,
        n_grid=N_GRID_RB,
    )
    lam_L, lam_U = rb_info['interval']
    rb_vec = rb_info['rb_ratio']
    lam_plot_grid = rb_info['lambda_grid']
    rb_at_0 = float(rb_ratio_variable_b(
        [0.0], t_obs, ALPHA_PRIOR, s_scale, alpha_b, scale_b, N_SAMPLE
    )[0][0])

    # Strength of the evidence for H0: lambda = 0
    strength_info = strength_at_a_point_variable_b(
        t_obs, ALPHA_PRIOR, s_scale, alpha_b, scale_b, N_SAMPLE,
        lambda_null=0.0, n_grid=N_GRID_RB,
    )
    strength = strength_info.get("strength")

    # Bias against on the observed-n design (sets the FC confidence level)
    out_dir_true = output_base / "true_data"
    df_baga = run_baga_sweep(
        lambda_grid=lambda_grid, alpha=ALPHA_PRIOR, scale=s_scale,
        b=B_PRIOR, n_sample=N_SAMPLE, output_dir=str(out_dir_true)
    )
    summary_baga = summarise_baga(df_baga, str(out_dir_true), ALPHA_PRIOR, s_scale)
    baga_val = summary_baga['max_bias']
    baga_val_avg = summary_baga['average_bias']

    # Posterior density: posterior = RB * prior (normalised)
    prior_dens = gamma.pdf(lam_plot_grid, a=ALPHA_PRIOR, scale=s_scale)
    b_prior_dens = gamma.pdf(lam_plot_grid, a=alpha_b, scale=scale_b)
    post_unnorm = rb_vec * prior_dens
    post_dens = post_unnorm / np.trapezoid(post_unnorm, lam_plot_grid)

    mask_int = (lam_plot_grid >= lam_L) & (lam_plot_grid <= lam_U)
    post_content = np.trapezoid(post_dens[mask_int], lam_plot_grid[mask_int])

    print(f"RB(0): {rb_at_0:.3f}")
    print(f"Interval: [{lam_L}, {lam_U}]")
    print(f"Content: {post_content:.3f}")
    rb_info_fa = rb_plausible_interval_variable_b_fast_accurate(
        t_obs, ALPHA_PRIOR, s_scale, alpha_b, scale_b, N_SAMPLE
    )
    print(f"Interval_fa_method: {rb_info_fa['interval']}")
    print(f"Strength (H0: lambda=0): {strength}")

    # Feldman-Cousins for comparison. Standard FC has no background
    # uncertainty, so it uses the prior mode as a known background.
    FCCI_LL, FCCI_UL = (
        FC_poisson_R(t_obs, B_BG_NOMINAL * N_SAMPLE, 1 - baga_val) / N_SAMPLE
    )
    print(f"FCCI Interval: [{FCCI_LL}, {FCCI_UL}]")
    FCCI_rb_ratio = rb_ratio_variable_b(
        [FCCI_LL, FCCI_UL], t_obs, ALPHA_PRIOR, s_scale,
        alpha_b, scale_b, N_SAMPLE
    )[0]
    print(f"FCCI Interval RB Ratio: [{FCCI_rb_ratio[0]}, {FCCI_rb_ratio[1]}]")
    FCCI_mask_int = (lam_plot_grid >= FCCI_LL) & (lam_plot_grid <= FCCI_UL)
    FCCI_post_content = np.trapezoid(post_dens[FCCI_mask_int],
                                     lam_plot_grid[FCCI_mask_int])
    print(f"FCCI Interval Posterior Probability: {FCCI_post_content}")

    # RB credible region with the same posterior content as the FC interval
    rb_info_cred = rb_plausible_interval_variable_b(
        t_obs, ALPHA_PRIOR, s_scale, alpha_b, scale_b, N_SAMPLE,
        gamma_credible=FCCI_post_content, n_grid=N_GRID_RB,
    )
    bci_lower, bci_upper = rb_info_cred['credible_region']
    print(f"RB credible region: [{bci_lower}, {bci_upper}]")
    print(rb_ratio_variable_b([bci_lower, bci_upper], t_obs, ALPHA_PRIOR,
                              s_scale, alpha_b, scale_b, N_SAMPLE)[0])
    print(rb_ratio_variable_b([lam_L, lam_U], t_obs, ALPHA_PRIOR,
                              s_scale, alpha_b, scale_b, N_SAMPLE)[0])
    bci_mask_int = (lam_plot_grid >= bci_lower) & (lam_plot_grid <= bci_upper)
    bci_post_content = np.trapezoid(post_dens[bci_mask_int],
                                    lam_plot_grid[bci_mask_int])
    print(bci_post_content)

    # ==========================================
    # 5. PLOTTING
    # ==========================================
    plt.rcParams.update({
        "font.family": "serif", "font.size": 14, "axes.labelsize": 16,
        "axes.titlesize": 16, "axes.linewidth": 1.2,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
    })

    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    # --- Plot 1: Densities ---
    ax[0].plot(lam_plot_grid, prior_dens, linestyle='--', color='#2ca02c', lw=2,
               label=r'Signal Prior $\pi(\lambda)$')
    ax[0].plot(lam_plot_grid, b_prior_dens, linestyle=':', color='#cc0000',
               alpha=0.8, lw=2, label=r'Background Prior $\pi(b)$')
    ax[0].plot(lam_plot_grid, post_dens, linestyle='-', color='#0033cc', lw=2.5,
               label=r'Posterior $\pi(\lambda|\bar{x})$')
    ax[0].axvline(lam_L, color='#0033cc', linestyle='--', alpha=0.6,
                  label='Plausible Limits')
    ax[0].axvline(lam_U, color='#0033cc', linestyle='--', alpha=0.6)
    ax[0].axvline(FCCI_LL, color='#ff7f0e', linestyle='-.', alpha=0.6,
                  label='FCCI Limits')
    ax[0].axvline(FCCI_UL, color='#ff7f0e', linestyle='-.', alpha=0.6)

    ax[0].set_xlabel(r'Parameters ($\lambda$ and $b$)')
    ax[0].set_ylabel('Probability Density')
    ax[0].text(0.95, 0.95,
               f'N = {N_SAMPLE:.0f}\n'
               f'$\\bar{{x}}={t_obs / N_SAMPLE}$\n'
               f'$b\\sim$ Gamma({alpha_b:.1f}, {beta_b:.1f})',
               transform=ax[0].transAxes, ha='right', va='top', fontsize=12,
               bbox=dict(facecolor='white', edgecolor='black', alpha=.8))
    ax[0].set_ylim(bottom=0)
    ax[0].set_xlim(0, 8)
    ax[0].legend(loc='upper left', fontsize=10, facecolor="white",
                 framealpha=1.0, edgecolor='black')
    ax[0].set_box_aspect(1)

    # --- Plot 2: Relative Belief Ratio ---
    ax[1].plot(lam_plot_grid, rb_vec, '-', color='#cc0000', lw=2.5, label='RB Ratio')
    ax[1].axhline(1.0, color='black', linestyle=':', lw=1.5, label='Evidence Threshold')
    ax[1].axvline(lam_L, color='#0033cc', linestyle='--', alpha=0.6,
                  label='Plausible Interval')
    ax[1].axvline(lam_U, color='#0033cc', linestyle='--', alpha=0.6)
    ax[1].axvline(FCCI_LL, color='#ff7f0e', linestyle='-.', alpha=0.6,
                  label='FCCI Interval')
    ax[1].axvline(FCCI_UL, color='#ff7f0e', linestyle='-.', alpha=0.6)
    ax[1].set_xlabel(r'Signal Rate $\lambda$')
    ax[1].set_ylabel(r'RB Ratio')
    ax[1].set_xlim(0, 8)
    ax[1].legend(loc='upper right', fontsize=10, facecolor="white",
                 framealpha=1.0, edgecolor='black')
    ax[1].set_box_aspect(1)

    plt.tight_layout()
    fig.savefig(output_base / "posterior_rb.pdf", bbox_inches="tight")
    # plt.show()

    # ==========================================
    # 6. REPORT
    # ==========================================
    evidence_str = "favoring" if rb_at_0 > 1 else "against"
    conflict_str = ("no significant conflict" if in_central
                    else "potential conflict")
    strength_str = (f"{strength:.3f}" if strength is not None
                    else "undefined ($RB(0)=1$)")

    latex_paragraph = rf"""
    \textbf{{Results Analysis:}}
    The experiment analyzed an experiment with sample size
    $N={N_SAMPLE:.0f}$, observing $T(x)={t_obs}$ events,
    $\bar{{x}}={t_obs / N_SAMPLE}$.

    An exponential signal prior $\pi(\lambda)$ was elicited
    such that $P(\lambda<{B_BOUND_FOR_PRIOR})=0.95$.
    A gamma prior $\pi(b)$ on the background was elicited with mode
    ${B_BG_NOMINAL:g}$ and
    $P({B_BG_NOMINAL * (1 - B_UNCERTAINTY):g}<b<{B_BG_NOMINAL * (1 + B_UNCERTAINTY):g})=0.95$
    (a ${B_UNCERTAINTY * 100:g}\%$ systematic uncertainty), giving
    $b\sim\text{{gamma}}_{{rate}}({alpha_b:.2f},{beta_b:.2f})$.

    The prior predictive check (tail probability
    $p={pval:.3f}$) indicates {conflict_str}
    between the model and the data.

    The bias against $H_0$ is {bias_against:.3f},
    and the bias in favor of $H_0$ (practical significance
    $\delta={DELTA}$) is {bias_favor:.3f}, corresponding
    to a Bayesian statistical power of {1 - bias_favor:.3f}.

    The relative belief ratio at the null hypothesis
    ($H_0:\lambda=0$) is $RB(0)={rb_at_0:.3f}$,
    providing evidence \textbf{{{evidence_str}}}
    the null hypothesis, with strength {strength_str}.

    The resulting plausible interval is
    $\lambda\in[{lam_L:.3f},{lam_U:.3f}]$,
    containing {post_content * 100:.1f}\%
    of the posterior probability.

    For comparison, the Feldman--Cousins confidence interval
    at nominal confidence level {100 * (1 - baga_val):.1f}\%,
    treating the background as known at $b={B_BG_NOMINAL:g}$,
    is $\lambda\in[{FCCI_LL:.3f},{FCCI_UL:.3f}]$.
    The relative belief ratios at its lower and upper endpoints
    are $RB({FCCI_LL:.3f})={FCCI_rb_ratio[0]:.3f}$
    and $RB({FCCI_UL:.3f})={FCCI_rb_ratio[1]:.3f}$,
    respectively.
    The Feldman--Cousins interval contains
    {FCCI_post_content * 100:.1f}\%
    of the posterior probability.
    """

    print("\n" + "=" * 40 + "\nLATEX REPORT\n" + "=" * 40)
    print(latex_paragraph)
    (output_base / "report.tex").write_text(latex_paragraph, encoding="utf-8")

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
            b=B_PRIOR, n_sample=n_sample, output_dir=str(out_dir_baga)
        )
        summary_baga = summarise_baga(df_baga, str(out_dir_baga),
                                      ALPHA_PRIOR, s_scale)

        baga_rows.append({
            "n": n_sample,
            "freq_conf": 1.0 - summary_baga["max_bias"],
            "bayes_conf": 1.0 - summary_baga["average_bias"],
            # exactly at lambda_0 = 0, not the first grid point
            "ba_h0": compute_baga(0.0, ALPHA_PRIOR, s_scale, B_PRIOR, n_sample),
        })

    # Table 2: Bias In Favor
    for delta in DELTAS_LIST:
        bif_results[delta] = {}
        for n_sample in N_SAMPLES_LIST:
            out_dir_bif = output_base / f"bif_N{n_sample}_d{delta}"

            df_bif = run_bif_sweep(
                lambda_grid=lambda_grid, alpha=ALPHA_PRIOR, scale=s_scale,
                b=B_PRIOR, n_sample=n_sample, delta=delta,
                output_dir=str(out_dir_bif)
            )
            summary_bif = summarise_bif(df_bif, str(out_dir_bif),
                                        ALPHA_PRIOR, s_scale)

            bif_results[delta][n_sample] = {
                "h0": max(compute_bif(0.0, ALPHA_PRIOR, s_scale,
                                      B_PRIOR, n_sample, delta)),
                "avg": summary_bif["average_bias"],
            }

    prior_caption = (
        rf"($\alpha={ALPHA_PRIOR:g}$, "
        rf"$b\sim\text{{gamma}}_{{rate}}({alpha_b:.2f},{beta_b:.2f})$)"
    )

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
        rf"for several values of $n$ in Example 3.5 {prior_caption}.}}",
        rf"\label{{tab:bias_against_vb_{label_tag}}}",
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
        rf"$\delta$ in Example 3.5 {prior_caption}.}}",
        rf"\label{{tab:bias_in_favor_split_vb_{label_tag}}}",
        r"\end{table}",
    ])
    print("\n" + latex_bif)

    (output_base / "bias_against.tex").write_text(latex_baga, encoding="utf-8")
    (output_base / "bias_in_favor.tex").write_text(latex_bif, encoding="utf-8")
    print(f"\nLaTeX tables saved to {output_base}")
