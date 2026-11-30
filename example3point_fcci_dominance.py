"""
Example: same nominal confidence, but the Feldman-Cousins interval (FCCI) is
LONGER and has LOWER conditional coverage at the true lambda than the
relative-belief plausible interval.

Model:  T | lambda ~ Poisson(n * (lambda + b)),  lambda ~ Exponential,
        prior elicited as in Example 3.1: P(lambda < 10) = 0.95.

Both intervals are run at the same nominal confidence

    gamma* = 1 - max_{lambda0} BiasAgainst(lambda0)
           = inf_{lambda0} P(lambda0 in C_RB(T) | lambda0),

i.e. the frequentist confidence of the plausible interval (the level
1 - baga_val at which example3point1.py runs FCCI).

FCCI is computed in R with the fcci package (example3point_fcci_table.R).
RB quantities are computed exactly (closed-form prior predictive for the
Exponential prior) by rbfc_core.py.

Outputs per scenario (output/example3.x/<tag>/):
    prior_predictive.pdf, posterior_rb.pdf, operating_characteristics.pdf,
    report.tex, bias_against.tex, bias_in_favor.tex
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import integrate
from scipy.stats import gamma, poisson

from rbfc_core import (elicit_exp_rate, log_marginal, log_rb, log_pois,
                       rb_plausible_interval, rb_table, fc_table)
import example3point2_core as ex32

# ==========================================
# 1. SCENARIO CONFIGURATION
# ==========================================
N_SAMPLE = 1                 # sample size (integrated luminosity)
B_BG_NOMINAL = 10.0          # background per unit
SCENARIOS = [1.4, 1.9]       # true signal lambda for each report
DELTA = 2                    # practical significance for bias in favor

B_BOUND_FOR_PRIOR = 10       # P(lambda < 10) = 0.95
ALPHA_PRIOR = 1.0            # Exponential signal prior

N_SAMPLES_LIST = [1, 5, 10, 25, 50, 100]
DELTAS_LIST = [1, 2, 3]

# Example 3.2-style tables (exact prior-predictive coverage of FCCI)
MAKE_3POINT2_TABLES = True
EXAMPLE_32_LABEL = "3.x"     # example number used in the 3.2-style captions
TAIL_PROB_32 = 1e-4          # t_max covers 1 - TAIL_PROB_32 of the prior predictive

# If Rscript is not found, fall back to the Python FC implementation in
# rbfc_core.py (validated against Feldman & Cousins 1998, Table IV).
ALLOW_PYTHON_FC_FALLBACK = True

SCRIPT_DIR = Path(__file__).resolve().parent
R_SCRIPT = SCRIPT_DIR / "example3point_fcci_table.R"


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def find_rscript():
    """Rscript on PATH, Windows registry, or default install folders."""
    on_path = shutil.which("Rscript")
    if on_path:
        return on_path
    try:
        import winreg
        for hive, key_path in [
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\R-core\R"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\R-core\R"),
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\R-core\R"),
        ]:
            try:
                with winreg.OpenKey(hive, key_path) as key:
                    install_path, _ = winreg.QueryValueEx(key, "InstallPath")
                    rs = os.path.join(install_path, "bin", "Rscript.exe")
                    if os.path.isfile(rs):
                        return rs
            except OSError:
                continue
    except ImportError:
        pass
    candidates = []
    for base in [r"C:\Program Files\R", r"C:\Program Files (x86)\R",
                 os.path.expandvars(r"%LOCALAPPDATA%\Programs\R")]:
        if os.path.isdir(base):
            for v in os.listdir(base):
                rs = os.path.join(base, v, "bin", "Rscript.exe")
                if os.path.isfile(rs):
                    candidates.append(rs)
    if candidates:
        return sorted(candidates)[-1]
    raise FileNotFoundError("Rscript not found. Install R or add it to PATH.")


def FC_table_R(B_total, cl, t_max, out_csv):
    """FCCI limits (total-signal units) for t = 0..t_max via fcci::confint_pois.
    Re-uses out_csv if it already holds enough rows at the same level."""
    out_csv = Path(out_csv)
    meta = out_csv.with_suffix(".conf")
    if out_csv.is_file() and meta.is_file():
        old = pd.read_csv(out_csv)
        if len(old) >= t_max + 1 and abs(float(meta.read_text()) - cl) < 1e-12:
            print(f"   using cached {out_csv.name}")
            return old["lower"].to_numpy(float)[:t_max + 1], old["upper"].to_numpy(float)[:t_max + 1]
    lo, hi = _FC_table_compute(B_total, cl, t_max, out_csv)
    meta.write_text(repr(float(cl)))
    return lo, hi


def _FC_table_compute(B_total, cl, t_max, out_csv):
    try:
        rscript = find_rscript()
    except FileNotFoundError:
        if not ALLOW_PYTHON_FC_FALLBACK:
            raise
        print("!! Rscript not found: using the Python FC implementation instead.")
        mu_max = t_max + 10 * np.sqrt(t_max + 1) + 20
        lo, hi, _, _ = fc_table(t_max, B_total, cl, mu_max, max(0.005, mu_max / 20000))
        pd.DataFrame(dict(t=np.arange(t_max + 1), lower=lo, upper=hi)).to_csv(out_csv, index=False)
        return lo, hi

    cmd = [rscript, "--vanilla", str(R_SCRIPT), repr(float(B_total)),
           repr(float(cl)), str(int(t_max)), str(out_csv)]
    res = subprocess.run(cmd, cwd=str(SCRIPT_DIR), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Rscript failed\n{cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    df = pd.read_csv(out_csv)
    return df["lower"].to_numpy(float), df["upper"].to_numpy(float)


def rb_ratio(lam, t, n, b, scale):
    return np.exp(log_rb(np.asarray(lam, float), t, ALPHA_PRIOR, scale, b, n))


def posterior_content(lo, hi, t, n, b, scale):
    lm = log_marginal(t, ALPHA_PRIOR, scale, b, n)
    f = lambda l: np.exp(log_pois(t, n * (l + b)) - lm) * gamma.pdf(l, ALPHA_PRIOR, scale=scale)
    mode = max(0.0, t / n - b)
    val, _ = integrate.quad(f, lo, hi, points=[mode] if lo < mode < hi else None, limit=400)
    return val


class Operating:
    """Frequentist properties of the plausible interval (and optionally FCCI)
    for one (n, b), evaluated over the lambda_0 grid of Example 3.1."""

    def __init__(self, n, b, scale, lambda_grid):
        self.n, self.b, self.scale, self.grid = n, b, scale, lambda_grid
        w = gamma.pdf(lambda_grid, a=ALPHA_PRIOR, scale=scale)
        self.w = w / w.sum()
        self.t_max = int(poisson.ppf(1 - 1e-10, n * (lambda_grid[-1] + 3 + b))) + 2
        self.t = np.arange(self.t_max + 1)
        self.rb_lo, self.rb_hi = rb_table(self.t_max, ALPHA_PRIOR, scale, b, n)
        self.rb_cov = np.array([self.coverage(l, self.rb_lo, self.rb_hi) for l in lambda_grid])
        self.freq_conf = self.rb_cov.min()            # 1 - max bias against
        self.bayes_conf = np.dot(self.w, self.rb_cov) # 1 - average bias against
        self.ba_h0 = 1 - self.coverage(0.0, self.rb_lo, self.rb_hi)

    def pmf(self, lam):
        return poisson.pmf(self.t, self.n * (lam + self.b))

    def coverage(self, lam, lo, hi):
        return float(np.dot(self.pmf(lam), (lo <= lam) & (lam <= hi)))

    def elen(self, lam, lo, hi):
        return float(np.dot(self.pmf(lam), hi - lo))

    def bif(self, lam0, delta):
        """max_{lam = lam0 +- delta, lam >= 0} P(RB(lam0 | T) > 1 | lam)."""
        ins = (self.rb_lo <= lam0) & (lam0 <= self.rb_hi)
        return max(float(np.dot(self.pmf(l), ins)) for l in (lam0 - delta, lam0 + delta) if l >= 0)

    def bif_avg(self, delta):
        return float(np.dot(self.w, [self.bif(l0, delta) for l0 in self.grid]))


def check_prior_data_conflict_exact(t_obs, n, b, scale, t_max):
    m = np.exp([log_marginal(t, ALPHA_PRIOR, scale, b, n) for t in range(t_max + 1)])
    cdf = np.cumsum(m)
    p_le = cdf[t_obs]
    pval = min(p_le, 1 - p_le + m[t_obs])
    qL, qU = np.searchsorted(cdf, 0.025), np.searchsorted(cdf, 0.975)
    return pval, qL <= t_obs <= qU, qL, qU, m


def plot_prior_predictive(t_obs, m, qL, qU):
    t = np.arange(m.size)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.step(t, m, where="mid", color="black", lw=1.5, label="Prior Predictive Distribution")
    left = t_obs < np.searchsorted(np.cumsum(m), 0.5)
    mask = t <= t_obs if left else t >= t_obs
    ax.fill_between(t[mask], 0, m[mask], step="mid", alpha=0.4,
                    color="tab:blue" if left else "tab:red",
                    label=rf"Tail ($T \leq {t_obs}$)" if left else rf"Tail ($T \geq {t_obs}$)")
    ax.axvline(t_obs, color="k", ls="--", lw=2, label=rf"Observed $t_{{obs}}={t_obs}$")
    ax.axvline(qL, color="gray", ls=":", alpha=0.6, label="95% Central Region interval")
    ax.axvline(qU, color="gray", ls=":", alpha=0.6)
    ax.set_xlim(0, np.searchsorted(np.cumsum(m), 0.999))
    ax.set_title(f"Prior Predictive Check\nTail Prob: {m[mask].sum():.4f}", fontsize=14)
    ax.set_xlabel("Count"); ax.set_ylabel("Probability"); ax.legend(); ax.grid(alpha=0.2)
    return fig


# ==========================================
# 3. ONE SCENARIO
# ==========================================
def run_scenario(lam_true, scale, lambda_grid, op, fc_lo_all, fc_hi_all, gamma_star, output_base):
    n, b = N_SAMPLE, B_BG_NOMINAL
    output_base.mkdir(parents=True, exist_ok=True)

    # "Typical" data under the true lambda: the median count
    t_obs = int(poisson.median(n * (lam_true + b)))
    print(f"\n=== lambda_true = {lam_true}:  observed T = {t_obs} (median count) ===")

    # Prior predictive check
    pval, in_central, qL, qU, m = check_prior_data_conflict_exact(t_obs, n, b, scale, op.t_max)
    fig = plot_prior_predictive(t_obs, m, qL, qU)
    fig.savefig(output_base / "prior_predictive.pdf", bbox_inches="tight"); plt.close(fig)

    # Biases at H0: lambda = 0
    bias_against = op.ba_h0
    bias_favor = op.bif(0.0, DELTA)

    # Plausible interval, RB curve, posterior
    lam_L, lam_U = rb_plausible_interval(t_obs, ALPHA_PRIOR, scale, b, n)
    rb_at_0 = float(rb_ratio(0.0, t_obs, n, b, scale))
    post_content = posterior_content(lam_L, lam_U, t_obs, n, b, scale)

    # FCCI at the SAME nominal confidence gamma*
    FCCI_LL, FCCI_UL = fc_lo_all[t_obs], fc_hi_all[t_obs]
    FCCI_rb = rb_ratio([FCCI_LL, FCCI_UL], t_obs, n, b, scale)
    FCCI_post = posterior_content(FCCI_LL, FCCI_UL, t_obs, n, b, scale)

    # Conditional (on lambda_true) coverage and expected length
    cov_rb = op.coverage(lam_true, op.rb_lo, op.rb_hi)
    cov_fc = op.coverage(lam_true, fc_lo_all, fc_hi_all)
    el_rb = op.elen(lam_true, op.rb_lo, op.rb_hi)
    el_fc = op.elen(lam_true, fc_lo_all, fc_hi_all)
    L_rb, L_fc = lam_U - lam_L, FCCI_UL - FCCI_LL

    print(f"gamma* = {gamma_star:.4f}")
    print(f"Plausible [{lam_L:.3f}, {lam_U:.3f}]  FCCI [{FCCI_LL:.3f}, {FCCI_UL:.3f}]")
    print(f"Coverage at lambda_true: RB {cov_rb:.3f}  FC {cov_fc:.3f}")
    print(f"Expected length at lambda_true: RB {el_rb:.3f}  FC {el_fc:.3f}")

    # ---------------- Plots -------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif", "font.size": 14, "axes.labelsize": 16, "axes.titlesize": 16,
        "axes.linewidth": 1.2, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True})

    lam_plot = np.linspace(0, 12, 2401)
    prior_dens = gamma.pdf(lam_plot, a=ALPHA_PRIOR, scale=scale)
    rb_vec = rb_ratio(lam_plot, t_obs, n, b, scale)
    post_dens = rb_vec * prior_dens

    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].plot(lam_plot, prior_dens, "--", color="#2ca02c", lw=2, label=r"Signal Prior $\pi(\lambda)$")
    ax[0].plot(lam_plot, post_dens, "-", color="#0033cc", lw=2.5, label=r"Posterior $\pi(\lambda|\bar{x})$")
    ax[0].axvline(lam_true, color="black", ls=":", lw=2, label=r"True $\lambda$")
    ax[0].axvline(lam_L, color="#0033cc", ls="--", alpha=0.6, label="Plausible Limits")
    ax[0].axvline(lam_U, color="#0033cc", ls="--", alpha=0.6)
    ax[0].axvline(FCCI_LL, color="#ff7f0e", ls="-.", alpha=0.8, label="FCCI Limits")
    ax[0].axvline(FCCI_UL, color="#ff7f0e", ls="-.", alpha=0.8)
    ax[0].text(0.95, 0.95, f"N = {n}\n$\\bar{{x}}={t_obs/n:g}$\n$b={b:g}$",
               transform=ax[0].transAxes, ha="right", va="top", fontsize=12,
               bbox=dict(facecolor="white", edgecolor="black", alpha=.8))
    ax[0].set_xlabel(r"Signal Rate $\lambda$"); ax[0].set_ylabel("Probability Density")
    ax[0].set_xlim(0, 8); ax[0].set_ylim(bottom=0)
    ax[0].legend(loc="center right", fontsize=10, facecolor="white", framealpha=1.0, edgecolor="black")
    ax[0].set_box_aspect(1)

    ax[1].plot(lam_plot, rb_vec, "-", color="#cc0000", lw=2.5, label="RB Ratio")
    ax[1].axhline(1.0, color="black", ls=":", lw=1.5, label="Evidence Threshold")
    ax[1].axvline(lam_L, color="#0033cc", ls="--", alpha=0.6, label="Plausible Interval")
    ax[1].axvline(lam_U, color="#0033cc", ls="--", alpha=0.6)
    ax[1].axvline(FCCI_LL, color="#ff7f0e", ls="-.", alpha=0.8, label="FCCI Interval")
    ax[1].axvline(FCCI_UL, color="#ff7f0e", ls="-.", alpha=0.8)
    ax[1].set_xlabel(r"Signal Rate $\lambda$"); ax[1].set_ylabel("RB Ratio"); ax[1].set_xlim(0, 8)
    ax[1].legend(loc="upper right", fontsize=10, facecolor="white", framealpha=1.0, edgecolor="black")
    ax[1].set_box_aspect(1)
    plt.tight_layout(); fig.savefig(output_base / "posterior_rb.pdf", bbox_inches="tight"); plt.close(fig)

    # Coverage and expected length as functions of lambda (same nominal level)
    lam_oc = np.linspace(0, 8, 801)
    cov_rb_c = [op.coverage(l, op.rb_lo, op.rb_hi) for l in lam_oc]
    cov_fc_c = [op.coverage(l, fc_lo_all, fc_hi_all) for l in lam_oc]
    el_rb_c = [op.elen(l, op.rb_lo, op.rb_hi) for l in lam_oc]
    el_fc_c = [op.elen(l, fc_lo_all, fc_hi_all) for l in lam_oc]
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].plot(lam_oc, cov_rb_c, "-", color="#0033cc", lw=2, label="Plausible interval")
    ax[0].plot(lam_oc, cov_fc_c, "-.", color="#ff7f0e", lw=2, label="FCCI")
    ax[0].axhline(gamma_star, color="black", ls=":", lw=1.5, label=rf"Nominal $\gamma^*={gamma_star:.3f}$")
    ax[0].axvline(lam_true, color="gray", ls="--", lw=1.5, label=r"True $\lambda$")
    ax[0].set_xlabel(r"$\lambda$"); ax[0].set_ylabel(r"Coverage $P_\lambda(\lambda\in C(T))$")
    ax[0].legend(loc="lower right", fontsize=10, facecolor="white", framealpha=1.0, edgecolor="black")
    ax[0].set_box_aspect(1)
    ax[1].plot(lam_oc, el_rb_c, "-", color="#0033cc", lw=2, label="Plausible interval")
    ax[1].plot(lam_oc, el_fc_c, "-.", color="#ff7f0e", lw=2, label="FCCI")
    ax[1].axvline(lam_true, color="gray", ls="--", lw=1.5, label=r"True $\lambda$")
    ax[1].set_xlabel(r"$\lambda$"); ax[1].set_ylabel(r"Expected length $E_\lambda|C(T)|$")
    ax[1].legend(loc="upper left", fontsize=10, facecolor="white", framealpha=1.0, edgecolor="black")
    ax[1].set_box_aspect(1)
    plt.tight_layout(); fig.savefig(output_base / "operating_characteristics.pdf", bbox_inches="tight"); plt.close(fig)

    # ---------------- Report ------------------------------------------------
    evidence_str = "favoring" if rb_at_0 > 1 else "against"
    conflict_str = "no significant conflict" if in_central else "potential conflict"
    zero_sentence = ""
    if (lam_L == 0) != (FCCI_LL == 0):
        zero_sentence = (
            "The two intervals also disagree about $H_0:\\lambda=0$: the "
            + ("plausible interval contains $0$ while the Feldman--Cousins interval excludes it."
               if lam_L == 0 else
               "Feldman--Cousins interval contains $0$ while the plausible interval excludes it."))

    latex_paragraph = rf"""
    \textbf{{Results Analysis:}}
    The experiment analyzed an experiment with sample size
    $N={n:.0f}$ and background $b={b:g}$, with true signal
    $\lambda_{{\mathrm{{true}}}}={lam_true:g}$.
    We observe $T(x)={t_obs}$ events, the median count under
    $\lambda_{{\mathrm{{true}}}}$, so $\bar{{x}}={t_obs/n:g}$.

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
    at the same nominal confidence level {100*gamma_star:.1f}\%
    is $\lambda\in[{FCCI_LL:.3f},{FCCI_UL:.3f}]$.
    The relative belief ratios at its lower and upper endpoints
    are $RB({FCCI_LL:.3f})={FCCI_rb[0]:.3f}$
    and $RB({FCCI_UL:.3f})={FCCI_rb[1]:.3f}$,
    respectively.
    The Feldman--Cousins interval contains
    {FCCI_post*100:.1f}\%
    of the posterior probability.
    {zero_sentence}

    \textbf{{Same nominal confidence, different conditional behaviour.}}
    Both intervals have the same nominal confidence
    $\gamma^*={gamma_star:.3f}$, the frequentist confidence
    $1-\max_{{\lambda_0}}\mathrm{{Bias}}_A(\lambda_0)$ of the plausible
    interval, at which the Feldman--Cousins interval was constructed.
    For the observed count the Feldman--Cousins interval has length
    {L_fc:.3f}, against {L_rb:.3f} for the plausible interval
    ({100*(L_fc/L_rb-1):+.1f}\%).
    Conditional on the true value $\lambda={lam_true:g}$, the
    Feldman--Cousins interval has expected length
    $E_{{\lambda}}|C_{{FC}}(T)|={el_fc:.3f}$ against
    $E_{{\lambda}}|C_{{RB}}(T)|={el_rb:.3f}$ ({100*(el_fc/el_rb-1):+.1f}\%),
    yet it covers $\lambda={lam_true:g}$ with probability only
    {cov_fc:.3f}, against {cov_rb:.3f} for the plausible interval,
    a shortfall of {100*(cov_rb-cov_fc):.1f} percentage points.
    At this value of $\lambda$ the plausible interval is better on both
    counts: it is shorter on average and it covers the true value
    more often.

    \textbf{{Conclusion.}}
    Matching the nominal confidence does not make the two procedures
    equivalent. The Feldman--Cousins interval can be quite different
    from the relative belief plausible interval: here it is longer
    and has lower coverage of the true $\lambda$, so the plausible
    interval does better on both criteria.
    """
    print("\n" + "=" * 40 + "\nLATEX REPORT\n" + "=" * 40)
    print(latex_paragraph)
    (output_base / "report.tex").write_text(latex_paragraph, encoding="utf-8")
    return dict(lam_true=lam_true, t_obs=t_obs, cov_rb=cov_rb, cov_fc=cov_fc,
                el_rb=el_rb, el_fc=el_fc, L_rb=L_rb, L_fc=L_fc)


def make_tables(scale, lambda_grid, output_base, ops):
    tag = f"alpha{ALPHA_PRIOR:g}_b{B_BG_NOMINAL:g}"
    label_tag = tag.replace(".", "p")
    prior_caption = rf"($\alpha={ALPHA_PRIOR:g}$, $b={B_BG_NOMINAL:g}$)"

    baga_rows, bif_results = [], {d: {} for d in DELTAS_LIST}
    for n_sample in N_SAMPLES_LIST:
        if n_sample not in ops:
            ops[n_sample] = Operating(n_sample, B_BG_NOMINAL, scale, lambda_grid)
        op = ops[n_sample]
        baga_rows.append(dict(n=n_sample, freq_conf=op.freq_conf,
                              bayes_conf=op.bayes_conf, ba_h0=op.ba_h0))
        for d in DELTAS_LIST:
            bif_results[d][n_sample] = dict(h0=op.bif(0.0, d), avg=op.bif_avg(d))

    lines = [r"\begin{table}[t]", r"\centering", r"\begin{tabular}{lccc}", r"\toprule",
             r"$n$ & Frequentist Conf. & Bayesian Conf. & $H_0:\lambda=0$ \\", r"\midrule"]
    for r in baga_rows:
        lines.append(f'{r["n"]} & {r["freq_conf"]:.3f} & {r["bayes_conf"]:.3f} & {r["ba_h0"]:.3f} \\\\')
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Frequentist confidence and Bayesian confidence "
              r"for the plausible interval, and bias against for $H_0$, "
              rf"for several values of $n$ {prior_caption}.}}",
              rf"\label{{tab:bias_against_{label_tag}}}", r"\end{table}"]
    latex_baga = "\n".join(lines)

    blocks = []
    for d in DELTAS_LIST:
        block = [r"\begin{tabular}{lcc}", rf"\multicolumn{{3}}{{c}}{{$\delta={d}$}} \\",
                 r"\midrule", r"$n$ & $H_0$ & Bif \\", r"\midrule"]
        for n_sample in N_SAMPLES_LIST:
            r = bif_results[d][n_sample]
            block.append(f'{n_sample} & {r["h0"]:.3f} & {r["avg"]:.3f} \\\\')
        block += [r"\bottomrule", r"\end{tabular}"]
        blocks.append("\n".join(block))
    latex_bif = "\n".join([
        r"\begin{table}[t]", r"\centering", "\n\\hspace{.5cm}\n".join(blocks),
        r"\caption{Bias in favor for $H_0$ and the plausible "
        r"interval (Bif) for several values of $n$ and "
        rf"$\delta$ {prior_caption}.}}",
        rf"\label{{tab:bias_in_favor_split_{label_tag}}}", r"\end{table}"])

    print("\n" + latex_baga + "\n\n" + latex_bif)
    (output_base / "bias_against.tex").write_text(latex_baga, encoding="utf-8")
    (output_base / "bias_in_favor.tex").write_text(latex_bif, encoding="utf-8")


# ==========================================
# 4. EXECUTION FLOW
# ==========================================
if __name__ == "__main__":
    print("--- 1. Elicitation ---")
    beta_elicited = elicit_exp_rate(0, B_BOUND_FOR_PRIOR, 0.95)
    s_scale = 1.0 / beta_elicited
    print(f"Signal Prior: Gamma(1, {beta_elicited:.4f})")

    # lambda_0 grid exactly as in example3point1.py
    GRID_STEP = 0.1
    low = max(1e-10, gamma.ppf(0.0001, a=ALPHA_PRIOR, scale=s_scale))
    high = gamma.ppf(0.9999, a=ALPHA_PRIOR, scale=s_scale)
    lambda_grid = np.append(np.arange(low, high, GRID_STEP), high)

    root = SCRIPT_DIR / "output" / "example3.x" / f"n{N_SAMPLE}_b{B_BG_NOMINAL:g}"
    fc_dir = root / "fc_intervals"
    fc_dir.mkdir(parents=True, exist_ok=True)
    n_list = sorted(set(N_SAMPLES_LIST) | {N_SAMPLE})

    print("\n--- 2. Nominal confidence of the plausible interval, every n ---")
    ops = {n: Operating(n, B_BG_NOMINAL, s_scale, lambda_grid) for n in n_list}
    for n in n_list:
        print(f"   n={n}: gamma* = 1 - max bias against = {ops[n].freq_conf:.4f}")

    print("\n--- 3. FCCI tables at gamma*(n) (R / fcci) ---")
    fc = {}
    for n in (n_list if MAKE_3POINT2_TABLES else [N_SAMPLE]):
        lo, hi = FC_table_R(n * B_BG_NOMINAL, ops[n].freq_conf, ops[n].t_max,
                            fc_dir / f"fcci_n{n}_b{B_BG_NOMINAL:g}.csv")
        fc[n] = (lo / n, hi / n)
        print(f"   n={n}: FCCI table t = 0..{ops[n].t_max} done")

    op = ops[N_SAMPLE]
    gamma_star = op.freq_conf
    fc_lo, fc_hi = fc[N_SAMPLE]

    # --- Example 3.2 tables (independent of lambda_true) --------------------
    tex32 = {}
    if MAKE_3POINT2_TABLES:
        print("\n--- 4. Example 3.2 tables: exact prior-predictive coverage ---")
        rows = []
        for n in N_SAMPLES_LIST:
            t_max = min(ex32.find_t_max(ALPHA_PRIOR, s_scale, B_BG_NOMINAL, n, TAIL_PROB_32),
                        ops[n].t_max)
            pmf = ex32.prior_predictive_pmf(t_max, ALPHA_PRIOR, s_scale, B_BG_NOMINAL, n)
            lo, hi = fc[n][0][:t_max + 1], fc[n][1][:t_max + 1]
            df = ex32.exact_coverage(ALPHA_PRIOR, s_scale, B_BG_NOMINAL, n,
                                     np.array(DELTAS_LIST, float), lo, hi, pmf)
            df["n_sample"] = n
            df["conf_level"] = ops[n].freq_conf
            diag = ex32.exact_rb_diagnostics(
                lambda lams, t, n=n: rb_ratio(lams, t, n, B_BG_NOMINAL, s_scale), lo, hi, pmf)
            for k, v in diag.items():
                df[k] = v
            rows.append(df)
            print(df.round(4).to_string(index=False))
        df_32 = pd.concat(rows, ignore_index=True)
        df_32.to_csv(root / "exact_summary_3point2.csv", index=False)
        tex32 = ex32.tables_3point2(
            df_32, EXAMPLE_32_LABEL, f"Known background $b={B_BG_NOMINAL:g}$.",
            f"alpha{ALPHA_PRIOR:g}_b{B_BG_NOMINAL:g}".replace(".", "p"))

    print("\n--- 5. Reports ---")
    summary = []
    for lam_true in SCENARIOS:
        out = root / f"lambda{lam_true:g}".replace(".", "p")
        summary.append(run_scenario(lam_true, s_scale, lambda_grid, op,
                                    fc_lo, fc_hi, gamma_star, out))
        make_tables(s_scale, lambda_grid, out, ops)
        for name, tex in tex32.items():
            (out / name).write_text(tex, encoding="utf-8")

    print("\n--- Summary (same nominal confidence %.3f) ---" % gamma_star)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(f"\nOutputs saved to {root}")
