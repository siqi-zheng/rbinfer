"""Example 3.7: pre-data bias for cumulative RB from both experiments.

Requires numpy, scipy, pandas and rbinfer.priors.  The existing
rbinfer.bias.compute_baga/compute_bif are single-experiment routines and
cannot be used directly for this joint sampling model.
"""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom
from scipy.special import roots_laguerre
from rbinfer.priors import elicit_exp_rate, elicit_gamma_prior

TARGET_BELIEFS = [0.75, 0.80, 0.90, 0.95, 0.99]
UPPER_BOUNDS = [2.5, 5.0, 7.5, 10.0, 15.0, 20.0]
N1, N2 = 1.0, 4.0
B1 = (2.88, 2.75, 3.01, 0.95)
B2 = (12.3/4, (12.3-0.6)/4, (12.3+0.6)/4, 0.95)
DELTAS = [1.0, 2.0, 3.0]
LAMBDA_NULL = 0.0
TAIL_TOL = 1e-10
QUAD_ORDER = 96
OUTPUT_DIR = Path(__file__).resolve().parent / 'output' / 'example3.7' / 'full_data_bias'


def count_grid(n, shape_b, scale_b, lambda_max):
    """Union-bound truncation for Poisson(n*lambda)+NB(shape_b,p)."""
    p = 1.0 / (1.0 + n*scale_b)
    q = TAIL_TOL/4
    k = int(np.ceil(poisson.ppf(1-q, n*lambda_max) + nbinom.ppf(1-q, shape_b, p)))
    return np.arange(k+1)


def count_pmf(lam, n, shape_b, scale_b, counts):
    """Integrated m_i(t|lambda) = Poisson(n*lambda) * NB(shape_b,p)."""
    bg = nbinom.pmf(counts, shape_b, 1/(1+n*scale_b))
    sig = poisson.pmf(counts, n*lam)
    return np.convolve(sig, bg)[:len(counts)]


def compute_full_bias(beta, bg1, bg2, deltas=DELTAS, quad_order=QUAD_ORDER):
    """Joint prior predictive via Gauss-Laguerre integration.

    With z=beta*lambda, m(t1,t2)=int_0^inf exp(-z)
    m1(t1|z/beta)*m2(t2|z/beta) dz.
    """
    a1, s1 = bg1
    a2, s2 = bg2
    nodes, weights = roots_laguerre(quad_order)
    # Use a sufficiently long grid for the null and all point alternatives.
    # Quadrature predictive mass is checked separately below.
    max_lam = max(deltas)
    t1 = count_grid(N1, a1, s1, max_lam)
    t2 = count_grid(N2, a2, s2, max_lam)
    f10 = count_pmf(0, N1, a1, s1, t1)
    f20 = count_pmf(0, N2, a2, s2, t2)
    f0 = np.outer(f10, f20)

    predictive = np.zeros_like(f0)
    for z, w in zip(nodes, weights):
        lam = z/beta
        p1 = count_pmf(lam, N1, a1, s1, t1)
        p2 = count_pmf(lam, N2, a2, s2, t2)
        predictive += w*np.outer(p1, p2)

    # Because the prior can be diffuse, high-lambda predictive counts may
    # exceed the truncated grid. This is not an error for bias evaluation:
    # sampling probabilities at null and delta are concentrated on this grid.
    # However, the quadrature approximation must converge on that grid.
    against = f0 <= predictive
    favor = f0 >= predictive
    ba = float(f0[against].sum())
    bif = {}
    for d in deltas:
        alternatives = {}
        for side, lam in (("plus", LAMBDA_NULL + d),
                          ("minus", LAMBDA_NULL - d)):
            if lam < 0:
                alternatives[side] = np.nan  # outside lambda >= 0
                continue
            f_alt = np.outer(count_pmf(lam, N1, a1, s1, t1),
                             count_pmf(lam, N2, a2, s2, t2))
            alternatives[side] = float(f_alt[favor].sum())
        valid = [v for v in alternatives.values() if np.isfinite(v)]
        bif[d] = {**alternatives, "max": max(valid)}
    return ba, bif, float(predictive.sum()), (len(t1), len(t2))


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    a1, rate1 = elicit_gamma_prior(*B1)
    a2, rate2 = elicit_gamma_prior(*B2)
    bg1, bg2 = (a1, 1/rate1), (a2, 1/rate2)
    rows = []
    for belief, upper in product(TARGET_BELIEFS, UPPER_BOUNDS):
        beta = elicit_exp_rate(0, upper, belief)
        ba, bif, captured, grid = compute_full_bias(beta, bg1, bg2)
        row = dict(target_belief=belief, upper_bound=upper, beta_lambda_rate=beta,
                   bias_against_overall=ba,
                   **{f'bias_in_favor_overall_delta_{int(d)}':bif[d]['max'] for d in DELTAS},
                   **{f'bif_plus_delta_{int(d)}':bif[d]['plus'] for d in DELTAS},
                   **{f'bif_minus_delta_{int(d)}':bif[d]['minus'] for d in DELTAS},
                   predictive_mass_on_grid=captured)
        rows.append(row)
        print(f'p={belief:.2f} U={upper:4g} beta={beta:.5f} '
              f'BA12={ba:.6f} BIF12(max)={[round(bif[d]["max"], 6) for d in DELTAS]} '
              f'grid={grid} prior_predictive_mass_on_grid={captured:.5f}')
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR/'full_data_bias.csv', index=False, float_format='%.10g')
    tex = make_bias_table(df)

    tex_path = OUTPUT_DIR / 'full_data_bias.tex'
    tex_path.write_text(tex, encoding='utf-8')

    print('\n' + tex)
    print(f'Saved LaTeX table to: {tex_path}')

    return df


def make_bias_table(df):
    """Generate a belief-grouped LaTeX bias table."""

    label = "tab:full_data_bias"
    caption = (
        "Pre-data bias against and bias in favor for the cumulative "
        "relative belief ratio based on both experiments. "
        "The initial exponential prior assigns probability "
        r"\textit{Belief} to $(0,\mathrm{UL}_{\mathrm{init}})$. "
        r"The bias against is evaluated at $H_0:\lambda=0$, "
        "while the bias in favor is evaluated at the alternatives "
        r"$\lambda=\delta$, for $\delta=1,2,3$."
    )

    columns = [
        ("upper_bound", 1),
        ("bias_against_overall", 3),
        ("bias_in_favor_overall_delta_1", 3),
        ("bias_in_favor_overall_delta_2", 3),
        ("bias_in_favor_overall_delta_3", 3),
    ]

    header = (
        r"$\mathbf{UL}_{\mathrm{init}}$ & "
        r"$\mathbf{BA}(0)$ & "
        r"$\mathbf{BIF}(1)$ & "
        r"$\mathbf{BIF}(2)$ & "
        r"$\mathbf{BIF}(3)$"
    )

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{ccccc}",
        r"\toprule",
    ]

    beliefs = sorted(df["target_belief"].unique())

    for i, belief in enumerate(beliefs):
        if i > 0:
            lines.append(r"\midrule")

        lines.extend([
            rf"\multicolumn{{5}}{{l}}{{\textit{{Belief $= {belief:.2f}$}}}} \\",
            r"\midrule",
            header + r" \\",
            r"\midrule",
        ])

        group = df[
            np.isclose(df["target_belief"], belief)
        ].sort_values("upper_bound")

        for _, row in group.iterrows():
            values = [
                f"{row[key]:.{digits}f}"
                if pd.notna(row[key]) else "--"
                for key, digits in columns
            ]
            lines.append(" & ".join(values) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ])

    return "\n".join(lines) + "\n"

if __name__ == '__main__':
    run()
