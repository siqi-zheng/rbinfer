"""
sequential_sweep.py
===================
Loops over a grid of (belief, upper_limit) for the initial Exp prior on lambda
and runs the two-round sequential RB analysis for each combination.

Produces two LaTeX tables:

  Table 1  (tab:seq_belief_ul)
  Columns: Belief | UL_init | UL_1 | Strength_1 | UL_2 | Strength_2 |
           RB(lambda_0) | Strength of Null
  Rows indexed by (belief, upper_limit_initial).
  Grouped by belief with horizontal rules between groups.

  Table 2  (tab:seq_ul_sensitivity)
  Columns: UL_init | UL_1 | Strength_1 | UL_2 | Strength_2 |
           RB(lambda_0) | Strength of Null
  One sub-block per belief level, separated by rules.

Usage
-----
    from sequential_sweep import run_and_save
    rows = run_and_save(
        beliefs      = [0.50, 0.75, 0.90, 0.95, 0.99],
        upper_limits = [2.0, 5.0, 10.0, 20.0],
    )

    # or run directly
    python sequential_sweep.py
"""

import numpy as np
import csv
from pathlib import Path
from scipy.special import logsumexp
from itertools import product, groupby

from example_karman_sequential_rb import (
    rb_plausible_interval_variable_b_with_extras,
    rb_plausible_interval_variable_b_sequential,
    strength_at_a_point_variable_b_sequential,
)
from utils import elicit_exp_rate, elicit_gamma_prior


# ══════════════════════════════════════════════════════════════════════════════
# USER-EDITABLE PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════

BELIEFS      = [0.75, 0.8, 0.90, 0.95, 0.99]   # target_prob for Exp prior
UPPER_LIMITS = [5.0, 10.0, 15.0, 20.0]            # x_upper for Exp prior on lambda

# Round 1 data
T1, N1 = 0, 1.0

# Round 1 background prior  b ~ Gamma
B1_MODE, B1_LOWER, B1_UPPER, B1_PROB = 2.88, 2.88 - 0.13, 2.88 + 0.13, 0.95

# Round 2 data
T2, N2 = 11, 4.0

# Round 2 background prior  b ~ Gamma
B2_MODE, B2_LOWER, B2_UPPER, B2_PROB = 12.3/4, 12.3/4 - 0.6/4, 12.3/4 + 0.6/4, 0.95

LAMBDA_NULL = 0.0     # lambda_0 for H_0
N_GRID      = 5_000


# ══════════════════════════════════════════════════════════════════════════════
# FIXED background priors (elicited once)
# ══════════════════════════════════════════════════════════════════════════════

def _elicit_backgrounds():
    alpha_b1, rate_b1 = elicit_gamma_prior(
        B1_MODE, B1_LOWER, B1_UPPER, target_prob=B1_PROB
    )
    alpha_b2, rate_b2 = elicit_gamma_prior(
        B2_MODE, B2_LOWER, B2_UPPER, target_prob=B2_PROB
    )
    return (alpha_b1, 1.0 / rate_b1), (alpha_b2, 1.0 / rate_b2)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _fmt(x, digits=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{digits}f}"


def _latex_header(caption, label):
    return (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
    )


def _latex_footer():
    return "\\end{table}\n"


# ══════════════════════════════════════════════════════════════════════════════
# SWEEP
# ══════════════════════════════════════════════════════════════════════════════

def run_sweep(beliefs=BELIEFS, upper_limits=UPPER_LIMITS):
    """
    Run the full (belief x upper_limit) grid sweep.

    For each pair:
      1. Elicit Exp(beta) prior on lambda via elicit_exp_rate.
      2. Round 1 (T1, N1) with elicited lambda prior + fixed b prior.
      3. Round 2 (T2, N2) using exact Round-1 posterior for lambda.
      4. Strength at lambda_null after Round 2.

    Returns list of dicts with keys:
        belief, upper_limit,
        ul_r1, strength_r1,
        ul_r2, strength_r2,
        rb_null, strength_null
    """
    (alpha_b1, scale_b1), (alpha_b2, scale_b2) = _elicit_backgrounds()

    rows = []
    for belief, ul in product(beliefs, upper_limits):

        # elicit Exp prior for lambda
        try:
            exp_rate = elicit_exp_rate(x_lower=0.0, x_upper=ul, target_prob=belief)
        except ValueError as e:
            print(f"  [skip] belief={belief}, UL={ul}: {e}")
            continue

        scale_lam = 1.0 / exp_rate      # Exp(beta) = Gamma(alpha=1, scale=1/beta)

        # Round 1
        r1 = rb_plausible_interval_variable_b_with_extras(
            T1,
            alpha_lam=1.0, scale_lam=scale_lam,
            alpha_b=alpha_b1, scale_b=scale_b1,
            n_sample=N1,
            n_grid=N_GRID,
        )
        ul_r1       = r1["interval"][1]
        strength_r1 = r1["strength"]

        # Round 2
        r2 = rb_plausible_interval_variable_b_sequential(
            T2,
            alpha_b2=alpha_b2, scale_b2=scale_b2,
            n_sample2=N2,
            round1_result=r1,
            n_grid=N_GRID,
        )
        # Cumulative RB relative to the original prior
        grid = r2["lambda_grid"]

        if not np.array_equal(grid, r1["lambda_grid"]):
            raise ValueError("Round 1 and Round 2 grids must be identical")

        rb_overall = r1["rb_ratio"] * r2["rb_ratio"]

        # Final posterior probabilities
        log_post = (
            r2["log_integrated_lik"]
            + r2["log_prior_lam"]
        )
        post_probs = np.exp(log_post - logsumexp(log_post))

        # Overall plausible region
        mask = rb_overall > 1.0

        ul_overall = (
            float(grid[np.flatnonzero(mask)[-1]])
            if np.any(mask) else np.nan
        )

        content_overall = float(post_probs[mask].sum())

        # Overall evidence at lambda = 0
        rb_null_overall = float(np.interp(LAMBDA_NULL, grid, rb_overall))

        # Overall strength at lambda = 0
        strength_null_overall = float(
            post_probs[rb_overall < rb_null_overall].sum()
        )
        ul_r2       = r2["interval"][1]
        strength_r2 = r2["strength"]

        # Strength at lambda_null after Round 2
        s_null = strength_at_a_point_variable_b_sequential(
            T2,
            alpha_b=alpha_b2, scale_b=scale_b2,
            n_sample=N2,
            round_result=r1,
            lambda_null=LAMBDA_NULL,
            n_grid=N_GRID,
        )
        rb_null       = s_null.get("rb_ratio", None)
        strength_null = s_null.get("strength", None)
        if rb_null is not None and not np.isclose(rb_null, np.interp(LAMBDA_NULL, grid, r2["rb_ratio"]), rtol=1e-7):
            raise ValueError("Incremental RB null inconsistency")

        rows.append(dict(
            belief=belief, upper_limit=ul,
            ul_r1=ul_r1, strength_r1=strength_r1,
            ul_r2=ul_r2, strength_r2=strength_r2,
            rb_null=rb_null, strength_null=strength_null,
            ul_overall=ul_overall,
            content_overall=content_overall,
            rb_null_overall=rb_null_overall,
            strength_null_overall=strength_null_overall,
        ))
        print(
            f"belief={belief:.2f}, U={ul:5.1f} | "
            f"R1: UL={_fmt(ul_r1,2)}, content={_fmt(strength_r1,3)} | "
            f"R2 incremental: UL={_fmt(ul_r2,2)}, content={_fmt(strength_r2,3)}, "
            f"RB0={_fmt(rb_null,3)}, Str0={_fmt(strength_null,3)} | "
            f"Overall: UL={_fmt(ul_overall,2)}, content={_fmt(content_overall,3)}, "
            f"RB0={_fmt(rb_null_overall,3)}, Str0={_fmt(strength_null_overall,3)}"
        )

    return rows


# LaTeX tables: stage-specific and cumulative evidence are kept distinct.

def _make_table(rows, overall=False):
    if overall:
        label = "tab:seq_overall"
        caption = (
            "Cumulative evidence relative to the original prior "
            "after both experiments."
        )
        columns = [
            ("upper_limit", 1),
            ("ul_r1", 2),
            ("strength_r1", 2),
            ("ul_overall", 2),
            ("content_overall", 2),
            ("rb_null_overall", 2),
            ("strength_null_overall", 3),
        ]
    else:
        label = "tab:seq_incremental"
        caption = (
            "Sensitivity analysis of the plausible upper limits "
            "under sequential Bayesian updating. "
            "The second-stage quantities describe incremental evidence."
        )
        columns = [
            ("upper_limit", 1),
            ("ul_r1", 2),
            ("strength_r1", 2),
            ("ul_r2", 2),
            ("strength_r2", 2),
            ("rb_null", 2),
            ("strength_null", 3),
        ]

    # All mathematical expressions must be inside math mode.
    header = (
        r"$\mathbf{UL}_{\mathrm{init}}$ & "
        r"$\mathbf{UL}_{1}$ & "
        r"$\mathbf{Cont}_{1}$ & "
        r"$\mathbf{UL}_{2}$ & "
        r"$\mathbf{Cont}_{2}$ & "
        r"$\mathbf{RB}_{\Lambda}(0\mid x)$ & "
        r"$\mathbf{Str}_{\Lambda}(0\mid x)$"
    )

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{ccccccc}",
        r"\toprule",
    ]

    beliefs = sorted(set(row["belief"] for row in rows))

    for i, belief in enumerate(beliefs):
        if i > 0:
            lines.append(r"\midrule")

        lines.extend([
            rf"\multicolumn{{7}}{{l}}{{\textit{{Belief $= {belief:.2f}$}}}} \\",
            r"\midrule",
            header + r" \\",
            r"\midrule",
        ])

        group = sorted(
            (r for r in rows if r["belief"] == belief),
            key=lambda r: r["upper_limit"]
        )

        for row in group:
            values = [
                _fmt(row[key], digits)
                for key, digits in columns
            ]
            lines.append(" & ".join(values) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ])

    return "\n".join(lines) + "\n"

def make_table1(rows):
    return _make_table(rows, overall=False)


def make_table2(rows):
    return _make_table(rows, overall=True)


def run_and_save(beliefs=BELIEFS, upper_limits=UPPER_LIMITS,
                 output_dir=None):
    output_dir = Path(output_dir) if output_dir is not None else (
        Path(__file__).resolve().parent / "output" / "example3.7"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = run_sweep(beliefs, upper_limits)
    if not rows:
        raise RuntimeError("No valid prior scenarios")
    for filename, latex in [
        ("table1_incremental.tex", make_table1(rows)),
        ("table2_cumulative.tex", make_table2(rows)),
    ]:
        (output_dir / filename).write_text(latex, encoding="utf-8")
        print("\n" + latex)
        print("Saved:", output_dir / filename)
    with (output_dir / "sequential_rb_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", output_dir / "sequential_rb_results.csv")
    return rows


if __name__ == "__main__":
    run_and_save()
