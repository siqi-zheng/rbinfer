"""Example 3.7, ROUND 1 ONLY: prior sensitivity and pre-data RB biases.
Requires numpy, scipy, pandas and your local rbinfer package. Outputs CSV and LaTeX tables.
The background Gamma prior is calibrated once and passed as [shape, scale] to rbinfer.bias.
Bias in favor is evaluated at lambda=delta (the compute_bif plus branch), not optimized over all lambda >= delta.
"""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import gamma
from rbinfer.bias import compute_baga, compute_bif
from rbinfer.priors import elicit_exp_rate, elicit_gamma_prior

TARGET_BELIEFS = [0.75, 0.80, 0.90, 0.95, 0.99]
UPPER_BOUNDS = [2.5, 5.0, 7.5, 10.0, 15.0, 20.0]
T1, N1 = 0, 1.0
B1_MODE, B1_LOWER, B1_UPPER, B1_PROB = 2.88, 2.75, 3.01, 0.95
LAMBDA_NULL = 0.0
DELTAS = [1.0, 2.0, 3.0]
OUTPUT_DIR = Path(__file__).resolve().parent / 'output' / 'example3.7' / 'round1_prior_sensitivity'
TAIL_TOL = 1e-11



def bias_at_null(beta, shape_b, rate_b):
    """Use rbinfer.bias directly with a random Gamma background.

    The b argument is [shape, SCALE], not [shape, rate].
    compute_bif returns (plus, minus); at lambda_0=0 only the plus
    alternative lambda=delta is physically admissible.
    """
    background = [shape_b, 1.0 / rate_b]
    scale_lambda = 1.0 / beta
    baga = float(compute_baga(
        LAMBDA_NULL, 1.0, scale_lambda, background, N1
    ))
    bif = {}
    for delta in DELTAS:
        plus, minus = compute_bif(
            LAMBDA_NULL, 1.0, scale_lambda, background, N1, delta
        )
        bif[delta] = float(plus)
    return baga, bif


def round1_observed(beta):
    """For T1=0, integrated likelihood is E[e^(-b)] e^(-lambda).
    Hence posterior lambda ~ Exp(beta+N1), and RB(lambda|0)=(beta+N1)/beta * exp(-N1*lambda).
    """
    posterior_rate = beta + N1
    rb0 = posterior_rate/beta
    upper = np.log(rb0)/N1
    content = 1 - np.exp(-posterior_rate*upper)
    return rb0, upper, content


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shape_b, rate_b = elicit_gamma_prior(B1_MODE, B1_LOWER, B1_UPPER, B1_PROB)
    rows = []
    for belief, upper in product(TARGET_BELIEFS, UPPER_BOUNDS):
        beta = elicit_exp_rate(0.0, upper, belief)
        baga, bif = bias_at_null(beta, shape_b, rate_b)
        rb0, plausible_upper, content = round1_observed(beta)
        row = {'target_belief':belief, 'upper_bound':upper, 'alpha_lambda':1.0,
               'beta_lambda_rate':beta, 'lambda_prior_scale':1/beta,
               'background_shape':shape_b, 'background_rate':rate_b,
               't1':T1, 'n1':N1, 'rb_null_observed':rb0,
               'plausible_lower':0.0, 'plausible_upper':plausible_upper,
               'plausible_posterior_content':content, 'bias_against_null':baga,
               **{f'bias_in_favor_delta_{int(d)}':bif[d] for d in DELTAS}}
        rows.append(row)
        print(f'p={belief:.2f}, U={upper:g}, beta={beta:.5f}, '
              f'BA(0)={baga:.5f}, BIF(d=1,2,3)={[round(bif[d],5) for d in DELTAS]}')
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR/'round1_prior_and_bias.csv', index=False, float_format='%.10g')
    for name, cols in {
        'round1_prior_table':['target_belief','upper_bound','beta_lambda_rate','lambda_prior_scale'],
        'round1_bias_table':['target_belief','upper_bound','bias_against_null',*[f'bias_in_favor_delta_{int(d)}' for d in DELTAS]],
        'round1_observed_table':['target_belief','upper_bound','rb_null_observed','plausible_upper','plausible_posterior_content'],
    }.items():
        (OUTPUT_DIR/f'{name}.tex').write_text(df[cols].to_latex(index=False, float_format='%.4f', escape=True, caption=f'Example 3.7, Round 1: {name.replace("_", " ")}.', label=f'tab:{name}'),encoding='utf-8')
    print(f'Background Gamma shape={shape_b:.8f}, rate={rate_b:.8f}')
    print('Saved:',OUTPUT_DIR)
    return df


if __name__ == '__main__':
    run()
