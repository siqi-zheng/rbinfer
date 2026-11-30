import numpy as np
from scipy.stats import nbinom, poisson
from rbinfer.priors import elicit_exp_rate, elicit_gamma_prior
import rbinfer
print("rbinfer file:", rbinfer.__file__)

N1, DELTA = 1.0, [1.0, 2.0, 3.0]
TMAX = 600                       # long grid, so truncation is negligible
t = np.arange(TMAX + 1)

shape_b, rate_b = elicit_gamma_prior(2.88, 2.75, 3.01, 0.95)
a_b, s_b = shape_b, 1.0 / rate_b
p_b = 1.0 / (1.0 + N1 * s_b)
pmf_b = nbinom(a_b, p_b).pmf(t)              # T | lambda=0 (background only)

def conv(x, y):
    return np.convolve(x, y)[:TMAX + 1]

def independent(beta):
    scale = 1.0 / beta
    p_l = 1.0 / (1.0 + N1 * scale)           # prior predictive of lambda part
    m = conv(nbinom(1.0, p_l).pmf(t), pmf_b) # m(t)
    f0 = pmf_b
    against = f0 <= m                        # RB(0|t) <= 1
    favor = f0 >= m                          # RB(0|t) >= 1
    ba = f0[against].sum()
    bif = {d: conv(poisson(N1 * d).pmf(t), pmf_b)[favor].sum() for d in DELTA}
    return ba, bif, t[favor]

print(f"shape_b={shape_b:.6f} rate_b={rate_b:.6f}")
for belief in [0.75, 0.80, 0.90, 0.95, 0.99]:
    for U in [5.0, 10.0, 15.0, 20.0]:
        beta = elicit_exp_rate(0.0, U, belief)
        assert np.isclose(beta, -np.log(1 - belief) / U)
        ba, bif, fav = independent(beta)
        line = (f"p={belief:.2f} U={U:>4g} beta={beta:.5f} "
                f"RB>=1 set={fav.tolist()}\n    indep: BA={ba:.8f} "
                f"BIF={[round(bif[d], 8) for d in DELTA]}")
        try:
            from rbinfer.bias import compute_baga, compute_bif
            bg = [shape_b, s_b]
            lib_ba = float(compute_baga(0.0, 1.0, 1.0 / beta, bg, N1, t_max=TMAX))
            lib_bif = [float(compute_bif(0.0, 1.0, 1.0 / beta, bg, N1, d, t_max=TMAX)[0])
                       for d in DELTA]
            line += f"\n    lib:   BA={lib_ba:.8f} BIF={[round(x, 8) for x in lib_bif]}"
        except Exception as e:
            line += f"\n    lib failed: {e!r}"
        print(line)