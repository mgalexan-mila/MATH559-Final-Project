"""
Q2: prior sensitivity. The analysis is repeated under alternative hyperparameters and the
posterior mean and 95% credible interval of each parameter are compared with the baseline
prior (lambda_k = 0.1, a = b = 8).
"""
from pathlib import Path
import numpy as np
from Q2.posterior import posterior, theta_to_betas
from Q2.metropolis import metropolis
from scipy.optimize import minimize


class robust_posterior(posterior):
    """
    Same posterior, but the mode search falls back to Nelder-Mead (then polishes with BFGS)
    when BFGS stops with a 'precision loss' warning, which can happen under the alternative priors.
    """
    def post_mode(self):
        try:
            return super().post_mode()
        except RuntimeError:
            f = lambda theta: -self.log_post(theta)
            res = minimize(f, np.zeros(4), method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-10, maxiter=20_000))
            return minimize(f, res.x, method='BFGS').x

np.random.seed(559)

N_ITER = 30_000
BURN_IN = 1_000

PRIORS = [
    (r"Baseline: $\lambda_k=0.1$, $a=b=8$", [0.1] * 4, 8, 8),
    (r"Vaguer $\theta$: $\lambda_k=0.01$", [0.01] * 4, 8, 8),
    (r"Tighter $\theta$: $\lambda_k=1$", [1.0] * 4, 8, 8),
    (r"Vaguer $\sigma^2$: $a=b=2$", [0.1] * 4, 2, 2),
]

results = []
for label, lambdas, a, b in PRIORS:
    post = robust_posterior(lambdas, a, b)
    ch, acc = metropolis(post, N_ITER)
    ch = ch[BURN_IN:]
    params = np.column_stack([np.array([theta_to_betas(t) for t in ch[:, :4]]), ch[:, 4]])
    mean = params.mean(axis=0)
    lo, hi = np.percentile(params, [2.5, 97.5], axis=0)
    results.append((label, mean, lo, hi))
    print(label, "acc", round(acc, 3))
    print("   mean", np.round(mean, 3))
    print("   2.5%", np.round(lo, 3))
    print("  97.5%", np.round(hi, 3))

tab_dir = Path(__file__).parent.parent / "tables"
tab_dir.mkdir(exist_ok=True)
with open(tab_dir / "Q2_sensitivity.tex", "w") as fh:
    fh.write("\\begin{tabular}{lccccc}\n")
    fh.write("Prior & $\\beta_0$ & $\\beta_1$ & $\\beta_2$ & $\\beta_3$ & $\\sigma^2$ \\\\ \\hline\n")
    for label, mean, lo, hi in results:
        cells = [f"\\shortstack{{{m:.2f}\\\\ \\scriptsize[{l:.2f}, {h:.2f}]}}" for m, l, h in zip(mean, lo, hi)]
        fh.write(label + " & " + " & ".join(cells) + " \\\\[2pt]\n")
    fh.write("\\end{tabular}\n")
