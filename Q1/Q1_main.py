"""
Q1: estimate E_f[X] by (a) rejection sampling and (b) Metropolis-Hastings,
and compare the variances of the estimators over replicated runs.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from Q1.Q1_utils import f
from Q1.Q1a import find_M, rejection_sampling
from Q1.Q1b import metropolis_hastings, effective_sample_size

np.random.seed(559)

N = 10_000  # proposals per run (same cost for both methods)
R = 200    # replicated estimation runs

true_mean = integrate.quad(lambda x: x * f(x), 0, np.inf)[0]

# (a) Rejection sampling: each run keeps the accepted draws out of N proposals
rs_runs = [rejection_sampling(N)[1] for _ in range(R)]
rs_est = np.array([s.mean() for s in rs_runs])

# (b) Metropolis-Hastings: each run is a chain of length N started at the mode
mh_runs = [metropolis_hastings(N) for _ in range(R)]
mh_est = np.array([s.mean() for s in mh_runs])

print(f"True E_f[X] (numerical integration): {true_mean:.5f}")
print(f"Rejection constant M = {find_M():.4f}, theoretical acceptance rate 1/M = {1 / find_M():.4f}")
print(f"Mean accepted draws per RS run: {np.mean([len(s) for s in rs_runs]):.1f} of {N}\n")

print(f"{'Method':<22}{'Mean estimate':>15}{'Variance':>14}{'Bias':>12}")
for name, est in [("(a) Rejection", rs_est), ("(b) Metropolis-Hastings", mh_est)]:
    print(f"{name:<22}{est.mean():>15.5f}{est.var(ddof=1):>14.3e}{est.mean() - true_mean:>12.5f}")

print(f"\nVariance ratio Var(MH) / Var(RS): {mh_est.var(ddof=1) / rs_est.var(ddof=1):.3f}")

# ---------------------------------------------------------------------------------------------
# Additional comparison: equal sample size and effective sample size
#   * equal cost (above): both methods use N proposals, RS keeps only ~N/M of them;
#   * equal sample size: RS is run until exactly N draws have been accepted;
#   * the MH chains are summarised by their effective sample size (ESS).
# n x Var estimates the variance contributed per retained draw (Var_f(X) for independent draws).
# ---------------------------------------------------------------------------------------------
def rejection_n_accepted(n_accepted):
    """Run rejection sampling in batches until exactly n_accepted draws have been accepted."""
    kept = []
    while sum(len(k) for k in kept) < n_accepted:
        kept.append(rejection_sampling(n_accepted)[1])
    return np.concatenate(kept)[:n_accepted]


true_var = integrate.quad(lambda x: x**2 * f(x), 0, np.inf)[0] - true_mean**2
rsn_est = np.array([rejection_n_accepted(N).mean() for _ in range(R)])
mh_ess = np.array([effective_sample_size(s) for s in mh_runs])
mh_acc = np.mean([np.mean(s[1:] != s[:-1]) for s in mh_runs])
rs_draws = np.mean([len(s) for s in rs_runs])

rows = [("Rejection (equal cost)", rs_est, rs_draws, rs_draws),
        ("Rejection (equal sample size)", rsn_est, N, N),
        ("Metropolis-Hastings", mh_est, N, mh_ess.mean())]

print(f"\nVar_f(X) = {true_var:.5f}; MH acceptance rate {mh_acc:.4f}, mean ESS {mh_ess.mean():.0f} of {N}")
print(f"{'Method':<32}{'Mean':>10}{'Variance':>12}{'Draws n':>9}{'n x Var':>9}{'ESS':>8}")
for name, est, n, ess in rows:
    print(f"{name:<32}{est.mean():>10.5f}{est.var(ddof=1):>12.3e}{n:>9.0f}{n * est.var(ddof=1):>9.3f}{ess:>8.0f}")
print(f"Variance ratio Var(MH) / Var(RS, equal sample size): {mh_est.var(ddof=1) / rsn_est.var(ddof=1):.3f}")

# Write the numbers to LaTeX files that the report \input{}s, so report and code always agree
tab_dir = Path(__file__).parent.parent / "tables"
tab_dir.mkdir(exist_ok=True)
with open(tab_dir / "Q1_results.tex", "w") as fh:
    fh.write("\\begin{tabular}{lcccccc}\n")
    fh.write("Method & Mean & Bias & Variance & Draws $n$ & $n\\times$Variance & ESS \\\\ \\hline\n")
    for name, est, n, ess in rows:
        fh.write(f"{name} & {est.mean():.5f} & {est.mean() - true_mean:+.5f} & "
                 f"${est.var(ddof=1) * 1e5:.3f}\\times 10^{{-5}}$ & {n:.0f} & {n * est.var(ddof=1):.3f} & {ess:.0f} \\\\\n")
    fh.write("\\end{tabular}\n")
with open(tab_dir / "Q1_values.tex", "w") as fh:
    for key, val in [("TrueMean", f"{true_mean:.5f}"), ("TrueVar", f"{true_var:.4f}"),
                     ("M", f"{find_M():.3f}"), ("AccTheory", f"{1 / find_M():.4f}"),
                     ("RSAccepted", f"{rs_draws:.1f}"), ("RSAccRate", f"{rs_draws / N:.4f}"),
                     ("RSMean", f"{rs_est.mean():.5f}"), ("RSVar", f"{rs_est.var(ddof=1) * 1e5:.3f}"),
                     ("RSNVar", f"{rsn_est.var(ddof=1) * 1e5:.3f}"),
                     ("MHMean", f"{mh_est.mean():.5f}"), ("MHVar", f"{mh_est.var(ddof=1) * 1e5:.3f}"),
                     ("MHAcc", f"{mh_acc:.3f}"), ("MHESS", f"{mh_ess.mean():.0f}"),
                     ("RatioCost", f"{mh_est.var(ddof=1) / rs_est.var(ddof=1):.2f}"),
                     ("RatioSize", f"{mh_est.var(ddof=1) / rsn_est.var(ddof=1):.2f}")]:
        fh.write(f"\\newcommand{{\\Qone{key}}}{{{val}}}\n")

# Figure: (1) spread of the estimators over runs, (2) pooled samples vs target density
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.boxplot([rs_est, mh_est], tick_labels=["Rejection", "Metropolis-Hastings"])
ax1.axhline(true_mean, color="red", ls="--", label="True $E_f[X]$")
ax1.set_title(f"Estimates of $E_f[X]$ over {R} runs")
ax1.legend()

x = np.linspace(0, 4, 400)
ax2.hist(np.concatenate(rs_runs), bins=100, density=True, alpha=0.5, label="Rejection")
ax2.hist(np.concatenate(mh_runs), bins=100, density=True, alpha=0.5, label="Metropolis-Hastings")
ax2.plot(x, f(x), "k", label="Target $f$")
ax2.set_title("Pooled samples vs target density")
ax2.set_xlabel("x")
ax2.legend()

fig.tight_layout()
fig.savefig(Path(__file__).parent / "figures" / "Q1_comparison.png", dpi=150)
plt.show()
