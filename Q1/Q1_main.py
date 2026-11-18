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
from Q1.Q1b import metropolis_hastings

np.random.seed(559)

N = 1_000  # proposals per run (same cost for both methods)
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
