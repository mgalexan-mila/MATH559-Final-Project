"""
Q2 (c): convergence diagnostics beyond a single chain.

Four chains are started from points away from the high-probability region, mode +/- 3 posterior sd
(taken from the proposal covariance Sigma = (-H)^{-1}) in alternating sign patterns. We plot the first
iterations (to see how quickly the chains forget their starting values) and the running means (to see
that all chains settle on the same posterior means), and report for each parameter the posterior mean
from each chain and the effective sample size (ESS) pooled over the chains.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from Q2.posterior import posterior
from Q2.metropolis import metropolis, hessian, effective_sample_size, NAMES

np.random.seed(559)

N_ITER = 25_000     # iterations per chain
BURN_IN = 1_000     # discarded at the start of each chain
SIGNS = np.array([[3, 3, 3, 3], [-3, -3, -3, -3], [3, -3, 3, -3], [-3, 3, -3, 3]])

post = posterior([0.1, 0.1, 0.1, 0.1], a=8, b=8)
mode = post.post_mode()
sd = np.sqrt(np.diag(np.linalg.inv(-hessian(post.log_post, mode))))
starts = mode + SIGNS * sd

chains, accs = [], []
for start in starts:
    ch, acc = metropolis(post, N_ITER, start=start)
    chains.append(ch)
    accs.append(acc)
chains = np.array(chains)                               # (m, N_ITER, 5)
kept = chains[:, BURN_IN:, :]


chain_means = kept.mean(axis=1)                      # (m, 5)
ess = [sum(effective_sample_size(kept[c, :, k]) for c in range(len(starts))) for k in range(5)]

print("Acceptance rates:", np.round(accs, 3))
for k in range(5):
    print(f"{NAMES[k]:<28} chain means = {np.round(chain_means[:, k], 4)}   pooled ESS = {ess[k]:.0f} of {kept.shape[0] * kept.shape[1]}")

# Table for the report
tab_dir = Path(__file__).parent.parent / "tables"
tab_dir.mkdir(exist_ok=True)
labels = [r"$\theta_0=\beta_0$", r"$\theta_1=\log\beta_1$", r"$\theta_2=\log\beta_2$", r"$\theta_3=\log\beta_3$", r"$\sigma^2$"]
with open(tab_dir / "Q2_convergence.tex", "w") as fh:
    fh.write("\\begin{tabular}{lccccc}\n")
    fh.write(f"Parameter & Chain 1 & Chain 2 & Chain 3 & Chain 4 & ESS (of {kept.shape[0] * kept.shape[1]:,}) \\\\ \\hline\n".replace(",", "{,}"))
    for k in range(5):
        fh.write(f"{labels[k]} & " + " & ".join(f"{m:.4f}" for m in chain_means[:, k]) + f" & {ess[k]:.0f} \\\\\n")
    fh.write("\\end{tabular}\n")
with open(tab_dir / "Q2_convergence_values.tex", "w") as fh:
    fh.write(f"\\newcommand{{\\QtwoChainAccMin}}{{{min(accs):.3f}}}\n")
    fh.write(f"\\newcommand{{\\QtwoChainAccMax}}{{{max(accs):.3f}}}\n")

# Figure: first 300 iterations from the dispersed starts, and running means after burn-in
fig, axes = plt.subplots(5, 2, figsize=(12, 11), layout='constrained')
it = np.arange(1, kept.shape[1] + 1)
for k in range(5):
    for c in range(len(starts)):
        axes[k, 0].plot(chains[c, :300, k], lw=0.7)
        axes[k, 1].plot(it, np.cumsum(kept[c, :, k]) / it, lw=0.9)
    axes[k, 0].set_ylabel(NAMES[k])
axes[0, 0].set_title("First 300 iterations from dispersed starting values")
axes[0, 1].set_title("Running posterior means after burn-in")
axes[-1, 0].set_xlabel("Iteration")
axes[-1, 1].set_xlabel("Iteration after burn-in")
fig_dir = Path(__file__).parent / "figures"
fig.savefig(fig_dir / "Q2_multichain.png", dpi=150)
