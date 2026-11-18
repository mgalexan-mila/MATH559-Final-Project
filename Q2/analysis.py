from pathlib import Path
from itertools import combinations
from scipy import stats
from scipy.special import expit
from Q2.posterior import posterior, theta_to_betas
from Q2.metropolis import metropolis
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def model(x, betas):
    return betas[1] + (betas[2] - betas[1]) * expit(betas[3] * (x - betas[0]))

np.random.seed(559)
fig_dir = Path(__file__).parent / "figures"
fig_dir.mkdir(exist_ok=True)

a, b = 8, 8
post = posterior([0.1, 0.1, 0.1, 0.1], a, b)
x, y = post.loss_function.x, post.loss_function.y

samples, _ = metropolis(post, 50_000 * 20)
samples = samples[1_000::20]                                     # burn-in
betas = np.array([theta_to_betas(theta) for theta in samples[:, :4]])
sigma2 = samples[:, 4]

# 1. Posterior mode fit vs data, with sampled fits
x0 = np.linspace(x.min(), x.max(), 300)
idx = np.random.choice(len(betas), 20, replace=False)
plt.figure(figsize=(7, 4))
for i in idx:
    plt.plot(x0, model(x0, betas[i]), color='gray', lw=0.7)
plt.plot(x0, model(x0, theta_to_betas(post.post_mode())), color='red', label='Posterior mode fit')
plt.plot([], [], color='gray', label='Posterior sample fits')
plt.scatter(x, y, s=12, color='black', zorder=3)
plt.xlabel("x"); plt.ylabel("y"); plt.legend()
plt.savefig(fig_dir / "Q2_fits.png", dpi=150)

# 2. Pairwise scatter plots of the sampled betas (thinned for readability)
labels = [r"$\beta_0$", r"$\beta_1$", r"$\beta_2$", r"$\beta_3$"]
axes = pd.plotting.scatter_matrix(pd.DataFrame(betas[::20], columns=labels), figsize=(8, 8), s=4, alpha=0.5, hist_kwds={'bins': 40})
axes[0, 0].set_yticklabels([f"{float(t.get_text()):.2f}" for t in axes[0, 0].get_yticklabels()])  # pandas tick-label float noise
plt.savefig(fig_dir / "Q2_pairs.png", dpi=150)
print("Posterior correlation of betas:\n", np.corrcoef(betas.T).round(2))

# 3. Posterior for sigma^2 vs its InvGamma(a/2, b/2) prior
s = np.linspace(0.01, 4, 400)
plt.figure(figsize=(7, 4))
plt.hist(sigma2, bins=100, density=True, color='gray', label='Posterior')
plt.plot(s, stats.invgamma.pdf(s, a=a / 2, scale=b / 2), 'r--', label='Prior')
plt.xlabel(r"$\sigma^2$"); plt.title(r"Posterior for $\sigma^2$"); plt.legend()
plt.savefig(fig_dir / "Q2_sigma2.png", dpi=150)

# 4. Log posterior contours for each pair of thetas (others fixed at the mode), +/- 4 posterior sd
mode, sd = post.post_mode(), samples[:, :4].std(axis=0)
names = [r"$\beta_0$", r"$\log\beta_1$", r"$\log\beta_2$", r"$\log\beta_3$"]
fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout='constrained')
for ax, (i, j) in zip(axes.flat, combinations(range(4), 2)):
    X, Y = np.meshgrid(np.linspace(-4, 4, 80) * sd[i] + mode[i], np.linspace(-4, 4, 80) * sd[j] + mode[j])
    theta = np.tile(mode, X.shape + (1,))
    theta[..., i], theta[..., j] = X, Y
    Z = np.apply_along_axis(post.log_post, 2, theta) - post.log_post(mode)
    cs = ax.contourf(X, Y, Z, levels=np.linspace(-20, 0, 21), extend='min')
    ax.plot(mode[i], mode[j], 'r+')
    ax.set_xlabel(names[i]); ax.set_ylabel(names[j])
fig.colorbar(cs, ax=axes, label="log posterior relative to the mode")
fig.savefig(fig_dir / "Q2_contours.png", dpi=150)

plt.show()
