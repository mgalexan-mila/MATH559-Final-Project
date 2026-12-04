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

samples, acc = metropolis(post, 10_000 * 20)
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
axes = pd.plotting.scatter_matrix(pd.DataFrame(betas[::20], columns=labels), figsize=(8, 8), s=4, alpha=0.5, hist_kwds={'bins': 40, 'density': True})
axes[0, 0].set_yticklabels([f"{float(t.get_text()):.2f}" for t in axes[0, 0].get_yticklabels()])  # pandas tick-label float noise
# Marginal prior: theta_k ~ t_a(0, b / (a * lambda_k)) (sigma^2 integrated out); beta_k = exp(theta_k) for k >= 1
prior_scale = np.sqrt(b / (a * np.array(post.lambdas)))
for k in range(4):
    t = np.linspace(betas[:, k].min(), betas[:, k].max(), 200)
    if k == 0:
        pdf = stats.t.pdf(t, df=a, scale=prior_scale[0])
    else:
        pdf = stats.t.pdf(np.log(t), df=a, scale=prior_scale[k]) / t   # change of variables
    axes[k, k].plot(t, pdf, 'r--')
plt.suptitle("Posterior samples (red dashed: prior)")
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

# 5. Residuals at the posterior mode vs the N(0, sigma^2) error model (modal sigma^2 and sampled sigma^2)
resid = y - model(x, theta_to_betas(mode))
s2_dist = post.sigma_given_theta(mode)
s2_mode = s2_dist.kwds['scale'] / (s2_dist.kwds['a'] + 1)          # mode of InvGamma(a, scale)
r = np.linspace(resid.min() - 1, resid.max() + 1, 300)
plt.figure(figsize=(7, 4))
plt.hist(resid, bins=20, density=True, color='lightgray', edgecolor='black', label='Residuals')
for s2 in sigma2[idx]:
    plt.plot(r, stats.norm.pdf(r, scale=np.sqrt(s2)), color='gray', lw=0.7)
plt.plot([], [], color='gray', label=r'Sampled $N(0, \sigma^2)$')
plt.plot(r, stats.norm.pdf(r, scale=np.sqrt(s2_mode)), color='red', label=r'Modal $N(0, \sigma^2)$')
plt.xlabel(r"Residual $y - f(x; \hat\beta)$"); plt.legend()
plt.savefig(fig_dir / "Q2_residuals.png", dpi=150)


# ---------------------------------------------------------------------------------------------
# 6. Posterior summary table (original beta scale) and correlation table, written for the report
# ---------------------------------------------------------------------------------------------
tab_dir = Path(__file__).parent.parent / "tables"
tab_dir.mkdir(exist_ok=True)
params = np.column_stack([betas, betas[:, 2] - betas[:, 1], sigma2])
pnames = [r"$\beta_0$ (midpoint)", r"$\beta_1$ (lower level)", r"$\beta_2$ (upper level)",
          r"$\beta_3$ (steepness)", r"$\beta_2-\beta_1$ (rise)", r"$\sigma^2$"]
mode_beta = theta_to_betas(mode)
mode_vals = list(mode_beta) + [mode_beta[2] - mode_beta[1], s2_mode]
q = np.percentile(params, [2.5, 50, 97.5], axis=0)
print("\nPosterior summary (mean, sd, 2.5%, 50%, 97.5%):")
with open(tab_dir / "Q2_summary.tex", "w") as fh:
    fh.write("\\begin{tabular}{lcccccc}\n")
    fh.write("Parameter & Mode & Mean & SD & 2.5\\% & Median & 97.5\\% \\\\ \\hline\n")
    for k, name in enumerate(pnames):
        row = [mode_vals[k], params[:, k].mean(), params[:, k].std(ddof=1), q[0, k], q[1, k], q[2, k]]
        print(f"{name:<28}" + "".join(f"{v:>10.3f}" for v in row))
        fh.write(name + " & " + " & ".join(f"{v:.3f}" for v in row) + " \\\\\n")
    fh.write("\\end{tabular}\n")

corr = np.corrcoef(betas.T)
with open(tab_dir / "Q2_corr.tex", "w") as fh:
    fh.write("\\begin{tabular}{c|c|c|c|c}\n & $\\beta_0$ & $\\beta_1$ & $\\beta_2$ & $\\beta_3$ \\\\ \\hline\n")
    for i in range(4):
        fh.write(f"$\\beta_{i}$ & " + " & ".join(f"{corr[i, j]:.2f}" for j in range(4)) + " \\\\\n")
    fh.write("\\end{tabular}\n")

# ---------------------------------------------------------------------------------------------
# 7. Pointwise 95% credible band for mu(x) and 95% posterior predictive band for a new y
#    (y_new = mu(x; beta) + eps, eps ~ N(0, sigma^2), with (beta, sigma^2) drawn jointly)
# ---------------------------------------------------------------------------------------------
xg = np.linspace(x.min() - 0.5, x.max() + 0.5, 300)
mu_draws = np.array([model(xg, bt) for bt in betas])                        # (draws, grid)
pred_draws = mu_draws + np.sqrt(sigma2)[:, None] * np.random.standard_normal(mu_draws.shape)
mu_lo, mu_hi = np.percentile(mu_draws, [2.5, 97.5], axis=0)
pr_lo, pr_hi = np.percentile(pred_draws, [2.5, 97.5], axis=0)

mu_x = np.array([model(x, bt) for bt in betas])                             # predictive at the data x
pred_x = mu_x + np.sqrt(sigma2)[:, None] * np.random.standard_normal(mu_x.shape)
lo_x, hi_x = np.percentile(pred_x, [2.5, 97.5], axis=0)
coverage = np.mean((y >= lo_x) & (y <= hi_x))

plt.figure(figsize=(7, 4))
plt.fill_between(xg, pr_lo, pr_hi, color='tab:blue', alpha=0.15, label='95% posterior predictive band')
plt.fill_between(xg, mu_lo, mu_hi, color='tab:blue', alpha=0.45, label=r'95% credible band for $\mu(x)$')
plt.plot(xg, mu_draws.mean(axis=0), color='navy', label=r'Posterior mean of $\mu(x)$')
plt.scatter(x, y, s=12, color='black', zorder=3, label='Data')
plt.xlabel("x"); plt.ylabel("y"); plt.legend(fontsize=8)
plt.savefig(fig_dir / "Q2_bands.png", dpi=150)
print(f"\nShare of observations inside the 95% predictive interval: {coverage:.3f}")

# ---------------------------------------------------------------------------------------------
# 8. Residual plots: residuals at the posterior mode against x and against the fitted values
# ---------------------------------------------------------------------------------------------
fitted = model(x, theta_to_betas(mode))
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
for ax, xv, lab in [(axes[0], x, "x"), (axes[1], fitted, r"Fitted value $\mu(x;\hat\beta)$")]:
    ax.scatter(xv, resid, s=12, color='black')
    ax.axhline(0, color='red', lw=0.8)
    for sgn in (-2, 2):
        ax.axhline(sgn * np.sqrt(s2_mode), color='grey', ls='--', lw=0.8)
    ax.set_xlabel(lab); ax.set_ylabel("Residual at the posterior mode")
axes[0].set_title(r"Residuals vs $x$ (dashed: $\pm 2\hat\sigma$)")
axes[1].set_title("Residuals vs fitted values")
fig.savefig(fig_dir / "Q2_residual_checks.png", dpi=150)
print(f"Observations with |residual| > 2 sigma_hat: {np.sum(np.abs(resid) > 2 * np.sqrt(s2_mode))} of {len(resid)}")

# ---------------------------------------------------------------------------------------------
# 9. Marginal prior vs posterior on the sampling (theta) scale, over the full prior range
#    Marginal prior: theta_k ~ t_a(0, b / (a lambda_k)) after integrating out sigma^2
# ---------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(17, 3.4), layout='constrained')
for k in range(4):
    t = np.linspace(-4 * prior_scale[k], 4 * prior_scale[k], 400)
    axes[k].hist(samples[:, k], bins=60, density=True, color='gray', label='Posterior')
    axes[k].plot(t, stats.t.pdf(t, df=a, scale=prior_scale[k]), 'r--', label='Prior')
    axes[k].set_yscale('log'); axes[k].set_ylim(1e-3, None)
    axes[k].set_xlabel(names[k])
s = np.linspace(0.01, 6, 400)
axes[4].hist(sigma2, bins=60, density=True, color='gray', label='Posterior')
axes[4].plot(s, stats.invgamma.pdf(s, a=a / 2, scale=b / 2), 'r--', label='Prior')
axes[4].set_xlabel(r"$\sigma^2$"); axes[4].legend()
fig.suptitle("Marginal prior (red dashed) vs posterior (grey), log density scale")
fig.savefig(fig_dir / "Q2_prior_posterior.png", dpi=150)

with open(tab_dir / "Q2_values.tex", "w") as fh:
    for key, val in [("Acc", f"{acc:.3f}"), ("Draws", f"{len(samples)}"),
                     ("Coverage", f"{100 * coverage:.0f}"),
                     ("NOutside", f"{np.sum(np.abs(resid) > 2 * np.sqrt(s2_mode))}"), ("SigmaMode", f"{s2_mode:.3f}"),
                     ("CorrZeroOne", f"{corr[0, 1]:.2f}"), ("CorrOneThree", f"{corr[1, 3]:.2f}"),
                     ("CorrTwoThree", f"{corr[2, 3]:.2f}")]:
        fh.write(f"\\newcommand{{\\Qtwo{key}}}{{{val}}}\n")

plt.show()
