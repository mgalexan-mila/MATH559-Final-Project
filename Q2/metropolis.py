from pathlib import Path
from Q2.posterior import posterior
import numpy as np
from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt
from tqdm import tqdm

NAMES = [r"$\theta_0 = \beta_0$", r"$\theta_1 = \log\beta_1$", r"$\theta_2 = \log\beta_2$", r"$\theta_3 = \log\beta_3$", r"$\sigma^2$"]

def hessian(f, x, h=1e-4):
    """
    Compute the Hessian matrix of f at x using central finite differences.
    """
    d = len(x)
    H = np.zeros((d, d))
    I = np.eye(d) * h
    for i in range(d):
        for j in range(d):
            H[i, j] = (f(x + I[i] + I[j]) - f(x + I[i] - I[j]) - f(x - I[i] + I[j]) + f(x - I[i] - I[j])) / (4 * h ** 2)
    return H

def metropolis(post, n_samples, start=None):
    """
    Random-walk Metropolis for theta, started at the posterior mode, with
    Normal(theta, Sigma) proposals where Sigma = (-Hessian at the mode)^-1.
    The proposal is symmetric, so alpha = min(1, pi(z) / pi(theta)).
    Each theta is followed by a draw of sigma^2 | theta from its Inverse Gamma conditional.
    start: optional initial theta (used for the multiple-chain diagnostics); defaults to the mode.
    """
    mode = post.post_mode()
    Sigma = np.linalg.inv(-hessian(post.log_post, mode))

    samples = np.zeros((n_samples, 5))
    theta = mode if start is None else np.asarray(start, dtype=float)
    n_accept = 0

    for i in tqdm(range(n_samples)):
        # Propose and accept / reject (on the log scale)
        z = multivariate_normal(mean=theta, cov=Sigma).rvs()
        if np.log(np.random.uniform(0, 1)) < post.log_post(z) - post.log_post(theta):
            theta = z
            n_accept += 1

        samples[i, :4] = theta
        samples[i, 4] = post.sigma_given_theta(theta).rvs()

    return samples, n_accept / n_samples

def autocorrelation(samples, max_lag):
    """
    Sample autocorrelation function rho(k) for k = 0..max_lag
    """
    x = samples - samples.mean()
    n = len(x)
    return np.array([np.dot(x[: n - k], x[k:]) for k in range(max_lag + 1)]) / np.dot(x, x)


def effective_sample_size(samples, max_lag=1000):
    """
    Effective sample size N_eff = N / (1 + 2 sum_{k>=1} rho(k)) (MCMC lecture notes).
    The true autocorrelations are replaced by the sample ACF, and the sum is stopped at the first
    lag where the sample autocorrelation becomes negative (beyond that the estimates are noise).
    """
    n = len(samples)
    rho = autocorrelation(samples, min(max_lag, n - 2))
    total = 0.0
    for k in range(1, len(rho)):
        if rho[k] < 0:
            break
        total += rho[k]
    return n / (1 + 2 * total)

if __name__ == "__main__":
    np.random.seed(559)

    N = 10_000
    BURN_IN = 1_000
    THINNING = 20
    MAX_LAG = 50

    post = posterior([0.1, 0.1, 0.1, 0.1], a=8, b=8)
    samples, acceptance_rate = metropolis(post, N * THINNING)
    samples = samples[BURN_IN::THINNING]

    print("Acceptance rate:", acceptance_rate)
    print("Posterior mean:", samples.mean(axis=0))
    print("Posterior sd:  ", samples.std(axis=0))
    print("Retained draws:", len(samples))
    print("ESS:           ", [round(effective_sample_size(samples[:, k])) for k in range(5)])

    # Diagnostics: trace plot and ACF for each parameter
    fig, axes = plt.subplots(5, 2, figsize=(12, 11), layout='constrained')
    band = 1.96 / np.sqrt(len(samples))

    for k in range(5):
        axes[k, 0].plot(samples[:2000, k], lw=0.6)
        axes[k, 0].set_ylabel(NAMES[k])

        axes[k, 1].vlines(range(MAX_LAG + 1), 0, autocorrelation(samples[:, k], MAX_LAG))
        axes[k, 1].axhspan(-band, band, color="grey", alpha=0.3)
        axes[k, 1].axhline(0, color="black", lw=0.8)

    axes[0, 0].set_title("Trace plot (first 2000 iterations)")
    axes[0, 1].set_title("Autocorrelation function")
    axes[-1, 0].set_xlabel("Iteration")
    axes[-1, 1].set_xlabel("Lag")

    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig.savefig(fig_dir / "Q2_mcmc_diagnostics.png", dpi=150)
    plt.show()
