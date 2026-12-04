from pathlib import Path
from scipy import stats, optimize
import numpy as np
import matplotlib.pyplot as plt
from Q1.Q1_utils import f

def alpha(x, z):
    """
    Calculate the acceptance probability alpha for the Metropolis-Hastings algorithm with independent Gamma(1.5, 1) proposal distribution
    """

    return min(1, np.exp(x**2 / 2 - z**2 / 2))

def metropolis_hastings(n_samples, x0=None):
    """
    Perform Metropolis-Hastings sampling to generate samples from the target density function f
    using the independent Gamma(1.5, 1) proposal distribution.

    If x0 is None, the chain is initialized at the mode of the target.
    """

    # Initialize the chain with the mode of the target
    if x0 is None:
        x0 = optimize.fmin(lambda x: -f(x), 0.5, disp=False)[0]

    samples = np.zeros(n_samples)
    samples[0] = x0

    for i in range(1, n_samples):
        # Sample from the proposal distribution (Gamma(1.5, 1))
        z = stats.gamma.rvs(a=1.5, scale=1)

        # Calculate the acceptance probability
        alpha_val = alpha(samples[i - 1], z)

        # Accept or reject the proposal
        if np.random.uniform(0, 1) < alpha_val:
            samples[i] = z
        else:
            samples[i] = samples[i - 1]


    return samples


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

    N = 50_000
    MAX_LAG = 50

    samples = metropolis_hastings(N)
    rho = autocorrelation(samples, MAX_LAG)

    fig, (ax_trace, ax_acf) = plt.subplots(1, 2, figsize=(12, 4))

    # Trace plot (first 1000 iterations)
    ax_trace.plot(samples[:1000], lw=0.7)
    ax_trace.set_title("Trace plot (first 1000 iterations)")
    ax_trace.set_xlabel("Iteration")
    ax_trace.set_ylabel("x")

    # ACF with approximate 95% white-noise band
    band = 1.96 / np.sqrt(N)
    ax_acf.vlines(range(MAX_LAG + 1), 0, rho)
    ax_acf.axhspan(-band, band, color="grey", alpha=0.3, label="95% white-noise band")
    ax_acf.axhline(0, color="black", lw=0.8)
    ax_acf.set_title("Autocorrelation function")
    ax_acf.set_xlabel("Lag")
    ax_acf.set_ylabel("ACF")
    ax_acf.legend()

    fig.tight_layout()
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig.savefig(fig_dir / "Q1b_diagnostics.png", dpi=150)
    plt.show()
