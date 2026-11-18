from pathlib import Path
from scipy import stats, integrate
from Q1.Q1_utils import f
import numpy as np
import matplotlib.pyplot as plt

def find_M():
    """
    Find the rejection sampling constant M for the density function f and Gamma(1.5, 1) distribution
    """
    # Define the target density function f
    def target_density(x):
        return f(x)

    # Define the proposal density function g (Gamma(1.5, 1))
    def proposal_density(x):
        return stats.gamma.pdf(x, a=1.5, scale=1)

    # The maximum is analytically found as x -> 0

    eps = 1e-10  # A small value to avoid division by zero
    M = target_density(eps) / proposal_density(eps)

    return M

def sample_from_proposal(n_samples):
    """
    Sample from the proposal distribution (Gamma(1.5, 1))
    """
    return stats.gamma.rvs(a=1.5, scale=1, size=n_samples)

def rejection_sampling(n_samples):
    """
    Perform rejection sampling to generate samples from the target density function f
    using the proposal distribution (Gamma(1.5, 1))
    """
    M = find_M()

    sample_x = sample_from_proposal(n_samples)
    sample_u = np.random.uniform(0, 1, n_samples)

    # Accept or reject samples

    samples = np.where(sample_u < f(sample_x) / (M * stats.gamma.pdf(sample_x, a=1.5, scale=1)), sample_x, np.nan)
    clean_samples = samples[~np.isnan(samples)]

    return samples, clean_samples
