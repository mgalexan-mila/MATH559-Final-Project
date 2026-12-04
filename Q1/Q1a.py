from pathlib import Path
from scipy import stats, integrate
from Q1.Q1_utils import f, find_constant_f
import numpy as np
from scipy.special import gamma
import matplotlib.pyplot as plt

def find_M():
    """
    Find the rejection sampling constant M for the density function f and Gamma(1.5, 1) distribution
    """
    
    # The rejection constant is the ratio of the normalization constants

    
    M = find_constant_f() * gamma(1.5)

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

if __name__ == "__main__":
    print(find_M())