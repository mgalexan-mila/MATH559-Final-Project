from unittest import result

from scipy import stats
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

class loss:
    def __init__(self):
        pass

    def load_data(self, file_path):
        """
        Load data from a csv file and return it as a numpy array.
        """
        data = pd.read_csv(file_path)
        self.x = data['x'].values
        self.y = data['y'].values 

    def __call__(self, betas):
        """
        For a parameterized model computes the sum of squared errors between the model predictions and the observed data.
        """
        # expit(z) = exp(z) / (1 + exp(z)), computed without overflow for large z
        prediction = betas[1] + (betas[2] - betas[1]) * expit(betas[3] * (self.x - betas[0]))

        return np.sum((self.y - prediction) ** 2)

def theta_to_betas(theta):
    """
    Convert theta parameters to betas parameters.
    """
    return np.array([theta[0], np.exp(theta[1]), np.exp(theta[2]), np.exp(theta[3])])

def betas_to_theta(betas):
    """
    Convert betas parameters to theta parameters.
    """
    return np.array([betas[0], np.log(betas[1]), np.log(betas[2]), np.log(betas[3])])

class posterior:
    def __init__(self, lambdas, a, b):
        self.lambdas = lambdas
        self.a = a
        self.b = b
        self.loss_function = loss()
        self.loss_function.load_data("./Q2/NLR4.csv")
        self.n = len(self.loss_function.x)

    def log_post(self, theta):
        """
        Compute the log posterior (up to an additive constant) for given theta parameters
        """
        betas = theta_to_betas(theta)

        S = self.loss_function(betas)
        quad = theta.T @ np.diag(self.lambdas) @ theta

        return -(self.n + self.a + 4) / 2 * np.log(S + quad + self.b)

    def __call__(self, theta):
        """
        Compute the (unnormalized) posterior density for given theta parameters.
        """
        return np.exp(self.log_post(theta))

    def post_mode(self):
        """
        Find the mode of the posterior distribution using optimization.
        """
        x0 = np.zeros(4) # Guess the prior mode at the origin
        result = minimize(lambda theta: -self.log_post(theta), x0, method='BFGS')
        if not result.success:
            raise RuntimeError(f"Mode search failed: {result.message}")
        return result.x


    def sigma_given_theta(self, theta):
        """
        Compute the conditional variance of the noise
        """
        betas = theta_to_betas(theta)
        S = self.loss_function(betas)
        quad = theta.T @ np.diag(self.lambdas) @ theta

        distro = stats.invgamma(a=(self.n + self.a + 4) / 2, scale=(S + quad + self.b) / 2)

        return distro

if __name__ == "__main__":
    # Example usage
    lambdas = [0.1, 0.1, 0.1, 0.1]
    a = 8
    b = 8

    post = posterior(lambdas, a, b)

    result = post.post_mode()
    print("Mode of the posterior distribution (theta):", result)


