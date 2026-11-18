import numpy as np
import scipy.stats as stats
from scipy import integrate
import matplotlib.pyplot as plt

def find_constant_f():

    """
    Find the constant for the density function f
    """

    integral, _ = integrate.quad(lambda x: np.sqrt(x) * np.exp(-x - (x**2) / 2), 0, np.inf)

    return 1 / integral


CONSTANT = find_constant_f()

def f(x):
    """
    Density function under study
    """

    return CONSTANT * np.sqrt(x) * np.exp( - x - (x**2) / 2)
    

if __name__ == "__main__":
    # Plot the density function f
    x = np.linspace(0, 5, 100)
    y = f(x)

    plt.plot(x, y)
    plt.title("Density Function f")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid()
    plt.show()
