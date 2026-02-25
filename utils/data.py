import numpy as np

def generate_covariance(p, rho, sigma):
    cov = np.full((p,p), rho)
    np.fill_diagonal(cov, 1)
    return sigma**2 * cov

def generate_data(n, p, mu_in, sigma, rho, beta, sigma_noise):
    mu = np.full(p, mu_in)
    cov = generate_covariance(p, rho, sigma)

    X = np.random.multivariate_normal(mu, cov, n)
    y = X @ beta + np.random.normal(0, sigma_noise, n)

    return X, y