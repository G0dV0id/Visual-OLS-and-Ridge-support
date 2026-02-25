import numpy as np
from utils.data import generate_data
from utils.linear_models import ols, ridge
from utils.metrics import mse
import plotly.graph_objects as go


# 1️⃣ Basic diagnostics
def basic_diagnostics(p, mu_in, sigma, rho, sigma_noise, n_samples):

    beta = np.full(p, 0.65)
    X, y = generate_data(n_samples, p, mu_in, sigma, rho, beta, sigma_noise)

    XtX = X.T @ X

    beta_ols = ols(X, y)
    beta_ridge = ridge(X, y, 10)

    eigenvalues = np.linalg.eigvals(XtX)
    cond = np.linalg.cond(XtX)

    return {
        "X_shape": X.shape,
        "beta_true": beta,
        "beta_ols": beta_ols,
        "beta_ridge": beta_ridge,
        "eigenvalues": eigenvalues,
        "condition_number": cond
    }


# 2️⃣ Bias-Variance curve
def lambda_curve(p, mu_in, sigma, rho, sigma_noise, n_train, n_test):

    beta = np.full(p, 0.65)

    X_train, y_train = generate_data(n_train, p, mu_in, sigma, rho, beta, sigma_noise)
    X_test, y_test = generate_data(n_test, p, mu_in, sigma, rho, beta, sigma_noise)

    lams = np.linspace(0, 100, 100)
    train_mse = []
    test_mse = []

    for lam in lams:
        beta_ridge = ridge(X_train, y_train, lam)
        train_mse.append(mse(y_train, X_train @ beta_ridge))
        test_mse.append(mse(y_test, X_test @ beta_ridge))

    return lams, train_mse, test_mse


# 3️⃣ Overparameterization experiment
def overparameterization(p_list, mu_in, sigma, rho, sigma_noise, n_train, n_test):

    ols_list = []
    ridge_list = []

    for p in p_list:

        beta = np.full(p, 0.65)

        X_train, y_train = generate_data(n_train, p, mu_in, sigma, rho, beta, sigma_noise)
        X_test, y_test = generate_data(n_test, p, mu_in, sigma, rho, beta, sigma_noise)

        # OLS
        try:
            beta_ols = ols(X_train, y_train)
            ols_mse = mse(y_test, X_test @ beta_ols)
        except:
            ols_mse = np.nan

        # Ridge best lambda
        best = np.inf
        for lam in np.linspace(0, 100, 50):
            beta_ridge = ridge(X_train, y_train, lam)
            val = mse(y_test, X_test @ beta_ridge)
            if val < best:
                best = val

        ols_list.append(ols_mse)
        ridge_list.append(best)

    return p_list, ols_list, ridge_list


# 4️⃣ Eigenvalue spectrum
def eigen_spectrum(p, mu_in, sigma, rho, sigma_noise, n_train):

    beta = np.full(p, 0.65)
    X_train, _ = generate_data(n_train, p, mu_in, sigma, rho, beta, sigma_noise)

    eigvals = np.linalg.eigvals(X_train.T @ X_train)
    eigvals_sorted = np.sort(np.real(eigvals))[::-1]

    return eigvals_sorted


# 5️⃣ Coefficient path
def coefficient_path(p, mu_in, sigma, rho, sigma_noise, n_train):

    beta = np.full(p, 0.65)
    X_train, y_train = generate_data(n_train, p, mu_in, sigma, rho, beta, sigma_noise)

    lams = np.linspace(0, 100, 100)
    beta_path = []

    for lam in lams:
        beta_ridge = ridge(X_train, y_train, lam)
        beta_path.append(beta_ridge)

    return lams, np.array(beta_path)

# 6️⃣ SVD Visualization (Geometric View)
def svd_analysis(p, mu_in, sigma, rho, sigma_noise, n_train):

    beta = np.full(p, 0.65)
    X_train, y_train = generate_data(
        n_train, p, mu_in, sigma, rho, beta, sigma_noise
    )

    U, S, Vt = np.linalg.svd(X_train, full_matrices=False)

    # Ridge shrinkage factors
    lambdas = np.linspace(0, 100, 100)
    shrinkage = []

    for lam in lambdas:
        factors = S**2 / (S**2 + lam)
        shrinkage.append(factors)

    shrinkage = np.array(shrinkage)

    return S, lambdas, shrinkage
# 7️⃣ 3D Geometry (p must be 2)
def ridge_geometry_3d(mu_in, sigma, rho, sigma_noise, n_train, lam):

    p = 2
    beta_true = np.array([0.65, 0.65])

    X_train, y_train = generate_data(
        n_train, p, mu_in, sigma, rho, beta_true, sigma_noise
    )

    beta_ols = np.linalg.solve(X_train.T @ X_train, X_train.T @ y_train)
    beta_ridge = np.linalg.solve(
        X_train.T @ X_train + lam*np.eye(p),
        X_train.T @ y_train
    )

    return beta_true, beta_ols, beta_ridge

# 8️⃣ Eigenvector Direction Visualization
def eigenvector_directions(p, mu_in, sigma, rho, sigma_noise, n_train):

    beta = np.full(p, 0.65)

    X_train, _ = generate_data(
        n_train, p, mu_in, sigma, rho, beta, sigma_noise
    )

    XtX = X_train.T @ X_train

    eigenvalues, eigenvectors = np.linalg.eig(XtX)

    # Sort by eigenvalue magnitude
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    return eigenvalues, eigenvectors


def ridge_loss_surface(mu_in, sigma, rho, sigma_noise, n_train, lam):

    p = 2
    beta_true = np.array([0.65, 0.65])

    # Generate data
    mu = np.zeros(p)
    cov = np.full((p, p), rho)
    np.fill_diagonal(cov, 1)
    cov = sigma**2 * cov

    X = np.random.multivariate_normal(mu, cov, n_train)
    y = X @ beta_true + np.random.normal(0, sigma_noise, n_train)

    # Compute OLS and Ridge
    XtX = X.T @ X
    beta_ols = np.linalg.solve(XtX, X.T @ y)
    beta_ridge = np.linalg.solve(XtX + lam*np.eye(p), X.T @ y)

    # Create beta grid
    b1 = np.linspace(-3, 3, 100)
    b2 = np.linspace(-3, 3, 100)
    B1, B2 = np.meshgrid(b1, b2)

    loss = np.zeros_like(B1)

    for i in range(len(b1)):
        for j in range(len(b2)):
            beta = np.array([B1[i, j], B2[i, j]])
            residual = y - X @ beta
            loss[i, j] = np.sum(residual**2)

    # Ridge constraint radius
    ridge_radius = np.linalg.norm(beta_ridge)

    return B1, B2, loss, beta_ols, beta_ridge, ridge_radius