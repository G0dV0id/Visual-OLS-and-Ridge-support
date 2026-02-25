import numpy as np

def ols(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)

def ridge(X, y, lam):
    p = X.shape[1]
    return np.linalg.solve(X.T @ X + lam*np.eye(p), X.T @ y)