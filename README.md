# Ridge Regression Geometric Research Lab

An interactive Streamlit lab for exploring why ridge regression stabilises linear models, how regularisation changes coefficient estimates, and how data geometry affects model behaviour.

The app generates synthetic datasets with controllable feature count, correlation, feature scale, noise, and sample size. It then visualises the resulting diagnostics and regression geometry.

## Project status

The interactive learning lab is implemented. It is intended to build intuition through synthetic experiments, not to serve as a benchmark suite. Simulations are stochastic, and the current OLS normal-equation solver has known numerical-stability limitations described below.

## What you can explore

| View | What it demonstrates |
|---|---|
| Diagnostics | Condition number, eigenvalues, rank, and OLS/ridge coefficient estimates |
| Bias–Variance | Training and test MSE as the ridge penalty changes |
| Overparameterisation | Test-error behaviour as the number of features approaches or exceeds the sample count |
| Eigen Spectrum | Eigenvalues of the Gram matrix (X^T X) |
| Eigen Directions | Principal directions of (X^T X) when there are two features |
| Coefficient Path | How ridge coefficients shrink as (lambda) increases |
| SVD Geometry | Singular values and ridge shrinkage factors (s_i^2/(s_i^2+lambda)) |
| 3D Ridge Geometry | True, OLS, and ridge coefficient vectors for a two-feature problem |
| Loss Surface Geometry | A two-dimensional loss surface with OLS/ridge estimates and the ridge constraint radius |

The two-feature views ask you to set the feature count to 2. The simulations are stochastic: refreshing or changing parameters generates new synthetic samples, so plots are experiments rather than fixed benchmark results.

## Run locally

Requires Python 3.10 or newer.

```bash
git clone https://github.com/G0dV0id/Visual-OLS-and-Ridge-support.git
cd Visual-OLS-and-Ridge-support

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

Install the direct dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL printed by Streamlit (normally http://localhost:8501).

## Core implementation

The project keeps the core numerical routines small and explicit:

- Synthetic feature matrices are sampled from a multivariate normal distribution with a configurable equicorrelation covariance matrix.
- OLS solves the normal equations with `numpy.linalg.solve`.
- Ridge solves ((X^T X + \lambda I)\hat{\beta}=X^T y).
- The simulation module computes eigenvalue spectra, coefficient paths, SVD shrinkage factors, and loss surfaces for visual inspection.

The app is designed to build geometric and statistical intuition. The current OLS implementation uses the normal equations, which can be numerically fragile for ill-conditioned matrices; a QR- or SVD-based solver would be a useful next improvement. The simulation plots also do not yet expose a fixed random seed, so exact results are not reproducible across reruns.

## Further work

- Add an explicit random seed control for reproducible experiments.
- Compare normal-equation OLS with QR and SVD solvers under ill-conditioning.
- Add unit tests for the linear-model and data-generation routines.
- Separate training, validation, and test data when selecting the ridge penalty.
- Add Lasso and Elastic Net comparisons.

## Conceptual notes

For the longer discussion of OLS instability, ridge geometry, the eigenvalue view, bias–variance trade-offs, and the Bayesian interpretation, see [THEORY.md](THEORY.md).
