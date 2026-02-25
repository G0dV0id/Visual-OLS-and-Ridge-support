import streamlit as st
import numpy as np
import plotly.graph_objects as go

from utils.simulations import (
    lambda_curve,
    coefficient_path,
    eigen_spectrum,
    overparameterization,
    svd_analysis,
    ridge_geometry_3d,
    ridge_loss_surface,
    basic_diagnostics,
    eigenvector_directions
)

st.set_page_config(layout="wide")

st.title("Ridge Regression Geometric Research Lab")

# =====================================================
# Sidebar Controls
# =====================================================

st.sidebar.header("Global Controls")

p = st.sidebar.slider("Features (p)", 2, 50, 20)
rho = st.sidebar.slider("Correlation (ρ)", 0.0, 0.99, 0.8)
sigma = st.sidebar.slider("Feature Std", 0.1, 5.0, 1.0)
sigma_noise = st.sidebar.slider("Noise Std", 0.1, 2.0, 0.5)
mu_in = st.sidebar.slider("Mean", -5.0, 5.0, 0.0)
n_train = st.sidebar.slider("Training Samples", 20, 200, 50)
lambda_live = st.sidebar.slider("Live λ", 0.0, 100.0, 10.0)

(
    tab_diag,
    tab_bias,
    tab_over,
    tab_eigs,
    tab_dirs,
    tab_coeff,
    tab_svd,
    tab_geom3d,
    tab_loss
) = st.tabs([
    "Diagnostics",
    "Bias-Variance",
    "Overparameterization",
    "Eigen Spectrum",
    "Eigen Directions",
    "Coefficient Path",
    "SVD Geometry",
    "3D Ridge Geometry",
    "Loss Surface Geometry"
])

# =====================================================
# 1️⃣ DIAGNOSTICS
# =====================================================

with tab_diag:

    results = basic_diagnostics(p, mu_in, sigma, rho, sigma_noise, 500)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Condition Number",
                f"{results['condition_number']:.2f}")

    col2.metric("Max Eigenvalue",
                f"{np.max(results['eigenvalues']):.2f}")

    col3.metric("Min Eigenvalue",
                f"{np.min(results['eigenvalues']):.6f}")

    col4.metric("Rank",
                results["X_shape"][1])

# =====================================================
# 2️⃣ BIAS-VARIANCE
# =====================================================

with tab_bias:

    lams, train_mse, test_mse = lambda_curve(
        p, mu_in, sigma, rho, sigma_noise, n_train, 2000
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=lams, y=train_mse,
        mode='lines',
        name='Train MSE'
    ))

    fig.add_trace(go.Scatter(
        x=lams, y=test_mse,
        mode='lines',
        name='Test MSE'
    ))

    fig.add_vline(x=lambda_live, line_dash="dash", line_color="red")

    fig.update_layout(
        template="plotly_dark",
        title="Bias-Variance Tradeoff",
        xaxis_title="Lambda",
        yaxis_title="MSE",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 3️⃣ OVERPARAMETERIZATION
# =====================================================

with tab_over:

    p_list = [5, 10, 20, 40, 80]
    p_vals, ols_list, ridge_list = overparameterization(
        p_list, mu_in, sigma, rho, sigma_noise, n_train, 2000
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=p_vals, y=ols_list,
        mode='lines+markers',
        name='OLS'
    ))

    fig.add_trace(go.Scatter(
        x=p_vals, y=ridge_list,
        mode='lines+markers',
        name='Ridge'
    ))

    fig.update_layout(
        template="plotly_dark",
        title="Overparameterization Effect",
        xaxis_title="p",
        yaxis_title="Test MSE"
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 4️⃣ EIGEN SPECTRUM
# =====================================================

with tab_eigs:

    eigvals = eigen_spectrum(p, mu_in, sigma, rho, sigma_noise, n_train)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=eigvals,
        mode='lines+markers',
        name="Eigenvalues"
    ))

    fig.update_layout(
        template="plotly_dark",
        title="Eigenvalue Spectrum of XᵀX",
        xaxis_title="Index",
        yaxis_title="Eigenvalue"
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 5️⃣ EIGEN DIRECTIONS
# =====================================================

with tab_dirs:

    if p != 2:
        st.warning("Set p = 2 to visualize eigen-directions.")
    else:

        eigenvalues, eigenvectors = eigenvector_directions(
            p, mu_in, sigma, rho, sigma_noise, n_train
        )

        fig = go.Figure()

        for i in range(2):
            vec = eigenvectors[:, i]
            fig.add_trace(go.Scatter(
                x=[0, vec[0]],
                y=[0, vec[1]],
                mode='lines+markers',
                name=f"Eigenvector {i}"
            ))

        fig.update_layout(
            template="plotly_dark",
            title="Eigenvector Directions in β-Space",
            xaxis_title="β1",
            yaxis_title="β2"
        )

        st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 6️⃣ COEFFICIENT PATH
# =====================================================

with tab_coeff:

    lams, beta_path = coefficient_path(
        p, mu_in, sigma, rho, sigma_noise, n_train
    )

    fig = go.Figure()

    for j in range(min(p, 10)):
        fig.add_trace(go.Scatter(
            x=lams,
            y=beta_path[:, j],
            mode='lines',
            name=f"β{j}",
            opacity=0.7
        ))

    fig.add_vline(x=lambda_live, line_dash="dash", line_color="red")

    fig.update_layout(
        template="plotly_dark",
        title="Coefficient Shrinkage Paths",
        xaxis_title="Lambda",
        yaxis_title="Coefficient"
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 7️⃣ SVD SHRINKAGE
# =====================================================

with tab_svd:

    S, lambdas, shrinkage = svd_analysis(
        p, mu_in, sigma, rho, sigma_noise, n_train
    )

    fig = go.Figure()

    for i in range(min(5, len(S))):
        fig.add_trace(go.Scatter(
            x=lambdas,
            y=shrinkage[:, i],
            mode='lines',
            name=f"Mode {i}"
        ))

    fig.add_vline(x=lambda_live, line_dash="dash", line_color="red")

    fig.update_layout(
        template="plotly_dark",
        title="SVD Shrinkage Factors",
        xaxis_title="Lambda",
        yaxis_title="Shrinkage"
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 8️⃣ 3D RIDGE GEOMETRY
# =====================================================

with tab_geom3d:

    if p != 2:
        st.warning("Set p = 2 for 3D visualization.")
    else:

        beta_true, beta_ols, beta_ridge = ridge_geometry_3d(
            mu_in, sigma, rho, sigma_noise, n_train, lambda_live
        )

        fig = go.Figure()

        fig.add_trace(go.Scatter3d(
            x=[0, beta_true[0]],
            y=[0, beta_true[1]],
            z=[0, 0],
            mode='lines+markers',
            name='True β'
        ))

        fig.add_trace(go.Scatter3d(
            x=[0, beta_ols[0]],
            y=[0, beta_ols[1]],
            z=[0, 0],
            mode='lines+markers',
            name='OLS β'
        ))

        fig.add_trace(go.Scatter3d(
            x=[0, beta_ridge[0]],
            y=[0, beta_ridge[1]],
            z=[0, 0],
            mode='lines+markers',
            name='Ridge β'
        ))

        fig.update_layout(
            template="plotly_dark",
            title="Interactive 3D Ridge Geometry",
            scene=dict(
                xaxis_title="β1",
                yaxis_title="β2",
                zaxis_title="",
                dragmode="orbit"
            )
        )

        st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 9️⃣ LOSS SURFACE + RIDGE CONSTRAINT
# =====================================================

with tab_loss:

    if p != 2:
        st.warning("Set p = 2 for loss surface visualization.")
    else:

        B1, B2, loss, beta_ols, beta_ridge, ridge_radius = ridge_loss_surface(
            mu_in, sigma, rho, sigma_noise, n_train, lambda_live
        )

        fig = go.Figure()

        fig.add_trace(go.Surface(
            x=B1,
            y=B2,
            z=loss,
            colorscale='Viridis',
            opacity=0.85,
            showscale=False
        ))

        fig.add_trace(go.Scatter3d(
            x=[beta_ols[0]],
            y=[beta_ols[1]],
            z=[0],
            mode='markers',
            name='OLS'
        ))

        fig.add_trace(go.Scatter3d(
            x=[beta_ridge[0]],
            y=[beta_ridge[1]],
            z=[0],
            mode='markers',
            name='Ridge'
        ))

        theta = np.linspace(0, 2*np.pi, 100)
        circle_x = ridge_radius * np.cos(theta)
        circle_y = ridge_radius * np.sin(theta)
        circle_z = np.zeros_like(theta)

        fig.add_trace(go.Scatter3d(
            x=circle_x,
            y=circle_y,
            z=circle_z,
            mode='lines',
            name='Constraint Boundary'
        ))

        fig.update_layout(
            template="plotly_dark",
            title="Loss Surface with Ridge Constraint",
            scene=dict(
                xaxis_title="β1",
                yaxis_title="β2",
                zaxis_title="Loss",
                dragmode="orbit"
            )
        )

        st.plotly_chart(fig, use_container_width=True)