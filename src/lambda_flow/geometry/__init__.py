"""Λ-Flow 几何运算库。"""
from lambda_flow.geometry.christoffel import christoffel_diagonal, christoffel_bound
from lambda_flow.geometry.curvature import (
    sectional_curvature_diagonal,
    ricci_curvature_diagonal,
    scalar_curvature_diagonal,
    curvature_report,
)
from lambda_flow.geometry.geodesic import (
    geodesic_distance_diagonal,
    pairwise_geodesic_matrix,
    exp_map_diagonal,
    log_map_diagonal,
    parallel_transport_diagonal,
)
from lambda_flow.geometry.parallel import (
    levi_civita_transport,
    levi_civita_transport_simple,
)
from lambda_flow.geometry.ricci_flow import (
    RicciFlowEvolver,
    smooth_metric_predictor,
)
from lambda_flow.geometry.christoffel_full import (
    compute_metric_jacobian_autograd,
    christoffel_full_vectorized,
    geodesic_equation,
    integrate_geodesic,
)
from lambda_flow.geometry.curvature_full import (
    riemann_curvature_tensor,
    ricci_curvature_tensor,
    scalar_curvature,
    sectional_curvature,
    curvature_report_full,
    compute_christoffel_derivative,
)

__all__ = [
    # Christoffel (diagonal)
    "christoffel_diagonal",
    "christoffel_bound",
    # Curvature (diagonal)
    "sectional_curvature_diagonal",
    "ricci_curvature_diagonal",
    "scalar_curvature_diagonal",
    "curvature_report",
    # Geodesic (diagonal)
    "geodesic_distance_diagonal",
    "pairwise_geodesic_matrix",
    "exp_map_diagonal",
    "log_map_diagonal",
    "parallel_transport_diagonal",
    # Parallel transport (higher-order)
    "levi_civita_transport",
    "levi_civita_transport_simple",
    # Ricci flow
    "RicciFlowEvolver",
    "smooth_metric_predictor",
    # Christoffel (full metric)
    "compute_metric_jacobian_autograd",
    "christoffel_full_vectorized",
    "geodesic_equation",
    "integrate_geodesic",
    # Curvature (full metric)
    "riemann_curvature_tensor",
    "ricci_curvature_tensor",
    "scalar_curvature",
    "sectional_curvature",
    "curvature_report_full",
    "compute_christoffel_derivative",
]
