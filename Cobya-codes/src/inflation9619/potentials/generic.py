"""
Generic canonical single-field potential for Project 9619.
"""

from __future__ import annotations

import numpy as np

from .base import evaluate_base
from .deformation import (
    chebyshev_deformation,
    end_feature,
)


DEFAULT_ROLL_DIRECTION = {
    "starobinsky": -1,
    "e_model": -1,
    "t_model": -1,
    "monomial": -1,
    "reconstructed": -1,
    "natural": +1,
    "hilltop": +1,
}


def generic_shape(
    phi,
    base_name,
    base_params=None,
    coefficients=(0.0, 0.0, 0.0, 0.0),
    phi_min=0.0,
    phi_max=20.0,
    A_e=0.0,
    f_e=1.0,
    phi_s=1.0,
    delta_e=0.5,
    delta_phase=0.0,
    s_roll=None,
):
    """
    Dimensionless generic shape:

        U = U_base * exp[D + F_end]
    """
    phi = np.asarray(phi, dtype=float)

    if base_params is None:
        base_params = {}

    key = base_name.lower()

    U_base = evaluate_base(
        key,
        phi,
        **base_params,
    )

    D = chebyshev_deformation(
        phi=phi,
        coefficients=coefficients,
        phi_min=phi_min,
        phi_max=phi_max,
    )

    if s_roll is None:
        if key not in DEFAULT_ROLL_DIRECTION:
            raise ValueError(
                f"No default rolling direction for '{base_name}'."
            )
        s_roll = DEFAULT_ROLL_DIRECTION[key]

    F = end_feature(
        phi=phi,
        A_e=A_e,
        f_e=f_e,
        phi_s=phi_s,
        delta_e=delta_e,
        delta_phase=delta_phase,
        s_roll=s_roll,
    )

    exponent = D + F

    # Guard against numerical overflow during future scans.
    if np.any(np.abs(exponent) > 700.0):
        raise FloatingPointError(
            "Deformation exponent is numerically unsafe."
        )

    return U_base * np.exp(exponent)


def potential(phi, V0=1.0, **kwargs):
    """
    Physical potential:

        V(phi) = V0 * U(phi)
    """
    if V0 <= 0:
        raise ValueError("V0 must be positive.")

    return V0 * generic_shape(phi, **kwargs)
