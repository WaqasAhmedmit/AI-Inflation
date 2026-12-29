"""
Smooth generic deformations for Project 9619.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.chebyshev import chebval


def mapped_field(phi, phi_min, phi_max):
    """
    Map phi in [phi_min, phi_max] to x in [-1, 1].
    """
    if phi_max <= phi_min:
        raise ValueError("phi_max must be greater than phi_min.")

    phi = np.asarray(phi, dtype=float)

    return (
        2.0 * (phi - phi_min) / (phi_max - phi_min)
        - 1.0
    )


def chebyshev_deformation(
    phi,
    coefficients,
    phi_min,
    phi_max,
):
    """
    D(phi) = sum_{n=1}^N c_n T_n[x(phi)].

    The constant T_0 coefficient is deliberately zero because
    the overall normalization belongs to V0.
    """
    x = mapped_field(phi, phi_min, phi_max)

    coefficients = np.asarray(coefficients, dtype=float)

    # chebval expects [c0, c1, ..., cN]
    full_coeffs = np.concatenate(([0.0], coefficients))

    return chebval(x, full_coeffs)


def end_window(phi, phi_s, delta_e, s_roll):
    """
    W(phi) = 1/2 [1 + s_roll*tanh((phi-phi_s)/delta_e)]
    """
    if delta_e <= 0:
        raise ValueError("delta_e must be positive.")

    if s_roll not in (-1, +1):
        raise ValueError("s_roll must be either -1 or +1.")

    phi = np.asarray(phi, dtype=float)

    return 0.5 * (
        1.0
        + s_roll
        * np.tanh((phi - phi_s) / delta_e)
    )


def end_feature(
    phi,
    A_e=0.0,
    f_e=1.0,
    phi_s=0.0,
    delta_e=1.0,
    delta_phase=0.0,
    s_roll=-1,
):
    """
    F_end(phi) =
        W(phi) * A_e *
        sin((phi-phi_s)/f_e + delta_phase)
    """
    phi = np.asarray(phi, dtype=float)

    if A_e == 0.0:
        return np.zeros_like(phi)

    if f_e <= 0:
        raise ValueError("f_e must be positive.")

    W = end_window(
        phi=phi,
        phi_s=phi_s,
        delta_e=delta_e,
        s_roll=s_roll,
    )

    phase = (
        (phi - phi_s) / f_e
        + delta_phase
    )

    return W * A_e * np.sin(phase)
