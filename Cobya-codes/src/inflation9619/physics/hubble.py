"""
Exact Hubble-background quantities required by the
Mukhanov-Sasaki solver.
"""

from __future__ import annotations

import numpy as np

from .background import (
    BackgroundError,
    dlnU_dphi,
)


def epsilon1(p):
    """First Hubble-flow parameter."""
    p = np.asarray(p, dtype=float)
    return 0.5 * p**2


def p_N(U, phi, p):
    """
    Exact dp/dN from the homogeneous background equation.
    """
    eps1 = 0.5 * p**2

    return -(3.0 - eps1) * (
        p + dlnU_dphi(U, phi)
    )


def epsilon2(U, phi, p):
    """
    epsilon_2 = d ln(epsilon_1)/dN = 2 p_N/p.
    """
    p = float(p)

    if abs(p) < 1e-14:
        raise BackgroundError(
            "epsilon_2 undefined because p is too close to zero."
        )

    dp = p_N(U, phi, p)

    return 2.0 * dp / p


def H_squared(U, phi, p, V0=1.0):
    """
    Exact Friedmann constraint:

        H^2 = V0 U / (3 - epsilon_1)
    """
    if V0 <= 0.0:
        raise ValueError("V0 must be positive.")

    value = float(U(phi))

    if not np.isfinite(value) or value <= 0.0:
        raise BackgroundError(
            "Potential must be finite and positive."
        )

    eps1 = 0.5 * float(p)**2

    denominator = 3.0 - eps1

    if denominator <= 0.0:
        raise BackgroundError(
            "Invalid Friedmann denominator."
        )

    return V0 * value / denominator


def Hubble(U, phi, p, V0=1.0):
    return np.sqrt(
        H_squared(
            U,
            phi,
            p,
            V0=V0,
        )
    )
