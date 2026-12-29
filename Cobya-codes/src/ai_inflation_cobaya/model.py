"""
Fixed AI-selected BEST MODEL.

All inflationary shape parameters are FIXED.
They are not MCMC parameters in the first Cobaya analysis.

Reduced Planck units:
    M_pl = 1
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.chebyshev import chebval


# ============================================================
# Fixed BEST MODEL parameters
# ============================================================

PHI0 = 0.0
MU = 1.0

Q = 3.584747565

CHEBYSHEV_COEFFS = np.array([0.362164285, 0.992805191, -0.96756829, -0.874877078, 0.375939983, 0.067651459], dtype=float)

A_E = -0.047024057
F_E = 0.170926703
PHI_S = 1.78657079
DELTA_E = 0.423660122
DELTA_PHASE = 1.23272501

N_STAR = 61.3068602

V0 = 1.04575241e-13  # New 2026 benchmark, Table I

K_PIVOT = 0.05
AS_REF = 2.1e-09


# Exact supplied predictions
NS_EXACT = 0.9739255899
ALPHA_S_EXACT = -0.00127588862
R_EXACT = 0.00121954554

PHI_STAR_EXACT = 7.361431581
PHI_END_EXACT = 1.903711529


# ============================================================
# Field mapping
#
# Handoff:
#       x(phi) = 2 phi / 30 - 1
# ============================================================

def x_of_phi(phi):
    phi = np.asarray(phi, dtype=float)
    return 2.0 * phi / 30.0 - 1.0


# ============================================================
# Base potential
# ============================================================

def U_base(phi):
    """
    Generalized monomial base:

        [ ((phi - phi0)^2 / mu^2) ]^(q/2)

    Equivalent to |(phi-phi0)/mu|^q.
    """
    phi = np.asarray(phi, dtype=float)

    z = ((phi - PHI0) ** 2) / (MU ** 2)

    return z ** (Q / 2.0)


# ============================================================
# Sixth-order Chebyshev deformation
# ============================================================

def D6(phi):
    x = x_of_phi(phi)

    # chebval expects:
    # a0 + a1*T1 + ... + a6*T6
    coeffs = np.concatenate(
        ([0.0], CHEBYSHEV_COEFFS)
    )

    return chebval(x, coeffs)


# ============================================================
# End-region window
# ============================================================

def W_end(phi):
    phi = np.asarray(phi, dtype=float)

    return 0.5 * (
        1.0
        -
        np.tanh(
            (phi - PHI_S) / DELTA_E
        )
    )


def F_end(phi):
    phi = np.asarray(phi, dtype=float)

    return (
        A_E
        * W_end(phi)
        * np.sin(
            (phi - PHI_S) / F_E
            + DELTA_PHASE
        )
    )


# ============================================================
# Complete dimensionless potential
# ============================================================

def U(phi):
    return (
        U_base(phi)
        * np.exp(
            D6(phi)
            +
            F_end(phi)
        )
    )


def V(phi):
    return V0 * U(phi)
