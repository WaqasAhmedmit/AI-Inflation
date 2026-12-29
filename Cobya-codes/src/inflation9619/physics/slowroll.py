"""
Fast slow-roll screening for Project 9619.

This module is for inexpensive screening only.
Final candidates must be checked with exact background and
Mukhanov-Sasaki evolution.
"""

from __future__ import annotations

import numpy as np

from .derivatives import (
    first_derivative,
    second_derivative,
)


def epsilon_V(U, phi):
    value = float(U(phi))

    if not np.isfinite(value) or value <= 0:
        return np.inf

    dU = first_derivative(U, phi)

    return 0.5 * (dU / value) ** 2


def eta_V(U, phi):
    value = float(U(phi))

    if not np.isfinite(value) or value <= 0:
        return np.inf

    ddU = second_derivative(U, phi)

    return ddU / value


def slowroll_observables(U, phi_star):
    eps = epsilon_V(U, phi_star)
    eta = eta_V(U, phi_star)

    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps

    return {
        "epsilon_V": eps,
        "eta_V": eta,
        "ns_sr": ns,
        "r_sr": r,
    }
