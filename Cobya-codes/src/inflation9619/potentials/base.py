"""
Base dimensionless inflationary potentials for Project 9619.

Convention
----------
M_pl(reduced) = 1

The physical potential is

    V(phi) = V0 * U(phi)

where U(phi) is dimensionless.
"""

from __future__ import annotations

import numpy as np


def starobinsky(phi):
    """Starobinsky potential shape."""
    phi = np.asarray(phi, dtype=float)
    a = np.sqrt(2.0 / 3.0)
    return (1.0 - np.exp(-a * phi)) ** 2


def e_model(phi, alpha=1.0, n=1.0):
    """
    E-model alpha-attractor.

    U = |1 - exp[-sqrt(2/(3 alpha)) phi]|^(2 n)
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive.")
    if n <= 0:
        raise ValueError("n must be positive.")

    phi = np.asarray(phi, dtype=float)
    a = np.sqrt(2.0 / (3.0 * alpha))
    return np.abs(1.0 - np.exp(-a * phi)) ** (2.0 * n)


def t_model(phi, alpha=1.0, n=1.0):
    """
    T-model alpha-attractor.

    U = |tanh(phi / sqrt(6 alpha))|^(2 n)
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive.")
    if n <= 0:
        raise ValueError("n must be positive.")

    phi = np.asarray(phi, dtype=float)
    arg = phi / np.sqrt(6.0 * alpha)
    return np.abs(np.tanh(arg)) ** (2.0 * n)


def natural(phi, f=5.0):
    """
    Natural inflation.

    U = 1 + cos(phi/f)

    Intended branch:
        0 < phi < pi*f
    """
    if f <= 0:
        raise ValueError("f must be positive.")

    phi = np.asarray(phi, dtype=float)
    return 1.0 + np.cos(phi / f)


def hilltop(phi, mu=10.0, p=2.0):
    """
    Hilltop implementation used in the project notes.

    U = |1 - (phi/mu)^p|^2

    Intended branch:
        0 < phi < mu
    """
    if mu <= 0:
        raise ValueError("mu must be positive.")
    if p <= 0:
        raise ValueError("p must be positive.")

    phi = np.asarray(phi, dtype=float)
    return np.abs(1.0 - (phi / mu) ** p) ** 2


def monomial(phi, mu=1.0, p=2.0):
    """
    Monomial potential.

    U = (phi/mu)^p

    Intended branch:
        phi > 0
    """
    if mu <= 0:
        raise ValueError("mu must be positive.")
    if p <= 0:
        raise ValueError("p must be positive.")

    phi = np.asarray(phi, dtype=float)

    if np.any(phi < 0) and not float(p).is_integer():
        raise ValueError(
            "Negative phi with non-integer p would give a non-real potential."
        )

    return (phi / mu) ** p


def reconstructed(phi):
    """
    Fully reconstructed option.

    U_base = 1
    """
    phi = np.asarray(phi, dtype=float)
    return np.ones_like(phi, dtype=float)


BASE_MODELS = {
    "starobinsky": starobinsky,
    "e_model": e_model,
    "t_model": t_model,
    "natural": natural,
    "hilltop": hilltop,
    "monomial": monomial,
    "reconstructed": reconstructed,
}


def evaluate_base(name, phi, **params):
    """Evaluate one named base potential."""
    key = name.lower()

    if key not in BASE_MODELS:
        raise ValueError(
            f"Unknown base model '{name}'. "
            f"Available models: {list(BASE_MODELS)}"
        )

    return BASE_MODELS[key](phi, **params)
