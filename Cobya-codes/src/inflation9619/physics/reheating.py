"""
Reheating utilities for ML-Inflation.

Reduced Planck units are used internally:

    M_pl = 1.

For a canonical scalar field, inflation ends at

    epsilon_H = 1.

At that point

    rho_end = 3 H_end^2 = (3/2) V_end.

The constant-w reheating parameterization is

    rho_re = rho_end exp[-3(1+w_re) N_re]

and

    T_re = [30 rho_re / (pi^2 g_*)]^(1/4)

in reduced Planck units.

Conversion to GeV uses the reduced Planck mass.
"""

from __future__ import annotations

import numpy as np


MPL_REDUCED_GEV = 2.435e18


class ReheatingError(RuntimeError):
    """Raised when reheating parameters are physically invalid."""


def rho_end_from_potential(
    V_end,
):
    """
    Exact canonical-scalar result at epsilon_H = 1:

        rho_end = (3/2) V_end.
    """

    V_end = float(V_end)

    if not np.isfinite(V_end):
        raise ReheatingError(
            "V_end must be finite."
        )

    if V_end <= 0.0:
        raise ReheatingError(
            "V_end must be positive."
        )

    return 1.5 * V_end


def rho_reheating(
    rho_end,
    N_re,
    w_re,
):
    """
    Energy density after N_re reheating e-folds.
    """

    rho_end = float(rho_end)
    N_re = float(N_re)
    w_re = float(w_re)

    if rho_end <= 0.0:
        raise ReheatingError(
            "rho_end must be positive."
        )

    if N_re < 0.0:
        raise ReheatingError(
            "N_re cannot be negative."
        )

    if w_re <= -1.0:
        raise ReheatingError(
            "w_re must exceed -1."
        )

    return rho_end * np.exp(
        -3.0 * (1.0 + w_re) * N_re
    )


def reheating_temperature_planck(
    rho_re,
    g_star=106.75,
):
    """
    Reheating temperature in reduced Planck units.
    """

    rho_re = float(rho_re)
    g_star = float(g_star)

    if rho_re <= 0.0:
        raise ReheatingError(
            "rho_re must be positive."
        )

    if g_star <= 0.0:
        raise ReheatingError(
            "g_star must be positive."
        )

    return (
        30.0
        * rho_re
        / (
            np.pi**2
            * g_star
        )
    ) ** 0.25


def planck_temperature_to_GeV(
    T_planck,
):
    """
    Convert reduced-Planck-unit temperature to GeV.
    """

    T_planck = float(T_planck)

    if T_planck < 0.0:
        raise ReheatingError(
            "Temperature cannot be negative."
        )

    return (
        T_planck
        * MPL_REDUCED_GEV
    )


def reheating_temperature(
    rho_end,
    N_re,
    w_re,
    g_star=106.75,
):
    """
    Convenience wrapper returning reheating quantities.
    """

    rho_re = rho_reheating(
        rho_end=rho_end,
        N_re=N_re,
        w_re=w_re,
    )

    T_planck = reheating_temperature_planck(
        rho_re=rho_re,
        g_star=g_star,
    )

    T_GeV = planck_temperature_to_GeV(
        T_planck
    )

    return {
        "rho_end": float(rho_end),
        "rho_re": float(rho_re),
        "N_re": float(N_re),
        "w_re": float(w_re),
        "g_star": float(g_star),
        "T_re_planck": float(T_planck),
        "T_re_GeV": float(T_GeV),
    }


def passes_BBN_temperature(
    T_re_GeV,
    Tmin_MeV=10.0,
):
    """
    Conservative reheating-temperature screen.

    Default:
        T_re > 10 MeV.
    """

    Tmin_GeV = (
        float(Tmin_MeV)
        * 1.0e-3
    )

    return float(T_re_GeV) > Tmin_GeV
