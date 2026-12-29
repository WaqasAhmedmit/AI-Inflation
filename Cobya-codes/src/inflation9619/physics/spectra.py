"""
Exact primordial spectra and observables for ML-Inflation.

The spectrum is evaluated on a logarithmic grid in

    q = k/k_*

around the pivot q=1.

A local polynomial fit to

    ln P_R versus ln(k/k_*)

is used to extract

    n_s - 1 = d ln P_R / d ln k
    alpha_s = d^2 ln P_R / d(ln k)^2

at the pivot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .perturbations import (
    evolve_scalar_mode,
    evolve_tensor_mode,
    scalar_power,
    tensor_power,
)


class SpectrumError(RuntimeError):
    """Raised when primordial-spectrum reconstruction fails."""


@dataclass
class PrimordialSpectrum:
    q: np.ndarray
    k: np.ndarray
    P_R: np.ndarray
    P_t: np.ndarray

    @property
    def lnq(self):
        return np.log(self.q)


def logarithmic_q_grid(
    q_min=0.25,
    q_max=4.0,
    n_modes=17,
):
    """
    Symmetric logarithmic sampling around q=1.

    For odd n_modes and reciprocal bounds, q=1 occurs exactly.
    """
    if q_min <= 0.0:
        raise ValueError("q_min must be positive.")

    if q_max <= q_min:
        raise ValueError("q_max must exceed q_min.")

    if int(n_modes) < 5:
        raise ValueError(
            "At least five modes are required."
        )

    return np.exp(
        np.linspace(
            np.log(q_min),
            np.log(q_max),
            int(n_modes),
        )
    )


def compute_primordial_spectrum(
    background,
    q_values=None,
    x_initial=80.0,
    x_final=1e-5,
    rtol=1e-9,
    atol=1e-11,
    max_step=0.02,
):
    """
    Compute exact scalar and tensor spectra.

    NOTE
    ----
    This deliberately prioritizes validation over speed.
    ML production will later use a cheaper hierarchy and caching.
    """

    if q_values is None:
        q_values = logarithmic_q_grid()

    q_values = np.asarray(
        q_values,
        dtype=float,
    )

    if np.any(q_values <= 0.0):
        raise ValueError(
            "All q values must be positive."
        )

    order = np.argsort(q_values)
    q_values = q_values[order]

    PR = []
    PT = []
    kvals = []

    for q in q_values:

        scalar = evolve_scalar_mode(
            background,
            q=float(q),
            x_initial=x_initial,
            x_final=x_final,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
        )

        tensor = evolve_tensor_mode(
            background,
            q=float(q),
            x_initial=x_initial,
            x_final=x_final,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
        )

        PR.append(
            scalar_power(scalar)
        )

        PT.append(
            tensor_power(tensor)
        )

        kvals.append(
            scalar.k
        )

    return PrimordialSpectrum(
        q=q_values,
        k=np.asarray(kvals),
        P_R=np.asarray(PR),
        P_t=np.asarray(PT),
    )


def pivot_index(spectrum):
    """
    Return index of q closest to one.
    """
    return int(
        np.argmin(
            np.abs(
                np.log(spectrum.q)
            )
        )
    )


def fit_scalar_spectrum(
    spectrum,
    polynomial_order=3,
):
    """
    Fit

        ln(P_R) = c0 + c1 x + c2 x^2 + c3 x^3 + ...

    where
        x = ln(k/k_*) = ln(q).

    Therefore

        n_s - 1 = c1
        alpha_s = 2 c2

    at x=0.
    """

    x = np.log(spectrum.q)
    y = np.log(spectrum.P_R)

    order = int(polynomial_order)

    if order < 2:
        raise ValueError(
            "polynomial_order must be >= 2."
        )

    if len(x) <= order:
        raise ValueError(
            "Need more modes than polynomial coefficients."
        )

    # np.polynomial.polynomial.polyfit returns
    # coefficients in ascending order.
    coeff = np.polynomial.polynomial.polyfit(
        x,
        y,
        deg=order,
    )

    lnAs_unit = coeff[0]
    ns = 1.0 + coeff[1]
    alpha_s = 2.0 * coeff[2]

    return {
        "coefficients": coeff,
        "lnAs_unit_fit": float(lnAs_unit),
        "As_unit_fit": float(np.exp(lnAs_unit)),
        "ns": float(ns),
        "alpha_s": float(alpha_s),
    }


def exact_observables(
    spectrum,
    polynomial_order=3,
):
    """
    Return exact primordial observables at the pivot.
    """

    fit = fit_scalar_spectrum(
        spectrum,
        polynomial_order=polynomial_order,
    )

    i = pivot_index(spectrum)

    q_pivot = float(
        spectrum.q[i]
    )

    if abs(np.log(q_pivot)) > 1e-8:
        raise SpectrumError(
            "Spectrum grid does not contain q=1 "
            "closely enough for direct pivot evaluation."
        )

    PR_pivot = float(
        spectrum.P_R[i]
    )

    PT_pivot = float(
        spectrum.P_t[i]
    )

    r = PT_pivot / PR_pivot

    return {
        **fit,
        "q_pivot": q_pivot,
        "P_R_pivot_unit": PR_pivot,
        "P_t_pivot_unit": PT_pivot,
        "r": float(r),
    }


def amplitude_normalization(
    P_R_pivot_unit,
    As_target=2.1e-9,
):
    """
    Determine V0 from the unit-normalization scalar spectrum.

    For fixed dimensionless potential shape U(phi),

        P_R proportional to V0,

    so

        V0 = As_target / P_R(V0=1).
    """

    P_R_pivot_unit = float(
        P_R_pivot_unit
    )

    As_target = float(
        As_target
    )

    if P_R_pivot_unit <= 0.0:
        raise ValueError(
            "P_R_pivot_unit must be positive."
        )

    if As_target <= 0.0:
        raise ValueError(
            "As_target must be positive."
        )

    return As_target / P_R_pivot_unit
