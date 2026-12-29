"""
Exact scalar and tensor primordial perturbations for ML-Inflation.

The modes are evolved directly in e-fold time N = ln(a).

Scalar:
    R_NN + (3 - eps1 + eps2) R_N + x^2 R = 0

Tensor, one polarization:
    h_NN + (3 - eps1) h_N + x^2 h = 0

where
    x = k/(aH).

Reduced Planck units M_pl = 1.

Bunch-Davies initial conditions are imposed deep inside the horizon.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .background import BackgroundError
from .hubble import epsilon2, Hubble


class PerturbationError(RuntimeError):
    """Raised when primordial-mode evolution fails."""


@dataclass
class ModeSolution:
    N: np.ndarray
    mode: np.ndarray
    mode_N: np.ndarray
    x: np.ndarray
    N_start: float
    N_cross: float
    N_stop: float
    k: float
    kind: str

    @property
    def final_mode(self):
        return self.mode[-1]


class BackgroundInterpolator:
    """
    Smooth representation of the exact homogeneous background.

    We set

        a(N_pivot) = 1,

    so that the pivot mode is

        k_* = H_*.

    Other modes are specified through q = k/k_*.
    """

    def __init__(self, U, exact_result, V0=1.0):

        self.U = U
        self.V0 = float(V0)

        if self.V0 <= 0.0:
            raise ValueError("V0 must be positive.")

        sol = exact_result["solution"]

        self.N = np.asarray(sol.N, dtype=float)
        self.phi = np.asarray(sol.phi, dtype=float)
        self.p = np.asarray(sol.p, dtype=float)

        self.N_pivot = float(
            exact_result["N_pivot"]
        )

        self.N_end = float(
            exact_result["N_total"]
        )

        self._phi_spline = CubicSpline(
            self.N,
            self.phi,
        )

        self._p_spline = CubicSpline(
            self.N,
            self.p,
        )

        self.phi_pivot = self.phi_at(
            self.N_pivot
        )

        self.p_pivot = self.p_at(
            self.N_pivot
        )

        self.H_pivot = self.H_at(
            self.N_pivot
        )

        # Since a_* = 1:
        self.k_pivot = self.H_pivot

    def phi_at(self, N):
        return float(self._phi_spline(N))

    def p_at(self, N):
        return float(self._p_spline(N))

    def epsilon1_at(self, N):
        p = self.p_at(N)
        return 0.5 * p * p

    def epsilon2_at(self, N):
        return float(
            epsilon2(
                self.U,
                self.phi_at(N),
                self.p_at(N),
            )
        )

    def H_at(self, N):
        return float(
            Hubble(
                self.U,
                self.phi_at(N),
                self.p_at(N),
                V0=self.V0,
            )
        )

    def a_at(self, N):
        return np.exp(
            float(N) - self.N_pivot
        )

    def x_at(self, N, k):
        """
        x = k/(aH).
        """
        return float(k) / (
            self.a_at(N)
            * self.H_at(N)
        )

    def k_from_ratio(self, q):
        """
        q = k/k_*.
        """
        q = float(q)

        if q <= 0.0:
            raise ValueError(
                "k/k_* must be positive."
            )

        return q * self.k_pivot


def find_N_for_x(
    background,
    k,
    x_target,
    N_lo=None,
    N_hi=None,
):
    """
    Find N such that

        k/(aH) = x_target.
    """

    if x_target <= 0.0:
        raise ValueError(
            "x_target must be positive."
        )

    if N_lo is None:
        N_lo = background.N[0]

    if N_hi is None:
        N_hi = background.N_end

    def f(N):
        return (
            background.x_at(N, k)
            - x_target
        )

    f_lo = f(N_lo)
    f_hi = f(N_hi)

    if not (
        np.isfinite(f_lo)
        and np.isfinite(f_hi)
    ):
        raise PerturbationError(
            "Non-finite horizon-ratio bracket."
        )

    if f_lo * f_hi > 0.0:
        raise PerturbationError(
            f"x={x_target} is not bracketed "
            f"between N={N_lo} and N={N_hi}. "
            f"x_lo={background.x_at(N_lo, k):.6e}, "
            f"x_hi={background.x_at(N_hi, k):.6e}"
        )

    return float(
        brentq(
            f,
            N_lo,
            N_hi,
            xtol=1e-12,
            rtol=1e-12,
        )
    )


def scalar_bd_initial_conditions(
    background,
    N_start,
    k,
):
    """
    Bunch-Davies scalar initial conditions.

    Canonical variable:
        v_k = z R_k

    with
        z = a * sqrt(2 epsilon1)
          = a * |p|.

    Deep inside the horizon:
        v_k = exp(-ik tau)/sqrt(2k).

    The arbitrary initial phase is set to zero because the final
    power spectrum depends only on |R_k|.

    In N-time:
        R_N/R = -i x - d ln(z)/dN

    and
        d ln(z)/dN = 1 + epsilon2/2.
    """

    a = background.a_at(N_start)

    eps1 = background.epsilon1_at(
        N_start
    )

    eps2 = background.epsilon2_at(
        N_start
    )

    if eps1 <= 0.0:
        raise PerturbationError(
            "epsilon1 must be positive for scalar BD initialization."
        )

    z = a * np.sqrt(2.0 * eps1)

    x = background.x_at(
        N_start,
        k,
    )

    R0 = (
        1.0
        / np.sqrt(2.0 * k)
        / z
    ) + 0.0j

    R_N0 = (
        -1j * x
        - 1.0
        - 0.5 * eps2
    ) * R0

    return R0, R_N0


def tensor_bd_initial_conditions(
    background,
    N_start,
    k,
):
    """
    Bunch-Davies initial conditions for one tensor polarization.

    With reduced Planck mass M_pl=1, the canonical tensor variable is

        v_lambda = a h_lambda / 2.

    Therefore

        h_lambda = 2 v_lambda/a

    and for
        v_lambda = exp(-ik tau)/sqrt(2k),

    we obtain
        h = sqrt(2/k)/a

    up to an irrelevant phase.

    Also:
        h_N/h = -1 - i x.
    """

    a = background.a_at(N_start)

    x = background.x_at(
        N_start,
        k,
    )

    h0 = (
        np.sqrt(2.0 / k)
        / a
    ) + 0.0j

    h_N0 = (
        -1.0
        - 1j * x
    ) * h0

    return h0, h_N0


def _complex_to_real(y, yN):
    return np.array(
        [
            y.real,
            y.imag,
            yN.real,
            yN.imag,
        ],
        dtype=float,
    )


def _real_to_complex(Y):
    y = Y[0] + 1j * Y[1]
    yN = Y[2] + 1j * Y[3]
    return y, yN


def evolve_scalar_mode(
    background,
    q=1.0,
    x_initial=80.0,
    x_final=1.0e-5,
    rtol=1e-9,
    atol=1e-11,
    max_step=0.02,
):
    """
    Evolve one scalar curvature mode.

    q = k/k_*.
    """

    k = background.k_from_ratio(q)

    N_start = find_N_for_x(
        background,
        k,
        x_initial,
    )

    N_cross = find_N_for_x(
        background,
        k,
        1.0,
    )

    try:
        N_stop = find_N_for_x(
            background,
            k,
            x_final,
            N_lo=N_cross,
            N_hi=background.N_end,
        )
    except PerturbationError:
        # If x_final is not reached before inflation ends,
        # evolve to the end.
        N_stop = background.N_end

    R0, RN0 = scalar_bd_initial_conditions(
        background,
        N_start,
        k,
    )

    Y0 = _complex_to_real(
        R0,
        RN0,
    )

    def rhs(N, Y):

        R, RN = _real_to_complex(Y)

        eps1 = background.epsilon1_at(N)
        eps2 = background.epsilon2_at(N)
        x = background.x_at(N, k)

        RNN = (
            -(3.0 - eps1 + eps2) * RN
            - x * x * R
        )

        return _complex_to_real(
            RN,
            RNN,
        )

    sol = solve_ivp(
        rhs,
        (N_start, N_stop),
        Y0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )

    if not sol.success:
        raise PerturbationError(
            "Scalar mode integration failed: "
            + sol.message
        )

    mode = (
        sol.y[0]
        + 1j * sol.y[1]
    )

    mode_N = (
        sol.y[2]
        + 1j * sol.y[3]
    )

    x = np.array(
        [
            background.x_at(N, k)
            for N in sol.t
        ]
    )

    return ModeSolution(
        N=sol.t,
        mode=mode,
        mode_N=mode_N,
        x=x,
        N_start=N_start,
        N_cross=N_cross,
        N_stop=N_stop,
        k=k,
        kind="scalar",
    )


def evolve_tensor_mode(
    background,
    q=1.0,
    x_initial=80.0,
    x_final=1.0e-5,
    rtol=1e-9,
    atol=1e-11,
    max_step=0.02,
):
    """
    Evolve one tensor polarization.
    """

    k = background.k_from_ratio(q)

    N_start = find_N_for_x(
        background,
        k,
        x_initial,
    )

    N_cross = find_N_for_x(
        background,
        k,
        1.0,
    )

    try:
        N_stop = find_N_for_x(
            background,
            k,
            x_final,
            N_lo=N_cross,
            N_hi=background.N_end,
        )
    except PerturbationError:
        N_stop = background.N_end

    h0, hN0 = tensor_bd_initial_conditions(
        background,
        N_start,
        k,
    )

    Y0 = _complex_to_real(
        h0,
        hN0,
    )

    def rhs(N, Y):

        h, hN = _real_to_complex(Y)

        eps1 = background.epsilon1_at(N)
        x = background.x_at(N, k)

        hNN = (
            -(3.0 - eps1) * hN
            - x * x * h
        )

        return _complex_to_real(
            hN,
            hNN,
        )

    sol = solve_ivp(
        rhs,
        (N_start, N_stop),
        Y0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )

    if not sol.success:
        raise PerturbationError(
            "Tensor mode integration failed: "
            + sol.message
        )

    mode = (
        sol.y[0]
        + 1j * sol.y[1]
    )

    mode_N = (
        sol.y[2]
        + 1j * sol.y[3]
    )

    x = np.array(
        [
            background.x_at(N, k)
            for N in sol.t
        ]
    )

    return ModeSolution(
        N=sol.t,
        mode=mode,
        mode_N=mode_N,
        x=x,
        N_start=N_start,
        N_cross=N_cross,
        N_stop=N_stop,
        k=k,
        kind="tensor",
    )


def scalar_power(mode_solution):
    """
    P_R(k) = k^3/(2 pi^2) |R_k|^2.
    """
    k = mode_solution.k
    R = mode_solution.final_mode

    return (
        k**3
        / (2.0 * np.pi**2)
        * abs(R)**2
    )


def tensor_power(mode_solution):
    """
    Total tensor power including two polarizations:

        P_t = k^3/pi^2 |h_lambda|^2.
    """
    k = mode_solution.k
    h = mode_solution.final_mode

    return (
        k**3
        / np.pi**2
        * abs(h)**2
    )
