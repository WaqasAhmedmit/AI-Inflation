"""
Exact homogeneous background solver for ML-Inflation.

Reduced Planck units:
    M_pl = 1

Independent variable:
    N = ln(a)

Variables:
    phi
    p = dphi/dN

Exact canonical equations:
    dphi/dN = p

    dp/dN = -(3 - epsilon_H) *
             [p + d ln(U)/dphi]

with
    epsilon_H = p^2 / 2

and
    H^2 = V0 U / (3 - epsilon_H).

Inflation ends dynamically at epsilon_H = 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .derivatives import first_derivative


class BackgroundError(RuntimeError):
    """Invalid or unsuccessful inflationary background."""


class InflationNotEnded(BackgroundError):
    """
    The trajectory remained inflationary until N_max.

    This is different from a numerical failure: it means that the
    starting point generates at least N_max e-folds.
    """


@dataclass
class BackgroundSolution:
    N: np.ndarray
    phi: np.ndarray
    p: np.ndarray
    epsilon_H: np.ndarray
    N_end: float
    phi_end: float
    p_end: float

    def phi_at(self, N_value):
        spline = CubicSpline(self.N, self.phi)
        return float(spline(N_value))

    def p_at(self, N_value):
        spline = CubicSpline(self.N, self.p)
        return float(spline(N_value))

    def epsilon_at(self, N_value):
        p = self.p_at(N_value)
        return 0.5 * p * p


def dlnU_dphi(U, phi):
    """
    d ln(U)/dphi = U_phi/U.
    """
    value = float(U(phi))

    if not np.isfinite(value) or value <= 0.0:
        raise BackgroundError(
            f"Invalid potential U={value} at phi={phi}."
        )

    derivative = float(first_derivative(U, phi))

    if not np.isfinite(derivative):
        raise BackgroundError(
            f"Non-finite U_phi at phi={phi}."
        )

    return derivative / value


def epsilon_H_from_p(p):
    return 0.5 * np.asarray(p, dtype=float) ** 2


def slowroll_attractor_velocity(U, phi):
    """
    Initial attractor estimate.

    Used only before the pre-pivot relaxation buffer.
    """
    return -dlnU_dphi(U, phi)


def background_rhs(N, y, U):
    phi, p = y

    eps_H = 0.5 * p * p

    if not np.isfinite(eps_H):
        raise BackgroundError(
            "Non-finite epsilon_H encountered."
        )

    if eps_H >= 3.0:
        raise BackgroundError(
            "Trajectory reached epsilon_H >= 3."
        )

    slope = dlnU_dphi(U, phi)

    dphi_dN = p

    dp_dN = -(3.0 - eps_H) * (
        p + slope
    )

    return np.array(
        [dphi_dN, dp_dN],
        dtype=float,
    )


def integrate_background(
    U,
    phi_initial,
    p_initial=None,
    N_max=200.0,
    rtol=1e-10,
    atol=1e-12,
    max_step=0.05,
):
    """
    Integrate until epsilon_H = 1.

    Raises InflationNotEnded if the trajectory is still inflationary
    at N_max.
    """
    phi_initial = float(phi_initial)

    if p_initial is None:
        p_initial = slowroll_attractor_velocity(
            U,
            phi_initial,
        )

    p_initial = float(p_initial)

    eps_initial = 0.5 * p_initial**2

    if not np.isfinite(eps_initial):
        raise BackgroundError(
            "Initial epsilon_H is non-finite."
        )

    if eps_initial >= 1.0:
        raise BackgroundError(
            "Initial point is not inflationary."
        )

    def rhs(N, y):
        return background_rhs(N, y, U)

    def end_event(N, y):
        return 0.5 * y[1] ** 2 - 1.0

    end_event.terminal = True
    end_event.direction = +1

    sol = solve_ivp(
        rhs,
        (0.0, float(N_max)),
        np.array(
            [phi_initial, p_initial],
            dtype=float,
        ),
        method="DOP853",
        events=end_event,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        dense_output=False,
    )

    if not sol.success:
        raise BackgroundError(
            "Background integration failed: "
            + sol.message
        )

    if len(sol.t_events[0]) == 0:

        eps_final = 0.5 * sol.y[1, -1] ** 2

        if (
            np.isfinite(eps_final)
            and eps_final < 1.0
        ):
            raise InflationNotEnded(
                f"Inflation still active at N_max={N_max}."
            )

        raise BackgroundError(
            "No valid epsilon_H=1 end event found."
        )

    N = np.asarray(sol.t)
    phi = np.asarray(sol.y[0])
    p = np.asarray(sol.y[1])

    eps_H = epsilon_H_from_p(p)

    N_end = float(sol.t_events[0][0])

    # solve_ivp includes the terminal event as the final point.
    phi_end = float(phi[-1])
    p_end = float(p[-1])

    return BackgroundSolution(
        N=N,
        phi=phi,
        p=p,
        epsilon_H=eps_H,
        N_end=N_end,
        phi_end=phi_end,
        p_end=p_end,
    )


def total_efolds_from_phi(
    U,
    phi_initial,
    N_max=200.0,
):
    sol = integrate_background(
        U,
        phi_initial=phi_initial,
        N_max=N_max,
    )

    return sol.N_end


def _efold_objective(
    U,
    phi,
    target,
    N_max,
):
    """
    Objective for initial-field root finding.

    If inflation survives until N_max and target < N_max, then the
    objective is known to be positive even though the exact end time
    has not been computed.
    """
    try:
        N_total = total_efolds_from_phi(
            U,
            phi,
            N_max=N_max,
        )

        return N_total - target

    except InflationNotEnded:

        if N_max <= target:
            raise BackgroundError(
                "N_max must exceed the target e-fold count."
            )

        # We know N_total > N_max > target.
        return N_max - target


def find_exact_initial_phi(
    U,
    phi_lo,
    phi_hi,
    target_total_efolds,
    N_max=200.0,
    n_scan=60,
):
    """
    Automatically locate a valid field bracket and solve for the
    initial field giving target_total_efolds.

    This avoids requiring both user-supplied interval endpoints to
    have completed inflation before N_max.
    """
    target = float(target_total_efolds)

    if target <= 0.0:
        raise ValueError(
            "target_total_efolds must be positive."
        )

    if N_max <= target:
        raise ValueError(
            "N_max must exceed target_total_efolds."
        )

    if phi_hi <= phi_lo:
        raise ValueError(
            "phi_hi must exceed phi_lo."
        )

    grid = np.linspace(
        float(phi_lo),
        float(phi_hi),
        int(n_scan),
    )

    valid = []

    for phi in grid:
        try:
            value = _efold_objective(
                U,
                phi,
                target,
                N_max,
            )

            if np.isfinite(value):
                valid.append(
                    (float(phi), float(value))
                )

        except BackgroundError:
            continue

    if len(valid) < 2:
        raise BackgroundError(
            "Could not construct a valid exact-e-fold bracket."
        )

    bracket = None

    for (x1, f1), (x2, f2) in zip(
        valid[:-1],
        valid[1:],
    ):
        if f1 == 0.0:
            return x1

        if f2 == 0.0:
            return x2

        if f1 * f2 < 0.0:
            bracket = (x1, x2)
            break

    if bracket is None:
        f_values = [x[1] for x in valid]

        raise BackgroundError(
            "Target exact e-fold count is not bracketed "
            "inside the requested field domain. "
            f"Objective range = "
            f"[{min(f_values):+.6e}, "
            f"{max(f_values):+.6e}]"
        )

    a, b = bracket

    def objective(phi):
        return _efold_objective(
            U,
            phi,
            target,
            N_max,
        )

    return float(
        brentq(
            objective,
            a,
            b,
            xtol=1e-10,
            rtol=1e-10,
            maxiter=100,
        )
    )


def solve_exact_background(
    U,
    N_star=55.0,
    buffer_efolds=10.0,
    phi_lo=1.0,
    phi_hi=8.0,
    N_max=200.0,
):
    """
    Solve an exact trajectory containing

        N_star + buffer_efolds

    e-folds.

    The pivot is then identified retrospectively as

        N_pivot = N_end - N_star.

    The buffer allows the approximate initial velocity to relax onto
    the exact dynamical attractor before the pivot is evaluated.
    """
    N_star = float(N_star)
    buffer_efolds = float(buffer_efolds)

    if N_star <= 0.0:
        raise ValueError(
            "N_star must be positive."
        )

    if buffer_efolds < 0.0:
        raise ValueError(
            "buffer_efolds cannot be negative."
        )

    target_total = (
        N_star + buffer_efolds
    )

    phi_initial = find_exact_initial_phi(
        U=U,
        phi_lo=phi_lo,
        phi_hi=phi_hi,
        target_total_efolds=target_total,
        N_max=N_max,
    )

    p_initial = slowroll_attractor_velocity(
        U,
        phi_initial,
    )

    sol = integrate_background(
        U=U,
        phi_initial=phi_initial,
        p_initial=p_initial,
        N_max=N_max,
    )

    N_pivot = sol.N_end - N_star

    if N_pivot < 0.0:
        raise BackgroundError(
            "Trajectory is shorter than N_star."
        )

    phi_pivot = sol.phi_at(N_pivot)
    p_pivot = sol.p_at(N_pivot)

    eps_pivot = 0.5 * p_pivot**2
    eps_end = 0.5 * sol.p_end**2

    return {
        "solution": sol,
        "phi_initial": phi_initial,
        "p_initial": p_initial,
        "N_total": sol.N_end,
        "N_pivot": N_pivot,
        "phi_pivot": phi_pivot,
        "p_pivot": p_pivot,
        "epsilon_H_pivot": eps_pivot,
        "phi_end": sol.phi_end,
        "p_end": sol.p_end,
        "epsilon_H_end": eps_end,
    }
