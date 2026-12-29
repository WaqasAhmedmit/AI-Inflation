"""
Slow-roll trajectory reconstruction for ML-Inflation.

Purpose
-------
Given a dimensionless potential shape U(phi), determine

    phi_end : epsilon_V(phi_end) = 1
    phi_*   : N(phi_*) = N_target

and calculate preliminary slow-roll observables.

IMPORTANT
---------
This is a fast screening layer only.
Final candidates must later be evaluated using the exact homogeneous
background and exact Mukhanov-Sasaki equations.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from .derivatives import first_derivative
from .slowroll import epsilon_V, slowroll_observables


class TrajectoryError(RuntimeError):
    """Raised when no physically usable slow-roll trajectory is found."""


def _scan_grid(phi_min, phi_max, n_grid=4000):
    if not np.isfinite(phi_min) or not np.isfinite(phi_max):
        raise ValueError("Field bounds must be finite.")

    if phi_max <= phi_min:
        raise ValueError("phi_max must exceed phi_min.")

    return np.linspace(phi_min, phi_max, int(n_grid))


def find_epsilon_crossings(
    U,
    phi_min,
    phi_max,
    n_grid=4000,
):
    """
    Find all roots of

        epsilon_V(phi) - 1 = 0

    inside the requested field interval.
    """
    grid = _scan_grid(phi_min, phi_max, n_grid)

    values = np.empty_like(grid)

    for i, phi in enumerate(grid):
        try:
            values[i] = epsilon_V(U, phi) - 1.0
        except Exception:
            values[i] = np.nan

    roots = []

    for i in range(len(grid) - 1):
        x1 = grid[i]
        x2 = grid[i + 1]
        y1 = values[i]
        y2 = values[i + 1]

        if not (np.isfinite(y1) and np.isfinite(y2)):
            continue

        if y1 == 0.0:
            roots.append(x1)
            continue

        if y1 * y2 < 0.0:
            try:
                root = brentq(
                    lambda x: epsilon_V(U, x) - 1.0,
                    x1,
                    x2,
                    xtol=1e-12,
                    rtol=1e-12,
                    maxiter=200,
                )
                roots.append(root)
            except (ValueError, RuntimeError):
                pass

    if not roots:
        return np.array([], dtype=float)

    roots = np.array(sorted(roots))

    # Remove duplicates introduced by grid/root coincidence.
    keep = [roots[0]]

    for root in roots[1:]:
        if abs(root - keep[-1]) > 1e-8:
            keep.append(root)

    return np.asarray(keep)


def find_phi_end(
    U,
    phi_min,
    phi_max,
    s_roll=-1,
    n_grid=4000,
):
    """
    Select the epsilon_V = 1 crossing appropriate for the assumed
    rolling direction.

    s_roll = -1:
        field rolls from larger phi toward smaller phi.
        The relevant end is the smallest accessible crossing.

    s_roll = +1:
        field rolls from smaller phi toward larger phi.
        The relevant end is the largest accessible crossing.

    This rule is appropriate for the monotonic branches used in the
    current base-model library. Exact background validation later
    determines the physical trajectory without relying on slow roll.
    """
    if s_roll not in (-1, +1):
        raise ValueError("s_roll must be -1 or +1.")

    roots = find_epsilon_crossings(
        U,
        phi_min,
        phi_max,
        n_grid=n_grid,
    )

    if len(roots) == 0:
        raise TrajectoryError(
            "No epsilon_V = 1 crossing found in the field domain."
        )

    if s_roll == -1:
        return float(roots[0])

    return float(roots[-1])


def efolds_slowroll(
    U,
    phi_star,
    phi_end,
):
    """
    Slow-roll e-fold count:

        N ~= integral_{phi_end}^{phi_star} U/U_phi dphi

    The signed integral naturally handles either rolling direction
    when phi_star and phi_end lie on a consistent monotonic branch.
    """

    def integrand(phi):
        value = float(U(phi))
        derivative = float(first_derivative(U, phi))

        if not np.isfinite(value) or value <= 0.0:
            raise TrajectoryError(
                "Potential became non-positive/non-finite."
            )

        if not np.isfinite(derivative):
            raise TrajectoryError(
                "Potential derivative became non-finite."
            )

        if abs(derivative) < 1e-14:
            raise TrajectoryError(
                "Potential derivative is too close to zero "
                "for stable slow-roll integration."
            )

        return value / derivative

    result, _ = quad(
        integrand,
        phi_end,
        phi_star,
        epsabs=1e-8,
        epsrel=1e-8,
        limit=500,
    )

    return float(result)


def find_phi_star(
    U,
    phi_end,
    phi_min,
    phi_max,
    N_target=55.0,
    s_roll=-1,
    margin=1e-5,
):
    """
    Solve

        N(phi_star) = N_target

    on the inflationary side of phi_end.
    """
    if N_target <= 0:
        raise ValueError("N_target must be positive.")

    if s_roll == -1:
        lo = phi_end + margin
        hi = phi_max
    elif s_roll == +1:
        lo = phi_min
        hi = phi_end - margin
    else:
        raise ValueError("s_roll must be -1 or +1.")

    if hi <= lo:
        raise TrajectoryError(
            "No field interval remains for horizon exit."
        )

    def objective(phi):
        return (
            efolds_slowroll(U, phi, phi_end)
            - N_target
        )

    f_lo = objective(lo)
    f_hi = objective(hi)

    if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
        raise TrajectoryError(
            "Non-finite e-fold objective."
        )

    if f_lo * f_hi > 0.0:
        raise TrajectoryError(
            f"Could not bracket phi_star for N={N_target}. "
            f"Available endpoint values: "
            f"{f_lo:+.6e}, {f_hi:+.6e}"
        )

    return float(
        brentq(
            objective,
            lo,
            hi,
            xtol=1e-11,
            rtol=1e-11,
            maxiter=300,
        )
    )


def solve_slowroll_trajectory(
    U,
    phi_min,
    phi_max,
    N_target=55.0,
    s_roll=-1,
):
    """
    Complete slow-roll screening solution.
    """
    phi_end = find_phi_end(
        U,
        phi_min,
        phi_max,
        s_roll=s_roll,
    )

    phi_star = find_phi_star(
        U,
        phi_end=phi_end,
        phi_min=phi_min,
        phi_max=phi_max,
        N_target=N_target,
        s_roll=s_roll,
    )

    N_check = efolds_slowroll(
        U,
        phi_star,
        phi_end,
    )

    obs = slowroll_observables(
        U,
        phi_star,
    )

    return {
        "status": "PASS",
        "phi_end": phi_end,
        "phi_star": phi_star,
        "N_target": float(N_target),
        "N_check": N_check,
        **obs,
    }
