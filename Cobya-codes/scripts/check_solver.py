#!/usr/bin/env python3
"""Recompute three archived modes, including the pivot, without changing the template."""
from pathlib import Path
import numpy as np
from ai_inflation_cobaya.model import U, N_STAR, AS_REF, K_PIVOT
from inflation9619.physics.background import solve_exact_background
from inflation9619.physics.perturbations import BackgroundInterpolator
from inflation9619.physics.spectra import compute_primordial_spectrum

ROOT = Path(__file__).resolve().parents[1]
with np.load(ROOT/"primordial/NEW_2026_EXTENDED_exact_primordial.npz", allow_pickle=False) as d:
    k, ps, pt = (d[key] for key in ("k", "Ps", "Pt"))
i = np.array([0, np.argmin(abs(k-K_PIVOT)), len(k)-1])
print("Testing k =", k[i], flush=True)
exact = solve_exact_background(U, N_star=N_STAR, buffer_efolds=20.,
                               phi_lo=.2, phi_hi=25., N_max=300.)
print("phi_pivot =", exact["phi_pivot"], "phi_end =", exact["phi_end"], flush=True)
bg = BackgroundInterpolator(U, exact, V0=1.)
s = compute_primordial_spectrum(bg, q_values=k[i]/K_PIVOT,
    x_initial=80., x_final=1e-5, rtol=1e-9, atol=1e-11, max_step=.02)
factor = AS_REF/s.P_R[1]
scalar_err = s.P_R*factor/ps[i]-1
tensor_err = s.P_t*factor/pt[i]-1
print("Scalar fractional difference:", scalar_err)
print("Tensor fractional difference:", tensor_err)
# A quick numerical reproduction screen, not a full-grid comparison.
if max(np.max(abs(scalar_err)),np.max(abs(tensor_err))) > 1e-4:
    raise SystemExit("Three-mode check differs from archived spectrum by > 1e-4. Investigate source/version.")
print("Three-mode check passed.")
