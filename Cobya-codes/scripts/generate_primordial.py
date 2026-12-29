#!/usr/bin/env python3

"""
Generate the production exact primordial spectrum for the fixed
supervisor AI BEST MODEL.

Output:
    NEW_2026_EXTENDED_exact_primordial.npz

Required NPZ keys:
    k       physical wavenumber [Mpc^-1]
    Ps      exact scalar primordial spectrum
    Pt      exact tensor primordial spectrum
    pivot   physical pivot [Mpc^-1]
    As      reference scalar amplitude

Important:
    - Inflationary shape is fixed.
    - Exact Mukhanov-Sasaki scalar/tensor modes are used.
    - No power-law approximation is used.
    - Scalar and tensor spectra receive the SAME amplitude normalization.
"""

from pathlib import Path
import json
import numpy as np

from ai_inflation_cobaya.model import (
    U,
    N_STAR,
    AS_REF,
    K_PIVOT,
    V0 as V0_SUPERVISOR,
    NS_EXACT,
    ALPHA_S_EXACT,
    R_EXACT,
    PHI_STAR_EXACT,
    PHI_END_EXACT,
)

from inflation9619.physics.background import solve_exact_background
from inflation9619.physics.perturbations import BackgroundInterpolator
from inflation9619.physics.spectra import (
    compute_primordial_spectrum,
    exact_observables,
    amplitude_normalization,
)


# ============================================================
# Production configuration
# ============================================================

K_MIN = 1.0e-6
K_MAX = 1.0
N_LOG_MODES = 401

BUFFER_EFOLDS = 20.0

X_INITIAL = 80.0
X_FINAL = 1.0e-5
RTOL = 1.0e-9
ATOL = 1.0e-11
MAX_STEP = 0.02


ROOT = Path(__file__).resolve().parents[1]

DATA_OUT = (
    ROOT
    / "runs/primordial"
)

VALIDATION_OUT = (
    ROOT
    / "runs/primordial"
)

DATA_OUT.mkdir(
    parents=True,
    exist_ok=True,
)

VALIDATION_OUT.mkdir(
    parents=True,
    exist_ok=True,
)


NPZ_FILE = (
    DATA_OUT
    / "NEW_2026_EXTENDED_exact_primordial.npz"
)

CSV_FILE = (
    DATA_OUT
    / "NEW_2026_EXTENDED_exact_primordial.csv"
)

META_FILE = (
    DATA_OUT
    / "NEW_2026_EXTENDED_exact_primordial_metadata.json"
)

REPORT_FILE = (
    VALIDATION_OUT
    / "NEW_2026_EXTENDED_exact_primordial_validation.txt"
)


print("=" * 100)
print("AI BEST MODEL — PRODUCTION EXACT PRIMORDIAL SPECTRUM")
print("=" * 100)


# ============================================================
# 1. Construct PHYSICAL k grid
# ============================================================

print("\n[1/7] Constructing physical k grid...")

k_log = np.geomspace(
    K_MIN,
    K_MAX,
    N_LOG_MODES,
)

# Explicitly insert the exact physical pivot.
k_physical = np.unique(
    np.sort(
        np.concatenate(
            [
                k_log,
                np.array(
                    [float(K_PIVOT)]
                ),
            ]
        )
    )
)

q_values = (
    k_physical
    / float(K_PIVOT)
)


if not np.any(
    k_physical == float(K_PIVOT)
):
    raise RuntimeError(
        "Exact physical pivot was not inserted."
    )


pivot_candidates = np.where(
    k_physical == float(K_PIVOT)
)[0]

if len(pivot_candidates) != 1:
    raise RuntimeError(
        "Physical pivot must occur exactly once."
    )

i_pivot = int(
    pivot_candidates[0]
)


print(
    f"number of modes = {len(k_physical)}"
)

print(
    f"k_min           = {k_physical[0]:.12e} Mpc^-1"
)

print(
    f"k_pivot         = {k_physical[i_pivot]:.12e} Mpc^-1"
)

print(
    f"k_max           = {k_physical[-1]:.12e} Mpc^-1"
)

print(
    f"q_min           = {q_values[0]:.12e}"
)

print(
    f"q_max           = {q_values[-1]:.12e}"
)


# ============================================================
# 2. Exact background with validated production buffer
# ============================================================

print("\n[2/7] Solving exact homogeneous background...")

exact = solve_exact_background(
    U,
    N_star=N_STAR,
    buffer_efolds=BUFFER_EFOLDS,
    phi_lo=0.2,
    phi_hi=25.0,
    N_max=300.0,
)

phi_star = float(
    exact["phi_pivot"]
)

phi_end = float(
    exact["phi_end"]
)

N_total = float(
    exact["N_total"]
)

N_pivot = float(
    exact["N_pivot"]
)

eps_end = float(
    exact["epsilon_H_end"]
)


print(f"N_total   = {N_total:.12f}")
print(f"N_pivot   = {N_pivot:.12f}")
print(f"phi_*     = {phi_star:.12f}")
print(f"phi_end   = {phi_end:.12f}")
print(f"eps_end   = {eps_end:.12e}")


# ============================================================
# 3. Unit-normalization exact MS spectrum
# ============================================================

print("\n[3/7] Solving exact scalar/tensor Mukhanov-Sasaki modes...")
print("      This is the expensive production calculation.")

background_unit = BackgroundInterpolator(
    U,
    exact,
    V0=1.0,
)

spectrum_unit = compute_primordial_spectrum(
    background_unit,
    q_values=q_values,
    x_initial=X_INITIAL,
    x_final=X_FINAL,
    rtol=RTOL,
    atol=ATOL,
    max_step=MAX_STEP,
)


# Strong ordering consistency check.
if not np.allclose(
    spectrum_unit.q,
    q_values,
    rtol=0.0,
    atol=1.0e-14,
):
    raise RuntimeError(
        "Returned q grid does not match requested q grid."
    )


# ============================================================
# 4. Exact amplitude normalization
# ============================================================

print("\n[4/7] Applying common scalar/tensor amplitude normalization...")

PR_unit = np.asarray(
    spectrum_unit.P_R,
    dtype=float,
)

PT_unit = np.asarray(
    spectrum_unit.P_t,
    dtype=float,
)


PR_pivot_unit = float(
    PR_unit[i_pivot]
)

PT_pivot_unit = float(
    PT_unit[i_pivot]
)


V0_from_As = float(
    amplitude_normalization(
        PR_pivot_unit,
        As_target=AS_REF,
    )
)


# SAME factor for scalar and tensor spectra.
normalization = (
    float(AS_REF)
    / PR_pivot_unit
)

Ps = (
    normalization
    * PR_unit
)

Pt = (
    normalization
    * PT_unit
)


As_actual = float(
    Ps[i_pivot]
)

r_pivot = float(
    Pt[i_pivot]
    / Ps[i_pivot]
)


print(
    f"P_R pivot (V0=1) = {PR_pivot_unit:.12e}"
)

print(
    f"P_t pivot (V0=1) = {PT_pivot_unit:.12e}"
)

print(
    f"normalization     = {normalization:.12e}"
)

print(
    f"V0 from exact As  = {V0_from_As:.12e}"
)

print(
    f"supervisor V0     = {V0_SUPERVISOR:.12e}"
)

print(
    f"As after scaling  = {As_actual:.12e}"
)

print(
    f"r pivot           = {r_pivot:.12e}"
)


# ============================================================
# 5. Independent local observable extraction
#
# Do NOT fit the entire 5-decade production spectrum.
# Use only a local region around q=1.
# ============================================================

print("\n[5/7] Extracting local pivot diagnostics...")

local_mask = (
    (spectrum_unit.q >= 0.70)
    &
    (spectrum_unit.q <= 1.43)
)

local_indices = np.where(
    local_mask
)[0]

# The broad production grid may be too sparse locally for a
# precision derivative diagnostic. Therefore compute a dedicated
# local diagnostic spectrum using the already validated setup.

q_local = np.exp(
    np.linspace(
        np.log(0.70),
        np.log(1.43),
        81,
    )
)

q_local = np.unique(
    np.sort(
        np.concatenate(
            [
                q_local,
                np.array([1.0]),
            ]
        )
    )
)

local_spectrum = compute_primordial_spectrum(
    background_unit,
    q_values=q_local,
    x_initial=X_INITIAL,
    x_final=X_FINAL,
    rtol=RTOL,
    atol=ATOL,
    max_step=MAX_STEP,
)

obs = exact_observables(
    local_spectrum,
    polynomial_order=4,
)

ns_num = float(
    obs["ns"]
)

alpha_num = float(
    obs["alpha_s"]
)

r_local = float(
    obs["r"]
)


print(f"n_s      = {ns_num:.12f}")
print(f"alpha_s  = {alpha_num:.12e}")
print(f"r local  = {r_local:.12e}")


# ============================================================
# 6. Strict file validation
# ============================================================

print("\n[6/7] Running production-file validation...")

checks = {}


checks["k_finite"] = bool(
    np.all(
        np.isfinite(k_physical)
    )
)

checks["k_positive"] = bool(
    np.all(
        k_physical > 0.0
    )
)

checks["k_strictly_increasing"] = bool(
    np.all(
        np.diff(k_physical) > 0.0
    )
)

checks["Ps_finite"] = bool(
    np.all(
        np.isfinite(Ps)
    )
)

checks["Ps_positive"] = bool(
    np.all(
        Ps > 0.0
    )
)

checks["Pt_finite"] = bool(
    np.all(
        np.isfinite(Pt)
    )
)

checks["Pt_nonnegative"] = bool(
    np.all(
        Pt >= 0.0
    )
)

checks["same_length"] = bool(
    len(k_physical)
    == len(Ps)
    == len(Pt)
)

checks["pivot_exact"] = bool(
    k_physical[i_pivot]
    == float(K_PIVOT)
)

checks["As_exact"] = bool(
    np.isclose(
        As_actual,
        AS_REF,
        rtol=1.0e-12,
        atol=0.0,
    )
)

checks["k_min_coverage"] = bool(
    k_physical[0]
    <= K_MIN
)

checks["k_max_coverage"] = bool(
    k_physical[-1]
    >= K_MAX
)

checks["r_consistency"] = bool(
    np.isclose(
        r_pivot,
        r_local,
        rtol=1.0e-8,
        atol=1.0e-12,
    )
)


for name, passed in checks.items():

    print(
        f"{name:<28} "
        f"{'PASS' if passed else 'FAIL'}"
    )


if not all(checks.values()):

    failed = [
        key
        for key, value in checks.items()
        if not value
    ]

    raise RuntimeError(
        "Production spectrum validation failed: "
        + ", ".join(failed)
    )


# ============================================================
# 7. Save production files
# ============================================================

print("\n[7/7] Saving production spectrum...")

np.savez(
    NPZ_FILE,
    k=k_physical,
    Ps=Ps,
    Pt=Pt,
    pivot=np.array(
        float(K_PIVOT)
    ),
    As=np.array(
        float(AS_REF)
    ),
)


table = np.column_stack(
    [
        k_physical,
        Ps,
        Pt,
        Pt / Ps,
    ]
)

np.savetxt(
    CSV_FILE,
    table,
    delimiter=",",
    header="k_Mpc^-1,Ps,Pt,r_of_k",
    comments="",
)


metadata = {
    "model": "AI_BEST_MODEL",
    "status": "fixed_shape_exact_MS",
    "k_units": "Mpc^-1",
    "k_min": float(k_physical[0]),
    "k_max": float(k_physical[-1]),
    "n_modes": int(len(k_physical)),
    "pivot_Mpc_inv": float(K_PIVOT),
    "As_reference": float(AS_REF),

    "N_star": float(N_STAR),
    "buffer_efolds": float(BUFFER_EFOLDS),

    "x_initial": float(X_INITIAL),
    "x_final": float(X_FINAL),
    "rtol": float(RTOL),
    "atol": float(ATOL),
    "max_step": float(MAX_STEP),

    "phi_star_numerical": phi_star,
    "phi_star_supervisor": float(PHI_STAR_EXACT),

    "phi_end_numerical": phi_end,
    "phi_end_supervisor": float(PHI_END_EXACT),

    "V0_from_exact_As": V0_from_As,
    "V0_supervisor": float(V0_SUPERVISOR),

    "ns_local_numerical": ns_num,
    "ns_supervisor": float(NS_EXACT),

    "alpha_s_local_numerical": alpha_num,
    "alpha_s_supervisor": float(ALPHA_S_EXACT),

    "r_numerical": r_pivot,
    "r_supervisor": float(R_EXACT),

    "normalization_method":
        "common scalar/tensor scaling from exact scalar pivot amplitude",

    "physical_k_definition":
        "k_Mpc^-1 = q * 0.05",

    "validation_checks": checks,
}


META_FILE.write_text(
    json.dumps(
        metadata,
        indent=2,
    )
    + "\n"
)


report = f"""
AI BEST MODEL — EXACT PRIMORDIAL PRODUCTION VALIDATION
======================================================

PHYSICAL GRID
-------------
k_min      = {k_physical[0]:.16e} Mpc^-1
k_pivot    = {k_physical[i_pivot]:.16e} Mpc^-1
k_max      = {k_physical[-1]:.16e} Mpc^-1
n_modes    = {len(k_physical)}

BACKGROUND
----------
N_star     = {N_STAR:.16e}
buffer     = {BUFFER_EFOLDS:.16e}
N_total    = {N_total:.16e}
N_pivot    = {N_pivot:.16e}

phi_star numerical   = {phi_star:.16e}
phi_star supervisor  = {PHI_STAR_EXACT:.16e}

phi_end numerical    = {phi_end:.16e}
phi_end supervisor   = {PHI_END_EXACT:.16e}

AMPLITUDE
---------
P_R_pivot_unit       = {PR_pivot_unit:.16e}
normalization        = {normalization:.16e}

As target            = {AS_REF:.16e}
As saved             = {As_actual:.16e}

V0 reconstructed     = {V0_from_As:.16e}
V0 supervisor        = {V0_SUPERVISOR:.16e}

PIVOT OBSERVABLES
-----------------
ns numerical         = {ns_num:.16e}
ns supervisor        = {NS_EXACT:.16e}

alpha_s numerical    = {alpha_num:.16e}
alpha_s supervisor   = {ALPHA_S_EXACT:.16e}

r numerical          = {r_pivot:.16e}
r supervisor         = {R_EXACT:.16e}

VALIDATION
----------
"""

for name, passed in checks.items():
    report += (
        f"{name:<28} "
        f"{'PASS' if passed else 'FAIL'}\n"
    )

report += f"""

FILES
-----
NPZ:
{NPZ_FILE.resolve()}

CSV:
{CSV_FILE.resolve()}

METADATA:
{META_FILE.resolve()}
"""


REPORT_FILE.write_text(
    report.strip()
    + "\n"
)


# ============================================================
# Reload NPZ independently
# ============================================================

reload = np.load(
    NPZ_FILE
)

required_keys = {
    "k",
    "Ps",
    "Pt",
    "pivot",
    "As",
}

actual_keys = set(
    reload.files
)

if actual_keys != required_keys:
    raise RuntimeError(
        f"NPZ key mismatch. "
        f"Expected {required_keys}, "
        f"found {actual_keys}"
    )


k_check = reload["k"]
Ps_check = reload["Ps"]
Pt_check = reload["Pt"]

pivot_check = float(
    reload["pivot"]
)

As_check = float(
    reload["As"]
)


if not np.array_equal(
    k_check,
    k_physical,
):
    raise RuntimeError(
        "Reloaded k differs from saved k."
    )

if not np.array_equal(
    Ps_check,
    Ps,
):
    raise RuntimeError(
        "Reloaded Ps differs from saved Ps."
    )

if not np.array_equal(
    Pt_check,
    Pt,
):
    raise RuntimeError(
        "Reloaded Pt differs from saved Pt."
    )

if pivot_check != float(K_PIVOT):
    raise RuntimeError(
        "Reloaded pivot is incorrect."
    )

if As_check != float(AS_REF):
    raise RuntimeError(
        "Reloaded As is incorrect."
    )


print("\n" + "=" * 100)
print("PRODUCTION EXACT PRIMORDIAL SPECTRUM COMPLETE")
print("=" * 100)

print("\nNPZ:")
print(NPZ_FILE.resolve())

print("\nCSV:")
print(CSV_FILE.resolve())

print("\nMetadata:")
print(META_FILE.resolve())

print("\nValidation report:")
print(REPORT_FILE.resolve())

print("\nFinal NPZ keys:")
print(reload.files)

print("\nFinal pivot:")
print(pivot_check)

print("\nFinal As:")
print(As_check)

print("\nREADY FOR CAMB VALIDATION")
