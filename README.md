# AI-Guided Inflationary Reconstruction

Calculations before the Cobaya analysis.

Notebook for the paper *AI-Guided Inflationary Reconstruction: Exact Primordial
Spectra, Reheating, and Precision Cosmology* (W. Ahmed, M. Ahmad, A. Ghoshal,
M. U. Rehman).

This repo contains Secs. II–V and Appendix A: potential family, random scan,
numerical background and Mukhanov–Sasaki spectra, reheating matching, and the
active-learning searches. It draws Figs. 1–6 and 10–13 and computes Tables I–VI.
Equation, figure, and table numbers follow the paper.

Figs. 7–9 and Tables VII–VIII come from the Cobaya chains and are not included.

## Run

    pip install -r requirements.txt
    jupyter lab AI_inflation_paper_calculations.ipynb

A full run takes about 10 minutes on four cores (parallel on Linux/macOS,
serial and slower on Windows). The benchmark search is off by default (adds
~15 min). Set `RUN_BENCHMARK_SEARCH = True` in the first code cell to repeat it.
All spectra and reheating numbers for the 14 potentials are recomputed either way.

## Cobaya analysis (v1 arXiv version)

Original chains, fixed primordial spectrum, likelihood settings, and saved
results are included so tables and figures can be checked without redoing the MCMC.

### Files

- `src/inflation9619/` — background and scalar/tensor perturbation solver
- `src/ai_inflation_cobaya/` — fixed potential and Cobaya primordial component
- `primordial/` — exact spectrum, metadata, potential parameters
- `configs/mcmc/` — four portable MCMC inputs
- `configs/minimize/` — first-pass likelihood minimization inputs
- `chains/` — original samples, covariances, YAMLs, checkpoints, logs
- `minimization/` — original minimizer inputs, outputs, logs
- `results/` — posterior table, chi-square table, figures 7–9, CMB spectra
- `scripts/` — spectrum generation, CAMB, plotting, tables, checks
- `validation/` — numerical checks from the original analysis
- `provenance/` — source information and release notes

New files are written under `runs/`. Archived results are not overwritten.

### Python environment

Original analysis used Python 3.10.19, Cobaya 3.6.1, CAMB 1.6.5, GetDist 1.4.5,
NumPy 1.26.1, SciPy 1.10.1, Matplotlib 3.10.8. CAMB 1.6.5 was loaded by Cobaya
from its local packages directory.

    conda create -n ai-inflation-v1 python=3.10 pip -y
    conda activate ai-inflation-v1
    python -m pip install -r requirements.txt
    export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
    export OMP_NUM_THREADS=4
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1

Only NumPy, SciPy, PyYAML, Matplotlib are needed for basic checks and tables.
GetDist is needed for posterior figures; CAMB and the full likelihood install
are needed for fresh MCMC/minimization.

### Reproduce archived results first

    sha256sum -c SHA256SUMS.txt
    python scripts/verify_archive.py
    python scripts/convergence_report.py
    python scripts/plot_figures_7_9.py

Figure PDFs go to `runs/figures/`; tables to `runs/tables/`. Tables can also be
run separately, in this order:

    python scripts/posterior_table.py
    python scripts/chi2_table.py

Figure 7 uses GetDist with weighted samples (`fine_bins=1024`,
`smooth_scale_1D=0.9`, `smooth_scale_2D=0.9`). Figure 8 uses weighted SciPy
Gaussian KDEs (not a multivariate Gaussian fit). Both use the full archived
chains with no added burn-in removal. Table VII instead removes the first 20% of
cumulative chain weight and reports weighted medians with equal-tailed 68.27%
intervals — this difference is intentional in the archived workflow.

Figure 9 uses the individual best-likelihood sampled cosmologies after skipping
the first 20% of weight (not the separate minimizer outputs). TT curves are
lensed CMB temperature spectra in microkelvin squared; the lower panel uses the
archived residual definition. Figures 7 and 9 carry the label
"Fixed inflationary template".

The source CSV in `results/` is the archived table; last-digit differences can
occur with other NumPy versions.

### Recompute the primordial spectrum

The fixed template uses the potential in `src/ai_inflation_cobaya/model.py`.
Archived metadata: N_* = 61.3068602, pivot k_* = 0.05 Mpc^-1,
A_s = 2.1e-9, r_* = 0.0012195444. This is the **fixed spectrum used for the v1
observational likelihood analysis**, not a replacement for the separate
reheating-matched benchmark. The newer December numerical template is not used here.

The code solves the homogeneous background, then the scalar Mukhanov–Sasaki and
tensor mode equations. Both spectra are normalized by the same scalar-pivot
amplitude factor. The generation grid has 402 modes from 1e-6 to 1 Mpc^-1,
including the pivot, with the original integration tolerances preserved.

    python -u scripts/check_solver.py
    python -u scripts/generate_primordial.py

The first command tests three modes against the archived spectrum. The full
solver writes a new NPZ, CSV, metadata, and validation report under
`runs/primordial/` (slower). Compare fresh vs archived with:

    python - <<'PY'
    import numpy as np
    name = "NEW_2026_EXTENDED_exact_primordial.npz"
    with np.load("primordial/" + name) as old, np.load("runs/primordial/" + name) as new:
        np.testing.assert_allclose(old["k"], new["k"], rtol=1e-13, atol=0)
        for key in ("Ps", "Pt"):
            print(key, "max fractional difference:", np.max(np.abs(new[key]/old[key]-1)))
    PY

The solver source was recovered from the earlier solver-review archive. A
three-mode check reproduced archived spectra to better than 3.3e-8 fractionally
(see `provenance/`). The original runtime's exact source hash was not recorded;
compare the new spectrum before claiming full-grid equivalence. The archived
spectrum is supplied so likelihood-input reproducibility does not depend on
regenerating it.

In Cobaya the component is `ai_primordial`, class
`ai_inflation_cobaya.exact_primordial.FixedExactPrimordialPk`. At each sampled
logA, scalar and tensor spectra are multiplied by the same amplitude factor,
preserving the tensor-to-scalar ratio; shape parameters are not sampled. CAMB
receives these as an external primordial spectrum, not a power-law approximation.

### Full likelihood installation and fresh runs

Use a separate Cobaya packages directory, or an existing install with the
original datasets. Install the ACT CMB-only and lensing likelihood packages from
their official repos (same revisions as the original analysis if available):

- https://github.com/ACTCollaboration/DR6-ACT-lite
- https://github.com/ACTCollaboration/act_dr6_lenslike

Archived data versions: ACT CMB-only v1.0; lensing DR6 v1.2,
`actplanck_baseline`. The source audit lacks exact ACT commit hashes and a full
external data snapshot — check versions before comparing new results to archived
values. Follow upstream READMEs for fresh installs; install the two likelihood
packages first, then use Cobaya's installer for data dependencies.

    export COBAYA_PACKAGES_PATH="$HOME/cobaya_packages_ai_v1"
    mkdir -p "$COBAYA_PACKAGES_PATH"
    git clone https://github.com/ACTCollaboration/DR6-ACT-lite "$COBAYA_PACKAGES_PATH/DR6-ACT-lite"
    git clone https://github.com/ACTCollaboration/act_dr6_lenslike "$COBAYA_PACKAGES_PATH/act_dr6_lenslike"
    python -m pip install -e "$COBAYA_PACKAGES_PATH/DR6-ACT-lite"
    python -m pip install -e "$COBAYA_PACKAGES_PATH/act_dr6_lenslike"
    cobaya-install configs/mcmc/AI_FIXED.yaml --packages-path "$COBAYA_PACKAGES_PATH" --skip camb

If the ACT lensing installer does not retrieve v1.2, follow the lensing repo
README. See also https://cobaya.readthedocs.io/en/latest/installation_cosmo.html.

Use CAMB 1.6.5, not another build already in the packages directory. Check the
CAMB import path and version in Cobaya's init log. Verify the ACT and other
likelihoods initialize with original data before long chains. External
likelihoods and data are not redistributed here.

The seven likelihoods in every production run:

- `planck_2018_lowl.TT`
- `planck_2018_lowl.EE_sroll2`
- `act_dr6_cmbonly.PlanckActCut` (Planck TT/TE/EE with upper cuts 1000/600/600)
- `act_dr6_cmbonly.ACTDR6CMBonly`
- `act_dr6_lenslike.ACTDR6LensLike` (`variant: actplanck_baseline`, lens_only false)
- `bicep_keck_2018`
- `bao.desi_2024_bao_all`

The three LCDM variants have tensors disabled (r = 0); the template has exact
tensor power. All four archived YAMLs used CAMB accuracy boosts 1/1/1. Original
inputs and full resolved nuisance priors/settings sit next to each chain.
Portable YAMLs use archived resolved settings with changed paths. The starting
proposal covariance for AI_FIXED was not in the source audit, so its saved final
covariance is supplied instead — this changes the sampling path, not the target
likelihood or prior. The original random seed was not fixed.

Test all four configs before production:

    for model in LCDM LCDM_ALPHA LCDM_ALPHA_BETA AI_FIXED; do
        cobaya-run "configs/mcmc/$model.yaml" --test || break
    done

After tests pass, run models in separate terminals (or sequentially), activating
the environment and setting the section 2 and 5 variables in each terminal:

    cobaya-run configs/mcmc/LCDM.yaml
    cobaya-run configs/mcmc/LCDM_ALPHA.yaml
    cobaya-run configs/mcmc/LCDM_ALPHA_BETA.yaml
    cobaya-run configs/mcmc/AI_FIXED.yaml

These are the v1 settings, including the 10,000-accepted-sample limit. They do
not guarantee the same random samples or convergence. For a tighter analysis,
use separately named runs with sufficient samples and independently initialized
chains. Do not overwrite archived chains. To repeat the first-pass optimization,
replace `mcmc` with `minimize` in the config paths.

Recompute Figure 9 input curves from archived chain points:

    python -c 'import camb; print(camb.__version__, camb.__file__)'
    python scripts/recompute_cmb.py
    python scripts/plot_figures_7_9.py --figure 9 --cmb runs/cmb

The CAMB script checks version 1.6.5 and saves fresh arrays in `runs/cmb/`.

### Convergence of the archived runs

| Model | Last R-1 | Accepted samples |
|---|---:|---:|
| LCDM | 0.024004 | 10000 |
| LCDM + alpha_s | 0.041129 | 10000 |
| LCDM + alpha_s + beta_s | 0.041901 | 10000 |
| Fixed inflationary template | 0.021999 | 10000 |

These are Cobaya's last saved single-run mean-convergence diagnostics (one MPI
process per model, internal chain splitting). Each run hit the sample limit, not
the stricter configured convergence target of 0.01. Checkpoints record
`converged: false`. The interval-bound diagnostic is NaN in progress files. No
between-independent-chain or autocorrelation-based effective sample size was
reported. Sum of chain weights is not the effective sample size.

First-pass minimum chi-square values: 1364.642706, 1362.032446, 1361.553187,
1365.022930. These come from the likelihood chi-square column in minimizer logs,
not twice the negative log-posterior. They are numerical first-pass minima, not
proof of a global minimum.

The December runs for arXiv v2 are separate and are not included or claimed to
be converged here.

### Source and reuse

Use the version of the paper and repo cited by the authors. If redistributing
the recovered solver, retain its attribution and confirm the license with its
authors. The source-review archive contained no license file, so this package
does not assign a new license to the solver or third-party material. ACT,
Planck, BK18 and DESI data and likelihood software remain subject to their own
terms. See `provenance/verification.md` for release checks and limitations.
