# AI-Guided Inflationary Reconstruction: calculations before the Cobaya analysis

Notebook for the paper *AI-Guided Inflationary Reconstruction: Exact Primordial Spectra, Reheating, and Precision Cosmology* (W. Ahmed, M. Ahmad, A. Ghoshal, M. U. Rehman).

It contains the calculations of Secs. II–V and Appendix A: the potential family, the random scan, the numerical background and Mukhanov–Sasaki spectra, the reheating matching and the active-learning searches. It draws Figs. 1–6 and 10–13 and computes Tables I–VI. Equation, figure and table numbers follow the paper.

Figs. 7–9 and Tables VII–VIII come from the Cobaya chains and are not included.


## Run

pip install -r requirements.txt
jupyter lab AI_inflation_paper_calculations.ipynb


A full run takes about 10 minutes on four cores. The code runs in parallel on Linux and macOS, and serially (slower) on Windows.

The search that found the benchmark is off by default because it adds about 15 minutes. Set `RUN_BENCHMARK_SEARCH = True` in the first code cell to repeat it. All spectra and reheating numbers of the 14 potentials are recomputed in either case.
