# jaxqualin NR amplitude data

Downloaded 2026-09-24 from https://mhycheung.github.io/jaxqualin/data/:

- `SXS_results_latest.csv`: per-simulation QNM amplitudes and phases extracted from 516 SXS aligned-spin runs (q = 1–10, chi_rem up to 0.95), with one row per (harmonic l, m; mode). The A_hi/A_low and phi_hi/phi_low columns are fluctuation bounds.

Conventions, from the jaxqualin code: h_lm = sum A exp(-i(omega t + phi)), with every amplitude referenced to the peak of |h_22|. A negative l in a label (e.g. `-2.2.0`) is the mirror mode, omega -> -conj(omega). Quadratic modes are labelled `2.2.0x2.2.0`.

Cite: M. H.-Y. Cheung et al., arXiv:2310.04489.

- `hyperfit_functions_latest.json`, `interpolation_functions_latest.json`: jaxqualin amplitude and phase hyperfits and interpolators (arXiv:2310.04489 Sec. IV), downloaded 2026-11-23 by `jaxqualin.data.download_hyperfit_data`, `jaxqualin.data.download_interpolate_data`. `mqnm/prior.py` reads it from here and downloads it only if it is missing; delete it to fetch the newest version.
