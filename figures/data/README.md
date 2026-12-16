# Figure data

The input of every paper figure, one file per figure: `<name>.npz`, written by `mqnm.io.save` (the arrays, plus a JSON
record of what was computed, the figure's `CONFIG`, the mqnm commit and the package versions), with
`<name>.provenance.yaml` beside it for reading. `python -m figures <number> --out <dir>` draws from here by default.

The names are stable: a recompute overwrites the file, and git keeps the earlier versions. `python -m figures status`
says, for every figure, whether its data are current: made with the figure's present `CONFIG`, and with no change to
the code that computes results (`mqnm/` except plotting, the CLI, file handling and docs; comments and docstrings do
not count) since the recorded commit.

| paper | file | how it is made (from the repository root) | where |
|---|---|---|---|
| Fig. 1 | `fig01_flowchart.npz` | `python -m figures 1 compute` (needs `jaxqualin`) | local, seconds |
| Fig. 2 | none: `figures/fig02_singular_vals_Q.py` is a plain script that computes and draws; `status` lists it as validated | `python fig02_singular_vals_Q.py` | local, seconds |
| Fig. 3 | `fig03_detected_modes.npz` | `python -m figures 3 compute` | local, seconds |
| Fig. 4 | `fig04_binary_parameters.npz` | `python -m figures 4 compute` | local, about 15 min |
| Fig. 5 | `fig05_snr_scaling.npz` | `python -m figures 5 compute` | local, about a minute |
| Fig. 6 | `fig06_channels.npz` | `python -m figures 6 compute` | local, seconds |
| Fig. 7 | `fig07_population_forecast.npz` | `python -m figures 7 chunk I --run-dir D` for each `I` listed by `python -m figures 7 chunks` (94 chunks, each under an hour), then `python -m figures 7 merge --run-dir D` | cluster, about 60 CPU-h; the event pools ship in `mqnm/data/populations/` |
| Fig. 8 | `fig08_prior_vs_nr.npz` | `python -m figures 8 compute` (the packaged jaxqualin catalogue, `mqnm/data/jaxqualin/`) | local, seconds |
| Fig. 9 | `fig09_prior_comparison.npz` | `python -m figures 9 compute` | local, about 10 s |
| Fig. 10 | `fig10_detection_criteria.npz` | `python -m figures 10 compute` | local, seconds |
| Fig. 11 | `fig11_nr_validation.npz` | the same as Fig. 7 with `11` (60 chunks), then `merge` | cluster; needs the SXS v3.0.0 strains (package `sxs`, or a cache in `$MQNM_NR_CACHE`); the runs are listed in `mqnm/data/nr/sxs_aligned_v3.0.0.csv` |
| Table I | not yet in the package | | |

Each chunk is one independent job: run them as a batch array (`I` = the array index) or one after another.
`fig07_population_forecast.npz` holds the counts at $t_0 = 5, 10, 20\,M_f$; `--t0` picks the one drawn (default 10).

## The two cluster figures

The data of Figs. 7 and 11 were made at commit `1fd28fe`. The code changed after that only in ways that leave every
number unchanged (thread limits, a disk cache of QNM sequences, renames, the PS prior's name), so `status` reports
them as stale until they are run again on a cluster. The local figures whose configuration did not change since
`1fd28fe` (Figs. 8 and 10) were recomputed with the present code and agree with their earlier data to $2\times10^{-8}$ relative or better.
