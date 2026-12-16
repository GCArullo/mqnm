# Population data

The event pools and the hyperposterior behind the population counts (paper Fig. 7, `figures/fig07_population_forecast.py`), cut to the fields
`mqnm.population` reads. Read them with `Pool.read("<name>")` and `read_hyperposterior("gwtc5_md")`. Every pool event
carries its own isotropic extrinsic angles: $\cos\iota$, $\cos\theta$ uniform on $[-1, 1]$, $\phi$ and the orbital phase
$\phi_\mathrm{orb}$ uniform on $[0, 2\pi)$, polarisation $\psi$ uniform on $[0, \pi)$. The remnant mass and spin of every event
are computed from its masses and aligned spins with the UIB2016 fits (Jiménez-Forteza et al. 2017, arXiv:1611.00332).

| file | events | content |
|---|---|---|
| `Aplus.npz`, `ET.npz`, `CE40km.npz` | 10282, 19014, 18902 | ground pools (below) |
| `Aplus_loud.npz`, `ET_loud.npz`, `CE40km_loud.npz` | 6007, 11415, 12385 | loud ground pools, used above their SNR cut |
| `LISA_popIII.npz`, `LISA_Q3-d.npz`, `LISA_Q3-nod.npz` | 1177, 2976, 2993 | LISA pools (below) |
| `gwtc5_md.npz` | 8073 draws | the GWTC-5 hyperposterior the ground counts average over |

## Ground pools

A ground pool is a set of events drawn once from a proposal density $q$ and reweighted to each hyperposterior draw $p$
(`population.weights`): $w_i = R_p(\theta_i) / (q(\theta_i)\,N_\mathrm{drawn})$, with $R_p$ the rate density per observer year.
The proposal is an equal mixture over hyperposterior draws: for the main pools, of the GWTC-4 default model (broken power
law and two peaks in mass, Gaussian spins; GWTC-4 population paper arXiv:2508.18083, App. B; release Zenodo
10.5281/zenodo.16911563); for the loud pools, of the GWTC-5 model with its fitted Madau-Dickinson redshift law. Events are kept
when their network IMR SNR is above `meta.snr_cut`; `log_q` is stored for the reweighting.

| pool | `n_drawn` | SNR cut | redshift law of the proposal, $z_\mathrm{max}$ | seed |
|---|---|---|---|---|
| A+ | 420000 | 6 | power law, 4 | 11 |
| ET, CE 40 km | 20000 each | 6 | Madau-Dickinson, 20 | 11 |
| A+ loud | 1180000 | 15 | Madau-Dickinson (GWTC-5 fit), 4 | 31 |
| ET loud, CE 40 km loud | 120000, 60000 | 50 | Madau-Dickinson (GWTC-5 fit), 20 | 31 |

The loud pools sample the rare loud events densely; a count uses the main pool below the loud pool's cut and the loud
pool above it. `gwtc5_md.npz` holds all 8073 draws of the GWTC-5 broken power law and two peaks model with Gaussian spins
and a Madau-Dickinson redshift law (release Zenodo record 20292639), the 24 parameters the rate density uses.

## LISA pools

The three LISA pools follow the three massive-black-hole population models of Klein et al. 2016 (arXiv:1511.05581,
Sec. III): popIII (light seeds from population III remnants, with delays between galaxy and black-hole mergers), Q3-d
(heavy seeds, with delays) and Q3-nod (heavy seeds, no delays). These are the merger lists of the semi-analytic model of
Barausse 2012 (arXiv:1201.5888), as updated for Klein et al. (Sesana et al. 2014, arXiv:1402.7088; delays from Antonini,
Barausse & Silk 2015, arXiv:1504.04033 and arXiv:1506.02050; heavy seeds from Volonteri, Lodato & Natarajan 2008,
arXiv:0709.0529).

**Files.** `Klein16_PopIII.dat.bz2`, `Klein16_Q3delays.dat.bz2`, `Klein16_Q3nodelays.dat.bz2`, from E. Barausse's catalogue
page https://people.sissa.it/~barausse/catalogs/ (downloaded 2026-09-26). They are the model's merger lists, not the
Monte Carlo catalogues of the paper. Their column layout is the one documented in the readme of the later catalogue release
of Barausse et al. 2023 (arXiv:2307.12245) on the same page: redshift, the two masses (source frame), spin magnitudes
$a_1, a_2$, the angles $\beta, \gamma$ between each spin and the orbital angular momentum, and a weight $W$ (the comoving
number density of the host halo, per realisation).

**Rate per row.** A row stands for $4\pi c\,D_c(z)^2\,W$ mergers per observer year ($D_c$ the comoving distance; flat
$\Lambda$CDM, $H_0 = 67.66$, $\Omega_m = 0.3097$). Summed over the files this gives 171.3, 8.09 and 119.2 mergers per year
for popIII, Q3-d and Q3-nod, which is 98-99% of the "simulated" total rates of Klein et al. Table I; the paper's
extrapolated rates are 1.7-2 times higher, so these counts use the lower, simulated rates.

**Draw.** Each pool is 3000 rows drawn with replacement in proportion to their rate (seed 12). Each event gets
isotropic angles (above), a merger time uniform in a 4-year mission, aligned spins $\chi_{1z} = a_1\cos\beta$,
$\chi_{2z} = a_2\cos\gamma$ (the projection on the orbital angular momentum; the in-plane spin is dropped), masses ordered
$m_1 \ge m_2$, and the UIB2016 remnant (not the catalogue's remnant columns). Events with LISA IMR SNR $\le 6$ are dropped.
The noise is one TDI channel (A or E) of Robson, Cornish & Liu 2019 (arXiv:1803.01944, Eqs. 10-14) with the 4-year
galactic foreground of their Table 1, two channels at $0^\circ$ and $45^\circ$, from $10^{-4}$ Hz (`mqnm.detectors`).

**Weight.** Every kept event weighs `meta.weight_per_event` $= (\text{total rate}) / 3000$ per year: 0.0571, 0.00270 and
0.0397 for popIII, Q3-d and Q3-nod. There is no hyperposterior: LISA counts have Poisson spread only.

## Fields

Every pool: source-frame masses `m1 >= m2` [Msun]; aligned spins `chi1z`, `chi2z`, magnitudes `a1`, `a2` and tilt
cosines `cos1`, `cos2`; redshift `z`; inclination `iota`, sky angles `theta`, `phi`, polarisation `psi` (detector frame),
orbital phase `phi_orb`; remnant `m_f` [Msun, source frame], `chi_f`; network IMR SNR `snr`, its post-inspiral part
`rho_postinsp` and the full `rho_imr` (for the ringdown cuts). Ground pools also hold `log_q`, the log proposal density.

`meta` of a ground pool: `network`, `n_drawn`, `snr_cut`, `redshift` (law and $z_\mathrm{max}$), `seed`, `mqnm_commit`,
`origin`. `meta` of a LISA pool: `network`, `klein_model`, `n_rows` (3000), `weight_per_event` [per year], `seed`,
`snr_cut`, `years` (mission length used for the merger times), `mqnm_commit`, `origin`. In both, `mqnm_commit` is the
code that drew the pool.

## Cite

GWTC-4 and GWTC-5 population papers and releases (above) for the ground pools. For the LISA pools: Klein et al. 2016
(arXiv:1511.05581), Barausse 2012 (arXiv:1201.5888), Barausse et al. 2023 (arXiv:2307.12245, for the column layout) and
Robson, Cornish & Liu 2019 (arXiv:1803.01944).
