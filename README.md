# mqnm

This code provides a framework to forecast how many, and which quasinormal modes are detectable from a binary BH merger. The basic assumptions are that the ringdown is well approximated by a linear Gaussian process. Then, we can estimate the detectable QNMs once we specify (i) a BH binary configuration, (ii) an amplitude prior, (iii) a GW detector, and (iv) a detection criterion. 

### Installation

You can pip install (needs python 3.11 or later):

```bash
pip install mqnm
```

Or clone the repository to have access to the tutorial, and figures reproducing the paper results

```bash
git clone https://github.com/jredondoyuste/mqnm.git
cd mqnm
pip install -e ".[dev]"     
```


#### Dependencies

`numpy`, `scipy`, `matplotlib`, `pandas`, [`qnm`](https://github.com/duetosymmetry/qnm) and
[`jaxqualin`](https://github.com/mhycheung/Jaxqualin), installed with mqnm. The extra `nr`
(`pip install -e ".[nr]"`) adds `sxs` and `h5py`, needed only for the tests against NR waveforms.

### Basic Usage

If it's your first time using this code, go directly to the tutorial `docs/tutorial.ipynb`. 
The most basic example is the following:

```python
import mqnm

b = mqnm.Binary(3, 0.9, 0.9)                     # mass ratio q = m1/m2 >= 1, aligned spins chi1, chi2
f = mqnm.forecast(b, "ET-D", "jaxqualin", criteria=("loo",))

f.detected(300)       # the QNMs detected when the 220 mode has SNR rho_220 = 300
f.table()             # the rho_220 at which each QNM becomes detectable
f.plot()              # the mode diagram of the paper
```

The user can easily change all the inputs:

- Binary: `mqnm.Binary(q, chi1, chi2)`, or `mqnm.Binary.with_chi_f(q, chi_f)`
- Prior: Use a preset (`"pn"`, `"ps"`, `"jaxqualin"`), tweak them, or define a subclass of
  `mqnm.Prior` that overrides any choice (`fundamental`, `overtone`, `mirror_factor`, `axisymmetric`, `sigma_220`).
- Detector: Choose any from `mqnm.detectors.available()`, or add a PSD file (see
  `mqnm/psds/README.md`).
- Criterion: We provide three options in `mqnm.CRITERIA`, or define a new one, `mqnm.Criterion(statistic, threshold)`.
- Analysis settings (start time, window, inclination, mode set): `mqnm.Settings(...)`.


### Structure of the Code

The package, `mqnm/`:

| module | what it does |
|---|---|
| `source.py` | the binary (`Binary`): masses, spins, remnant mass and spin |
| `spectrum.py` | Kerr QNM labels (`Label`), frequencies and spherical-spheroidal mixing, from `qnm` |
| `prior.py`, `pn.py` | the amplitude priors (`Prior`, `PRESETS`), including PN harmonic ratios |
| `detectors.py` | detector PSDs (in `mqnm/psds/`) and antenna patterns |
| `design.py` | the design matrix $G$ central to the linear model $d = G\theta + n$ |
| `detection.py` | the detection criteria (`Criterion`, `CRITERIA`) |
| `forecast.py` | `forecast()`, the `Forecast` result, the channels of the SVD, and $\rho_{220}$ for a physical source |
| `population.py` | how many events of a population show $k$ or more modes |
| `injection.py` | tests of the model on injected data (e.g. NR waveforms) |
| `runs.py`, `io.py` | easy sweeps given a TOML config |
| `plots.py` | the mode diagram |
| `units.py` | geometric and SI units |
| `cli.py` | shell command |

Outside the package:

- `docs/tutorial.ipynb`: the tutorial.
- `figures/`: Reproducing the figures of the paper. The data lives in `figures/data/`.
- `tests/`: `pytest tests`. `MQNM_TEST_TUTORIAL=1 pytest tests/test_tutorial.py` also runs the tutorial.


### Citations

If you find this code useful in your work, please cite

```
@article{RedondoYuste:xxx,
  author        = {Redondo-Yuste, Jaime and Yi, Sophia and Berti, Emanuele},
  title         = {The limits of black hole spectroscopy},
  eprint        = {2612.XXXXX},
  archivePrefix = {arXiv},
  year          = {2026}
}
```
