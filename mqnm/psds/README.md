# Detector noise curves

One file per detector: two columns, frequency [Hz] and ASD [1/sqrt(Hz)], with the header described in
`mqnm/detectors.py`. Add a detector by dropping a file here or in a directory on `$MQNM_PSD_PATH`.

| file | detector | origin |
|---|---|---|
| `O4.txt` | Advanced LIGO, O4 (high) | gwfast `observing_scenarios_paper/aligo_O4high.txt` |
| `Aplus.txt` | LIGO A+ design (O5) | gwfast `observing_scenarios_paper/AplusDesign.txt` |
| `ET-D.txt` | Einstein Telescope ET-D, one 60-degree interferometer | gwfast `ET-0000A-18.txt` |
| `CE-40km.txt`, `CE-20km.txt` | Cosmic Explorer 40 km, 20 km | gwfast `ce_strain/` |
| `O3.txt` | LIGO O3, harmonic mean $2/(1/S_H + 1/S_L)$ of the GWTC-4 reference PSDs, 20-4096 Hz | Zenodo 10.5281/zenodo.16740128 |
| `O4ab.txt` | LIGO O4a + O4b, the same harmonic mean per month of the GWTC-5 reference PSDs, weighted by days | Zenodo 10.5281/zenodo.19500064 |

gwfast: https://github.com/CosmoStatGW/gwfast (Iacovelli et al., arXiv:2207.02771), downloaded 2026-09-24.
LIGO networks are two co-located interferometers (`rotations: 0, 0`). LISA is analytic (`detectors.lisa_psd`).
