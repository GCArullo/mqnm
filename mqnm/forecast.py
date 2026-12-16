"""Which modes a ringdown shows, and from which loudness on: forecast(binary, network) gives the entry rho_220 of
every mode under each detection criterion.

Loudness is measured by rho_220, the expected SNR of the 220 alone in the window [10, 100) M_f (paper Sec. II C). The
prior widths are divided by the rho_220 of the source at unit strain, so that rho_220 = 1 in the problem; a louder
source multiplies every channel strength s_k by its rho_220 and changes nothing else. One SVD therefore gives every
criterion at every loudness, and the distance never enters.
"""

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from . import detection, design, prior as priors
from .detectors import network as find_network
from .source import Binary
from .spectrum import Label, mode_set, modes


@dataclass(frozen=True)
class Settings:
    """Everything about the analysis except the source, the detector and the prior. Times in M_f."""
    t0: float = 10.0                       # start of the analysis window, after the peak of |h_22|
    duration: float = 90.0                 # length of the window
    dt: float = 0.1                        # sampling interval
    l_max: int = 7                         # the mode set: 2 <= l <= l_max, 0 <= n <= n_max,
    n_max: int = 7
    mirrors: bool = True                   #   and the mirror modes (m >= 1) when True: 480 modes
    iota: float = 0.78                     # inclination (about that of GW250114)
    phi: float = 0.0                       # azimuth of the observer, the phase at merger
    sky: tuple = (0.0, 0.0, 0.0)           # (theta, phi, psi) in the detector frame; zeros: overhead
    m_f_det: float = 68.1                  # detector-frame remnant mass in M_sun: converts M_f to seconds for the noise
    rho_window: tuple = (10.0, 90.0, 0.1)  # (t0, duration, dt) of the window in which rho_220 is defined


def _network(net):
    return find_network(net) if isinstance(net, str) else find_network(*net) if isinstance(net[0], str) else tuple(net)


def _problem(binary, net, widths, labels, s: Settings, t0, duration, dt):
    G, N = design.build(modes(binary.chi_f, labels), net, design.TimeGrid(t0, duration, dt), s.iota, s.phi, s.sky, s.m_f_det)
    return detection.problem(G, N, design.real_covariance(widths))


def rho_220(binary: Binary, network, prior="pn", settings=Settings()) -> float:
    """Expected SNR of the 220 alone, with its prior width sigma_220 in units of r h / M and unit strain scale
    (multiply by units.strain_scale for a source at a distance)."""
    pr = priors.get(prior) if isinstance(prior, str) else prior
    lab = [Label(2, 2, 0)]
    pb = _problem(binary, _network(network), pr.widths(binary, lab), lab, settings, *settings.rho_window)
    return float(np.sqrt(np.sum(pb.s ** 2)))


def forecast(binary: Binary, network="ET-D", prior="pn", settings=Settings(), criteria=("loo", "bits", "exclude"),
             show_plot=False) -> "Forecast":
    """The rho_220 at which every mode of the mode set passes each criterion, and at which every channel pair does.

    network: a detector name ("ET-D"), a list of names or PSD files, or Detector objects. prior: a preset name, a Prior,
    or any object with widths(binary, labels). criteria: names in detection.CRITERIA, or a dict name -> Criterion.
    show_plot draws the mode diagram (Forecast.plot).
    """
    net = _network(network)
    pr = priors.get(prior) if isinstance(prior, str) else prior
    labels = mode_set(settings.l_max, settings.n_max, settings.mirrors)
    rho1 = rho_220(binary, net, pr, settings)
    widths = pr.widths(binary, labels) / rho1
    pb = _problem(binary, net, widths, labels, settings, settings.t0, settings.duration, settings.dt)
    crits = criteria if isinstance(criteria, dict) else {c: c for c in criteria}
    fc = Forecast(labels, {name: detection.entry_scale(pb, c) for name, c in crits.items()},
                  detection.pair_entry_scale(pb.s), widths, pb, crits,
                  dict(binary=asdict(binary), network=[d.name for d in net], prior=repr(pr), settings=asdict(settings)))
    if show_plot:
        fc.plot()
    return fc


@dataclass
class Forecast:
    """The result of forecast(): for each criterion, the entry rho_220 of each mode."""
    labels: list
    entry: dict                 # criterion -> the rho_220 at which each mode passes it (inf: never below 1e10)
    pair_entry: np.ndarray      # the rho_220 at which each channel pair passes the Bayes criterion
    widths: np.ndarray          # prior widths in units where rho_220 = 1
    problem: object = field(repr=False, default=None)
    criteria: dict = field(repr=False, default_factory=dict)
    inputs: dict = field(default_factory=dict)

    def order(self, criterion="loo") -> list:
        """(label, entry rho_220) of the modes that ever enter, in order of entry."""
        e = self.entry[criterion]
        return [(self.labels[j], e[j]) for j in np.argsort(e) if np.isfinite(e[j])]

    def detected(self, rho: float, criterion="loo") -> list:
        """The modes that pass the criterion at this rho_220, in order of entry."""
        return [lab for lab, r in self.order(criterion) if r <= rho]

    def count(self, rho, criterion="loo", exclude=()):
        """The number of modes detected at rho_220 (a number or an array), leaving out the labels in exclude."""
        e = np.array([x for lab, x in zip(self.labels, self.entry[criterion]) if str(lab) not in exclude])
        return np.sum(e[:, None] <= np.atleast_1d(rho), axis=0) if np.ndim(rho) else int(np.sum(e <= rho))

    def readings(self, rho: float) -> dict:
        """Each criterion's statistic for every mode at this rho_220. Needs the problem, which save() does not keep."""
        lam = detection.contractions(self.problem, rho)
        return {name: detection.criterion(c).statistic(lam) for name, c in self.criteria.items()}

    def table(self):
        """A pandas table of the entry rho_220 of every mode, earliest first under the first criterion."""
        import pandas as pd
        return pd.DataFrame({"mode": [str(x) for x in self.labels], **self.entry}).sort_values(next(iter(self.entry)))

    def plot(self, criterion="loo", n_max=2, path=None):
        from .plots import mode_diagram
        return mode_diagram([self], criterion=criterion, n_max=n_max, path=path)

    def save(self, stem):
        """Write <stem>.npz with mqnm.io: entries, pair entries and widths, with the inputs and provenance."""
        from . import io
        return io.save(stem, dict(labels=np.array([str(x) for x in self.labels]), pair_entry=self.pair_entry,
                                  widths=self.widths, **{f"entry_{k}": v for k, v in self.entry.items()}),
                       dict(inputs=json.loads(json.dumps(self.inputs, default=str))))

    @classmethod
    def load(cls, path) -> "Forecast":
        from . import io
        z, meta = io.load(path)
        return cls([Label.parse(x) for x in z["labels"]], {k[6:]: z[k] for k in z if k.startswith("entry_")},
                   z["pair_entry"], z["widths"], inputs=meta["inputs"])


@dataclass
class Channels:
    """The channels of the whitened, prior-weighted design N^(-1/2) G P^(1/2) = U S W^T at one rho_220 (paper
    Sec. III C).

    shares[k, j] = W_{Re j, k}^2 + W_{Im j, k}^2 is the share f_{j,k} of mode j in channel k, with each amplitude in
    units of its prior width. The shares of a channel with s_k > 0 sum to 1; a mode of zero prior width has no share.
    Channels come in nearly degenerate pairs (the real and imaginary parts of one complex amplitude). The share of a
    mode in a pair is the mean of its shares in the two channels; it does not depend on how the SVD splits the pair."""
    labels: list
    snr: np.ndarray            # rho_220 s_k, every channel
    shares: np.ndarray         # (channel, mode)
    pair_entry: np.ndarray     # the rho_220 at which each consecutive pair passes the Bayes criterion
    rho: float

    @property
    def n_pairs(self) -> int:
        """The number of channel pairs detected at this rho_220."""
        return int(np.sum(self.pair_entry <= self.rho))

    def detected(self, pairs=True):
        """(snr, shares) of the detected pairs (pairs=True) or of their channels (pairs=False)."""
        n = 2 * self.n_pairs
        snr, sh = self.snr[:n], self.shares[:n]
        if pairs:
            return np.hypot(snr[0::2], snr[1::2]), 0.5 * (sh[0::2] + sh[1::2])
        return snr, sh


def channels(binary: Binary, network="ET-D", prior="pn", settings=Settings(), rho=1.0) -> Channels:
    """Channel SNRs and mode shares at rho_220 = rho (see Channels)."""
    net = _network(network)
    pr = priors.get(prior) if isinstance(prior, str) else prior
    labels = mode_set(settings.l_max, settings.n_max, settings.mirrors)
    rho1 = rho_220(binary, net, pr, settings)
    widths = pr.widths(binary, labels) / rho1
    pb = _problem(binary, net, widths, labels, settings, settings.t0, settings.duration, settings.dt)
    shares = np.sum(pb.M ** 2, axis=1).T  # with a diagonal prior, M_X holds the two rows of W that belong to mode X
    return Channels(labels, rho * pb.s, shares, detection.pair_entry_scale(pb.s), rho)


def physical_rho_220(binary: Binary, network, mass_msun: float, z: float, prior="pn", settings=Settings()) -> float:
    """rho_220 of a source of source-frame total mass mass_msun at redshift z. settings.m_f_det should be the
    detector-frame remnant mass of the same source, binary.m_f * mass_msun * (1 + z)."""
    from .units import luminosity_distance, strain_scale
    return rho_220(binary, network, prior, settings) * strain_scale(mass_msun * (1 + z), luminosity_distance(z))
