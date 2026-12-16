"""Figure 1: the framework, from four inputs to the modes detectable at a given SNR.

Four coloured boxes, one per input, each with a schematic picture, the options mqnm offers and its entry point:
(i) the source (remnant, orientation, QNM set), (ii) the amplitude prior (PN, PS, jaxqualin), (iii) the detector
(LIGO A+, CE, ET-D, LISA) and (iv) the detection criterion. The first three meet in the linear model d = G theta + n
and its Gaussian posterior; with the criterion, forecast() returns the bottom panel: each mode, ordered by the
rho_220 at which it passes E_d[ln B] >= 3, for an equal-mass non-spinning binary seen by ET-D at t0 = 10 M_f
(PN prior, e_OT = 10, iota = 0.78).

The pictures are schematic. Two of them are computed: the prior violins (the density of |C| for the 220, 221 and 440
under each prior, relative to its sigma_220) and the mode ladder. Sized for a two-column figure*: 7.0 x 5.2 in.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon

from mqnm import io
from mqnm import prior as priors
from mqnm.forecast import Settings, forecast
from mqnm.source import Binary
from mqnm.spectrum import Label, mode_set

NAME = "fig01_flowchart"
CONFIG = dict(q=1.0, chi1=0.0, chi2=0.0, network="ET-D", prior="pn", iota=0.78, t0=10.0, n_ladder=8,
              violin_priors=["pn", "ps", "jaxqualin"], violin_modes=["220", "221", "440"])
VIOLIN_MODES = CONFIG["violin_modes"]


def compute(stem):
    """The mode ladder (the first n_ladder modes to enter and their entry rho_220) and the violin widths."""
    b = Binary(CONFIG["q"], CONFIG["chi1"], CONFIG["chi2"])
    st = Settings(iota=CONFIG["iota"], t0=CONFIG["t0"])
    fc = forecast(b, CONFIG["network"], CONFIG["prior"], st, criteria=("loo",))
    order = fc.order("loo")[:CONFIG["n_ladder"]]
    labels = [Label.parse(x) for x in VIOLIN_MODES]
    violins = {f"violin_{p}": priors.get(p).widths(b, labels) / priors.get(p).sigma_220(b)
               for p in CONFIG["violin_priors"]}
    return io.save(stem, dict(ladder_labels=np.array([str(lab) for lab, _ in order]),
                              ladder_entry=np.array([r for _, r in order]),
                              n_modes=np.array(len(mode_set(st.l_max, st.n_max, st.mirrors))), **violins),
                   dict(chi_f=b.chi_f), CONFIG)


# colours of the schematic: ink, muted text, hairlines; one colour per input
INK, MUTED, HAIR = "#241C14", "#7A6A55", "#DAD4C5"
RED, BLUE, OCHRE, PURPLE = "#C23649", "#3A6EA5", "#C0803C", "#8A5A9E"
DK = "#7E4E1A"
MONO = dict(family="monospace", fontsize=5.6)


def plot(data, out):
    z, _ = io.load(data)
    fig = plt.figure(figsize=(7.0, 5.2))
    ov = fig.add_axes([0, 0, 1, 1], zorder=-1)
    ov.set_xlim(0, 1), ov.set_ylim(0, 1), ov.axis("off")


    def arrow(p, q, rad=0.0, color=INK, lw=1.0, ax=ov, transform=None, hl=4.5, hw=2.2, **kw):
        ax.add_patch(FancyArrowPatch(p, q, transform=transform or ax.transAxes, connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle=f"-|>,head_length={hl},head_width={hw}", lw=lw, color=color,
                                     shrinkA=0, shrinkB=0, **kw))


    # ----------------------------------------------------------------------------------------- module boxes
    BOX_Y, BOX_H, BOX_W = 0.565, 0.42, 0.228
    XS = [0.012, 0.259, 0.506, 0.753]


    def module(i, num, title, color, options, code):
        x = XS[i]
        for kw in (dict(fc=color, alpha=0.07, lw=0), dict(fill=False, ec=color, lw=0.9)):
            ov.add_patch(FancyBboxPatch((x, BOX_Y), BOX_W, BOX_H, boxstyle="round,pad=0,rounding_size=0.018", **kw))
        ov.text(x + 0.012, BOX_Y + BOX_H - 0.028, num, fontsize=8, color=color, va="center")
        ov.text(x + BOX_W / 2 + 0.008, BOX_Y + BOX_H - 0.028, title, fontsize=9.5, color=color, ha="center",
                va="center")
        top = BOX_Y + 0.058 + 0.03 * (len(options) - 1)
        for k, s in enumerate(options):
            ov.text(x + 0.014, top - 0.03 * k, r"$\cdot$ " + s, fontsize=6.6, color=INK, va="center")
        ov.text(x + BOX_W / 2, BOX_Y + 0.02, code, color=color, ha="center", va="center", **MONO)
        rect = ([x + 0.015, top + 0.025, BOX_W - 0.03, BOX_Y + BOX_H - 0.045 - top - 0.025] if options else
                [x + 0.01, BOX_Y + 0.04, BOX_W - 0.02, BOX_H - 0.085])
        ax = fig.add_axes(rect)
        ax.axis("off")
        return ax


    # (i) source: the remnant ------------------------------------------------------------------------------
    ax = module(0, "(i)", "Source", BLUE,
                [r"$q,\ \chi_1,\ \chi_2\ \to\ M_f,\ \chi_f$", r"$\iota,\ \varphi$, sky, $t_0$",
                 r"Kerr QNMs: $\ell,\,n\leq 7$ + mirrors", rf"{int(z['n_modes'])} modes in total"],
                "Binary(q, chi1, chi2), Settings()")
    ax.set_xlim(-1.75, 1.75), ax.set_ylim(-1.0, 1.55), ax.set_aspect("equal")
    ax.add_patch(Ellipse((0, 0), 2.6, 0.62, fill=False, ec=MUTED, lw=0.7, ls=(0, (3, 2)), alpha=0.8))   # the orbit
    for r, a in [(0.62, 0.10), (0.52, 0.18)]:                                                             # a glow
        ax.add_patch(Circle((0, 0), r, color=BLUE, alpha=a, lw=0))
    ax.add_patch(Circle((0, 0), 0.40, color=INK, zorder=3))
    arrow((-0.55, -0.12), (0.55, -0.12), rad=0.35, color=BLUE, lw=0.9, ax=ax, transform=ax.transData, hl=3, hw=1.6,
          zorder=4)                                                                                         # rotation
    arrow((0, 0.40), (0, 1.32), color=BLUE, lw=1.6, ax=ax, transform=ax.transData, hl=4, hw=2, zorder=4)  # spin
    ax.text(0.12, 1.28, r"$\chi_f$", fontsize=8.5, color=BLUE, va="center")
    arrow((-1.3, 0.0), (-1.3, 0.85), color=INK, lw=0.9, ax=ax, transform=ax.transData, hl=3.5, hw=1.8)    # L, aligned
    ax.text(-1.38, 0.95, r"$\hat L$", fontsize=8, color=INK, ha="center", va="bottom")
    iota = CONFIG["iota"]
    p0, p1 = (0.44 * np.sin(iota), 0.44 * np.cos(iota)), (1.45 * np.sin(iota), 1.45 * np.cos(iota))
    arrow(p0, p1, color=INK, lw=0.9, ax=ax, transform=ax.transData, hl=3.5, hw=1.8, zorder=4)            # observer
    ax.text(p1[0] + 0.05, p1[1] - 0.05, r"$\hat N$", fontsize=8, color=INK, va="center")
    ax.add_patch(Arc((0, 0), 1.5, 1.5, theta1=90 - np.degrees(iota), theta2=90, lw=0.7, color=INK, zorder=4))
    ax.text(0.26, 0.86, r"$\iota$", fontsize=8, color=INK)
    ax.text(0.0, -0.72, r"$M_f$", fontsize=8.5, color=INK, ha="center", va="center")

    # (ii) amplitude prior ---------------------------------------------------------------------------------
    ax = module(1, "(ii)", "Amplitude prior", RED,
                ["PN: 1PN + leading spin-orbit", "PS: fits to NR multipoles", "jaxqualin: NR QNM hyperfits"],
                'prior.get("pn" | "ps" | ...)')
    vlabs = [Label.parse(x) for x in VIOLIN_MODES]
    u = np.linspace(-3.4, 1.8, 300)
    for k, (pt, st) in enumerate([("pn", dict(color=RED, lw=0.9)),
                                  ("ps", dict(color=INK, lw=0.6, dashes=(3, 2))),
                                  ("jaxqualin", dict(color=INK, lw=0.6, dashes=(1, 1.5)))]):
        sig = z[f"violin_{pt}"]
        for j, s in enumerate(sig):
            r = 10 ** u
            p = r ** 2 / s ** 2 * np.exp(-r ** 2 / s ** 2)
            p /= p.max()
            m = p > 3e-3
            xs, ys = np.r_[j - 0.36 * p[m], (j + 0.36 * p[m])[::-1]], np.r_[u[m], u[m][::-1]]
            if k == 0:
                ax.fill(xs, ys, color=RED, alpha=0.25, lw=0)
            ax.plot(np.r_[xs, xs[0]], np.r_[ys, ys[0]], **st)
    ax.set_xlim(-0.6, 2.6), ax.set_ylim(-3.9, 2.0)
    for j, l in enumerate(vlabs):
        ax.text(j, -3.85, rf"${l}$", fontsize=6.5, color=RED, ha="center", va="bottom")
    ax.text(-0.58, 1.95, r"$|C_{\ell mn}|$", fontsize=6.5, color=MUTED, va="top")

    # (iii) detector: icons, ground-based arms roughly to relative scale ------------------------------------
    ax = module(2, "(iii)", "Detector", OCHRE, [], 'detectors.network("ET-D")')
    ax.set_xlim(0, 4), ax.set_ylim(0, 4.75), ax.set_aspect("equal")


    def ell(vx, vy, arm, lw, dot):
        ax.plot([vx + arm, vx, vx], [vy, vy, vy + arm], color=OCHRE, lw=lw, solid_capstyle="round",
                solid_joinstyle="round")
        ax.add_patch(plt.Rectangle((vx - dot, vy - dot), 2 * dot, 2 * dot, color=DK, zorder=3))
        for e in [(vx + arm, vy), (vx, vy + arm)]:
            ax.add_patch(Circle(e, 0.8 * dot, color=DK, zorder=3))


    ell(0.3, 3.85, 0.5, 1.2, 0.055)                                                       # LIGO A+: 4 km
    ax.text(0.55, 3.62, "LIGO", fontsize=6.5, color=DK, ha="center", va="center")
    ell(1.6, 2.65, 2.0, 2.4, 0.09)                                                        # CE: 40 km
    ax.text(2.35, 3.25, "CE", fontsize=7.5, color=DK, ha="center", va="center")
    et = np.array([[0.12, 0.2], [2.02, 0.2], [1.07, 0.2 + 1.9 * np.sqrt(3) / 2]])         # ET: 10 km triangle
    ax.add_patch(Polygon(et, closed=True, fill=False, ec=OCHRE, lw=2.0, joinstyle="round"))
    for v in et:
        ax.add_patch(Circle(v, 0.08, color=DK, zorder=3))
    ax.text(1.07, 0.72, "ET-D", fontsize=7.5, color=DK, ha="center", va="center")

    # LISA, in space: the Sun, the Earth's orbit, the Earth, and the constellation trailing it
    sun = np.array([2.5, 0.42])
    for r, a in [(0.34, 0.12), (0.25, 0.25)]:
        ax.add_patch(Circle(sun, r, color="#E9A93A", alpha=a, lw=0, zorder=2))
    ax.add_patch(Circle(sun, 0.16, color="#E9A93A", zorder=3))
    R = 1.45
    ax.add_patch(Arc(sun, 2 * R, 2 * R, theta1=14, theta2=86, color=MUTED, lw=0.6, ls=(0, (1, 1.6)), zorder=2))
    earth = sun + R * np.array([np.cos(np.radians(68)), np.sin(np.radians(68))])
    ax.add_patch(Circle(earth, 0.09, color=BLUE, zorder=3))
    c = sun + R * np.array([np.cos(np.radians(40)), np.sin(np.radians(40))])
    tri = c + 0.3 * np.array([[np.cos(a), np.sin(a)] for a in np.radians([20, 140, 260])])
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        ax.plot(*np.c_[tri[a], tri[b]], color=RED, lw=0.8, alpha=0.8, zorder=3)
    for v in tri:
        ax.add_patch(Circle(v, 0.06, color=DK, zorder=4))
    ax.text(3.55, 2.15, "LISA", fontsize=7.5, color=DK, ha="center", va="center", zorder=4)

    # (iv) criterion ---------------------------------------------------------------------------------------
    ax = module(3, "(iv)", "Criterion", PURPLE,
                [r"information: $I(C_X;d)\geq 2$ bits", r"Bayes factor: $\mathbb{E}_d[\ln\mathcal{B}_X]\geq 3$",
                 r"zero excluded at $3\sigma$, $P_d\geq\frac{1}{2}$", r"SVD channels: $s_k>1$"],
                'criteria=("loo", "bits", ...)')
    ax.set_xlim(0, 400), ax.set_ylim(250, 10), ax.set_aspect("equal")
    ax.plot([20, 380], [200, 200], color=HAIR, lw=0.7), ax.plot([110, 110], [20, 240], color=HAIR, lw=0.7)
    ax.add_patch(Circle((235, 112), 92, fill=False, ec=MUTED, lw=0.9, ls=(0, (4, 3))))
    ax.add_patch(Ellipse((265, 85), 150, 70, angle=30, fill=False, ec=PURPLE, lw=0.8, ls=(0, (3, 2))))
    ax.add_patch(Ellipse((265, 85), 62, 28, angle=30, fc=PURPLE, alpha=0.35, lw=0))
    ax.add_patch(Ellipse((265, 85), 62, 28, angle=30, fill=False, ec=PURPLE, lw=1.0))
    ax.add_patch(Circle((110, 200), 8, color=INK, zorder=4))
    ax.text(30, 232, r"$C_X=0$", fontsize=6, color=INK)
    ax.text(345, 232, "prior", fontsize=6, color=MUTED, ha="center")
    ax.text(345, 30, "posterior", fontsize=6, color=PURPLE, ha="center")

    # ----------------------------------------------------------------------------------------- central block
    X0, X1, Y0, Y1 = 0.3, 0.7, 0.345, 0.525
    for kw in (dict(fc=HAIR, alpha=0.25, lw=0), dict(fill=False, ec=INK, lw=0.9)):
        ov.add_patch(FancyBboxPatch((X0, Y0), X1 - X0, Y1 - Y0, boxstyle="round,pad=0,rounding_size=0.015", **kw))
    y_eq = 0.478
    for dx, s, c in [(-0.11, r"$d$", INK), (-0.07, r"$=$", INK), (-0.025, r"$G$", BLUE), (0.02, r"$\theta$", RED),
                     (0.065, r"$+$", INK), (0.11, r"$n$", OCHRE)]:
        ov.text(0.5 + dx, y_eq, s, fontsize=19, color=c, ha="center", va="center")
    ov.plot([X0 + 0.04, X1 - 0.04], [0.432, 0.432], color=HAIR, lw=0.7)
    ov.text(0.5, 0.405, r"$p(\theta\,|\,d)=\mathcal{N}(\theta;\,\hat\theta,\,\Sigma)$", fontsize=9, color=INK,
            ha="center", va="center")
    ov.text(0.5, 0.367, r"$\Sigma^{-1}=P^{-1}+G^{T}N^{-1}G,\qquad\hat\theta=\Sigma\,G^{T}N^{-1}d$", fontsize=8.5,
            color=INK, ha="center", va="center")

    # arrows into the block, each labelled with the fiducial choice
    LAB = dict(fontsize=6.6, va="center")
    arrow((0.126, BOX_Y), (X0, 0.455), rad=0.3, color=BLUE, lw=1.2)
    ov.text(0.215, 0.525, r"$q=1$, $\iota=0.78$", color=BLUE, ha="left", **LAB)
    ov.text(0.215, 0.5, r"$t_0=10\,M_f$", color=BLUE, ha="left", **LAB)
    arrow((0.373, BOX_Y), (0.385, Y1), color=RED, lw=1.2)
    ov.text(0.385, 0.546, "PN", color=RED, ha="left", **LAB)
    arrow((0.62, BOX_Y), (0.615, Y1), color=OCHRE, lw=1.2)
    ov.text(0.625, 0.546, "ET-D", color=OCHRE, ha="left", **LAB)

    # forecast(), fed by the block and the criterion
    y_fc = 0.3
    ov.text(0.5, y_fc, "forecast(binary, network, prior, settings, criteria)", color=INK, ha="center", va="center",
            **MONO)
    arrow((0.5, Y0), (0.5, y_fc + 0.017), color=INK, lw=1.0)
    arrow((0.867, BOX_Y), (0.69, y_fc), rad=-0.35, color=PURPLE, lw=1.2)
    ov.text(0.83, 0.47, r"$\mathbb{E}_d[\ln\mathcal{B}_X]\geq 3$", color=PURPLE, ha="right", **LAB)
    arrow((0.5, y_fc - 0.017), (0.5, 0.255), color=INK, lw=1.0)


    # ----------------------------------------------------------------------------------------- the result
    order = [(Label.parse(x), r) for x, r in zip(z["ladder_labels"], z["ladder_entry"])]
    XMAX = 5e3
    la = fig.add_axes([0.075, 0.06, 0.90, 0.18])
    SHADE = {0: RED, 1: BLUE, 2: OCHRE}
    for k, (lab, r) in enumerate(order):
        c = SHADE.get(lab.n, INK)
        la.barh(k, XMAX - r, left=r, height=0.62, color=c, alpha=0.22, lw=0)
        la.plot([r], [k], "o", ms=3.4, fillstyle="full", mfc=c, mec=c, zorder=3)
        la.text(r / 1.12, k, rf"${lab}$", fontsize=7.5, color=c, ha="right", va="center")
    for x in (10, 100, 1000):
        la.axvline(x, color=HAIR, lw=0.6, zorder=0)
    la.set_xscale("log"), la.set_xlim(2, XMAX), la.set_ylim(len(order) - 0.4, -0.6)
    for s in ("top", "right", "left"):
        la.spines[s].set_visible(False)
    la.spines["bottom"].set_color(MUTED)
    la.tick_params(which="both", top=False, right=False, left=False, colors=MUTED, labelcolor=MUTED, labelsize=7,
                   length=2.5)
    la.minorticks_off()
    la.set_yticks([])
    la.set_xticks([3, 10, 30, 100, 300, 1000, 3000], ["3", "10", "30", "100", "300", "1000", "3000"])
    la.set_xlabel(r"$\rho_{220}$", color=MUTED, fontsize=8, labelpad=1)
    ov.text(0.075, 0.262, "Modes detectable at a given SNR", fontsize=9.5, color=PURPLE, va="center")
    for k, (s, c) in enumerate([("fundamental", RED), ("1st overtone", BLUE), ("2nd overtone", OCHRE)]):
        la.text(0.01 + 0.105 * k, 0.30, s, transform=la.transAxes, fontsize=6.5, color=c, va="center")
    la.text(0.01, 0.11, r"$(q,\,\chi_f,\,t_0)=(1,\,0.69,\,10\,M_f)$", transform=la.transAxes, fontsize=7,
            color=MUTED, va="center")

    fig.savefig(f"{out}.pdf", metadata={"CreationDate": None})
    fig.savefig(f"{out}.png", dpi=300, metadata={"Software": None})
    plt.close(fig)
    return out
