"""P-P plot (paper I): cumulative fraction of injections whose truth lies inside the credible region, vs the credible
level, for the sky and the distance; one curve per (M_det, lead) point. Source: results/foreground (stationary-noise
maps = P-P truth configuration; the same injections and noise as pp.py) plus any results/pp with the distance layer
(truth, peak, cloud). Band: 90% pointwise binomial interval for n injections per point.
  python plot_pp.py                     # -> results/fig_pp.pdf, .png
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as B, kstest

import pp

RES = Path(__file__).resolve().parent / "results"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def load():
    sets = {}
    fg = [dict(np.load(f)) for f in sorted(glob.glob(str(RES / "foreground/ev_*.npz")))]
    if fg:
        sets["truth (foreground stat run)"] = (np.array([int(r["point"]) for r in fg]),
                                              np.array([float(r["stat_p_cum_true"]) for r in fg]),
                                              np.array([float(r["stat_dist_p_cum_true"]) for r in fg]))
    R = [dict(np.load(f)) for f in sorted(glob.glob(str(RES / "pp/ev_*.npz")))]
    R = [r for r in R if "truth_dist_p_cum_true" in r]
    for c in ("peak", "cloud"):
        rr = [r for r in R if f"{c}_dist_p_cum_true" in r]
        if len(rr) >= 30:
            sets[f"{c} (P-P run, partial)"] = (np.array([int(r["point"]) for r in rr]),
                                               np.array([float(r[f"{c}_p_cum_true"]) for r in rr]),
                                               np.array([float(r[f"{c}_dist_p_cum_true"]) for r in rr]))
    return sets


def panel(ax, pt, c, title):
    x = np.linspace(0, 1, 201)
    n_typ = int(np.median([np.sum(pt == k) for k in range(len(pp.POINTS))]))
    k = np.arange(n_typ + 1)
    lo, hi = B.ppf(0.05, k, n_typ - k + 1) , B.ppf(0.95, k + 1, n_typ - k)
    ax.fill_between(k / n_typ, np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=1.0), color="#d9d9d9", lw=0,
                    step="mid", label=f"90% band (n={n_typ})")
    ax.plot([0, 1], [0, 1], color="#9c9c9c", lw=1)
    for j, (M, lead) in enumerate(pp.POINTS):
        v = np.sort(c[pt == j])
        if len(v) < 5:
            continue
        p = kstest(v, "uniform").pvalue
        ax.plot(x, np.searchsorted(v, x, side="right") / len(v), color=COL[j], lw=2,
                label=f"{M:.0e}, {lead:g} d (p={p:.2f})".replace("e+0", "e"))
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=title, xlabel="credible level")
    ax.grid(color="#ececec", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    sets = load()
    fig, axes = plt.subplots(len(sets), 2, figsize=(9, 4.3 * len(sets)), squeeze=False)
    for i, (name, (pt, sky, dist)) in enumerate(sets.items()):
        panel(axes[i, 0], pt, sky, f"sky: {name}")
        panel(axes[i, 1], pt, dist, f"distance: {name}")
        axes[i, 0].set_ylabel("fraction of injections")
        axes[i, 1].legend(fontsize=7.5, frameon=False, loc="upper left", title="M_det [Msun], lead (KS p)",
                          title_fontsize=7.5)
        h, l = axes[i, 0].get_legend_handles_labels()
        axes[i, 0].legend(h[-6:], l[-6:], fontsize=7.5, frameon=False, loc="upper left", title="sky KS p",
                          title_fontsize=7.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_pp.{ext}", dpi=150)
    print(RES / "fig_pp.png")


if __name__ == "__main__":
    main()
