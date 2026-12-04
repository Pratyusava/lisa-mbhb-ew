"""Cadence figure (paper I): allowed map age vs lead time. Per map, the age is the longest an older map stays usable
(its 90% region holds >= 80% of the newer map and is <= 1.25x its area; cadence.allowed_age). Median per P-P point
and log-lead bin over maps whose age is not censored by the schedule (older map = the first map, at 2x the P-P lead);
open triangles: bins where most ages are censored (lower limits); filled down-triangles: median age 0 (even the
6-h-old map fails). Ages are quantized by the schedule (1 d, then 6 h).
  python plot_cadence.py               # -> results/fig_cadence.pdf, .png
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cadence as C
import pp

RES = Path(__file__).resolve().parent / "results"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def main():
    rows = [dict(np.load(f)) for f in sorted(glob.glob(str(RES / "cadence/ev_*.npz")))]
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    x = np.logspace(np.log10(0.2), np.log10(70), 50)
    for k, lab in ((5, "lead/5"), (10, "lead/10")):
        ax.plot(x, x / k, color="#9c9c9c", lw=1, ls="--" if k == 5 else ":")
        ax.text(45, 45 / k * 1.2, lab, color="#6b6b6b", fontsize=8, ha="center")
    for ip, (M, lead_pp) in enumerate(pp.POINTS):
        rr = [r for r in rows if int(r["point"]) == ip]
        lead = np.concatenate([r["lead"] for r in rr])
        age = np.concatenate([C.allowed_age(r["lead"], (r["hold"] >= C.HOLD_MIN)
                                            & (r["a90"][:, None] <= C.AREA_MAX * r["a90"][None, :])) for r in rr])
        first = np.concatenate([np.full(len(r["lead"]), r["lead"][0]) for r in rr])
        cens = np.isclose(age, first - lead)
        edges = np.logspace(np.log10(0.24), np.log10(61), 11)
        xc, med, lim = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (lead > a) & (lead <= b)
            if m.sum() < 10:
                continue
            xc.append(np.sqrt(a * b))
            lim.append(cens[m].mean() > 0.5)
            med.append(np.median(age[m]) if lim[-1] else np.median(age[m & ~cens]))
        xc, med, lim = map(np.array, (xc, med, lim))
        lab = f"{M:.0e}, {lead_pp:g} d".replace("e+0", "e")
        z = med <= 0                                                      # not even the previous (6 h) map usable
        ok = ~lim & ~z
        ax.plot(xc[ok], med[ok], color=COL[ip], lw=2, marker="o", ms=5, label=lab)
        ax.plot(xc[z], np.full(z.sum(), 0.12), ls="none", marker="v", ms=6, color=COL[ip])
        ax.plot(xc[lim], med[lim], ls="none", marker="^", ms=6, mfc="white", mec=COL[ip], mew=1.5)
    ax.set(xscale="log", yscale="log", xlim=(70, 0.2), ylim=(0.08, 20), xlabel="lead time before merger [d]",
           ylabel="allowed map age [d]")
    ax.grid(color="#ececec", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, title="M_det [Msun], P-P lead", title_fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_cadence.{ext}", dpi=150)
    print(RES / "fig_cadence.png")


if __name__ == "__main__":
    main()
