"""Foreground figure (paper I): (a) the yearly modulation of the galactic foreground in A and E and their correlation
(lisatools modulation_unequal.dat, units of the yearly mean in A); (b) A90 with modulated noise (stationary PSD:
'mod'; local PSD: 'oracle') over A90 with stationary noise, per injection, vs the stationary A90.
  python plot_foreground.py            # -> results/fig_foreground.pdf, .png
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import foreground as F

RES = Path(__file__).resolve().parent / "results"


def main():
    from bbhx.utils.constants import YRSID_SI
    t, mA, mE, cAE = F.modulation()
    rows = [dict(np.load(f)) for f in sorted(glob.glob(str(RES / "foreground/ev_*.npz")))]
    d = {k: np.array([float(r[k]) for r in rows]) for k in ("stat_a90", "mod_a90", "oracle_a90", "tv_mod_stat")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    day = t / 86400
    for y, lab, c in ((mA, "$m_A$", "#257de0"), (mE, "$m_E$", "#f47230"), (cAE, "$c_{AE}$", "#00b894")):
        a.plot(day, y, color=c, lw=2, label=lab)
    a.axhline(1, color="#9c9c9c", lw=0.8)
    a.axhline(0, color="#9c9c9c", lw=0.8)
    a.set(xlabel="time [d]", ylabel="foreground / yearly mean", xlim=(0, YRSID_SI / 86400), title="(a) modulation")
    a.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    for n, c, lab in (("mod", "#257de0", "modulated noise, stationary PSD"),
                      ("oracle", "#f47230", "modulated noise, local PSD")):
        r = d[f"{n}_a90"] / d["stat_a90"]
        b.scatter(d["stat_a90"], r, s=9, color=c, alpha=0.6, lw=0,
                  label=f"{lab} (median {np.median(r):.2f})")
    b.axhline(1, color="#9c9c9c", lw=0.8)
    b.set(xscale="log", xlabel="A90, stationary noise [deg$^2$]", ylabel="A90 / A90(stationary)",
          ylim=(0.5, 1.6), title=f"(b) {len(rows)} injections; median TV(mod, stat) {np.median(d['tv_mod_stat']):.3f}")
    b.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in (a, b):
        ax.grid(color="#ececec", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_foreground.{ext}", dpi=150)
    print(RES / "fig_foreground.png")


if __name__ == "__main__":
    main()
