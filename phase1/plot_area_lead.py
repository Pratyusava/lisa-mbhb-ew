"""Fig. 7 (paper I): fraction of sources with a 90% sky area below 10, 100 and 1000 deg2 vs lead time, per source-frame
mass (columns) and redshift (curves). Fraction over all N_DRAW sources of a cell (sources below SNR 8 count as not
localized), so the curves have no selection bias. Source: results/area_lead (area_lead.py; intrinsics at truth).
  python plot_area_lead.py              # -> results/fig7_area_lead.pdf, .png
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import area_lead as A

RES = Path(__file__).resolve().parent / "results"
THRESH = [10, 100, 1000]                                                    # deg2
ZCOL = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]              # one hue, light (z 0.5) -> dark (z 5)


def main():
    rows = [dict(np.load(f)) for f in sorted(glob.glob(str(RES / "area_lead/ev_*.npz")))]
    leads = np.array(A.LEADS)
    fig, axes = plt.subplots(len(THRESH), len(A.M_SRC), figsize=(12, 8.2), sharex=True, sharey=True)
    for c, M in enumerate(A.M_SRC):
        for zi, z in enumerate(A.Z):
            a = np.array([r["a90"] for r in rows if float(r["M_src"]) == M and float(r["z"]) == z])
            for t, th in enumerate(THRESH):
                frac = (np.nan_to_num(a, nan=np.inf) < th).mean(0)
                ax = axes[t, c]
                ax.plot(leads, frac, color=ZCOL[zi], lw=2, marker="o", ms=4, label=f"z = {z:g}")
        axes[0, c].set_title(f"M = {M:.0e} Msun".replace("e+0", "e"))
    for t, th in enumerate(THRESH):
        axes[t, 0].set_ylabel(f"fraction with A90 < {th} deg$^2$")
    for ax in axes.flat:
        ax.set_xscale("log")
        ax.set_xlim(80, 0.18)                                                # time runs left to right
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([60, 30, 14, 7, 3, 1, 0.25])
        ax.set_xticklabels(["60", "30", "14", "7", "3", "1", "0.25"])
        ax.minorticks_off()
        ax.grid(color="#ececec", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("lead time before merger [d]")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig7_area_lead.{ext}", dpi=150)
    print(RES / "fig7_area_lead.png")


if __name__ == "__main__":
    main()
