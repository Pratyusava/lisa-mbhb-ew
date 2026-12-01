"""Figure 3: one P-P injection's sky map with intrinsics fixed at the truth vs marginalized with the Eryn cloud
(results/pp/ev_00000.npz -> results/fig3_cloud.pdf/.png). Ecliptic Mollweide, nside 64, star: truth."""
from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import localizer as L

RES = Path(__file__).resolve().parent / "results"
INK, INK2 = "#191919", "#666666"
SEQ = ["#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac"]
CMAP = LinearSegmentedColormap.from_list("seq", ["#ffffff"] + SEQ)


def main(i=0, nside=64):
    d = np.load(RES / "pp" / f"ev_{i:05d}.npz")
    fig = plt.figure(figsize=(11, 3.6))
    maps = {k: L.flatten(d[f"{k}_uniq"], d[f"{k}_prob"].astype(float), nside) for k in ("truth", "cloud")}
    vmax = max(m.max() for m in maps.values())
    th, ph = 0.5 * np.pi - float(d["beta"]), float(d["lam"])
    for j, (k, name) in enumerate([("truth", "intrinsics fixed at truth"), ("cloud", "Eryn template cloud")]):
        hp.mollview(maps[k], fig=fig.number, sub=(1, 2, j + 1), nest=True, cmap=CMAP, min=0, max=vmax, cbar=False,
                    title="", notext=True)
        hp.projscatter(th, ph, marker="*", s=90, color="#f47230", edgecolor=INK, lw=0.4)
        hp.graticule(dpar=30, dmer=60, color=INK2, alpha=0.3, lw=0.4)
        plt.gca().set_title(f"{name}: A90 = {float(d[k + '_a90']):.0f} deg$^2$, truth at "
                            f"{float(d[k + '_p_cum_true']):.2f}", fontsize=9, color=INK)
    M = float(np.exp(d["theta"][0]) * (1 + d["theta"][1]) ** 1.2 / d["theta"][1] ** 0.6)
    fig.text(0.5, 0.03, f"Injection {i}: M_det = {M:.1e} Msun, q = {float(d['theta'][1]):.2f}, chi = "
             f"({float(d['theta'][2]):+.2f}, {float(d['theta'][3]):+.2f}), SNR {float(d['snr']):.1f}; ecliptic Mollweide.",
             ha="center", fontsize=8, color=INK2)
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig3_cloud.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
