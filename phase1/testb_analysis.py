"""Test B analysis: chunked vs exact-response sky maps (results/testb.npz).

Writes results/testb_table.txt and results/fig2_testb (.pdf, .png):
  left: 90% area ratio chunked/exact per event, by (M_det, lead, SNR) point and chunk length, with the 2x band;
  right: exact and 1-day-chunk maps of one well-localized event, 90% contours, truth marked.
Criterion (plan): A90 ratio within [1/2, 2] and the truth inside the chunked 90% region whenever it is inside
the exact one.
"""
from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

RES = Path(__file__).resolve().parent / "results"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SEQ = ["#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac"]
CHUNK_COLORS = [SEQ[2], SEQ[5], SEQ[9]]                   # 0.5, 1, 2 d: light -> dark with length
MAP_CMAP = LinearSegmentedColormap.from_list("seq", ["#ffffff"] + SEQ)


def probs(ln):
    p = np.exp(ln - ln.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def summaries(d):
    pe, pc = probs(d["ln_exact"].astype(float)), probs(d["ln_chunk"].astype(float))   # (P, D, Npix), (P, D, W, Npix)
    ratio = d["chunk_a90"] / d["exact_a90"][..., None]
    tv = 0.5 * np.abs(pc - pe[:, :, None]).sum(-1)                                     # total-variation distance
    in_e = d["exact_p_cum_true"] <= 0.9
    in_c = d["chunk_p_cum_true"] <= 0.9
    return ratio, tv, in_e, in_c


def label(pt):
    return f"{pt[0]:.0e} M$_\\odot$, {pt[1]:g} d, SNR {pt[2]:g}".replace("e+0", "e")


def write_table(d):
    ratio, tv, in_e, in_c = summaries(d)
    P, D, W = ratio.shape
    lines = ["Test B: chunked vs exact-response sky maps, intrinsics fixed at truth. (2,2), q = 0.5, chi = 0, "
             f"cutoff 0.1 mHz, nside {int(d['nside'])}, {D} draws per point, one noise realization each.",
             "ratio = A90(chunked) / A90(exact); TV = total-variation distance between the maps (0 = identical, 1 = "
             "disjoint); cover = events with the truth inside the 90% region (exact / chunked).", ""]
    lines.append(f"{'M_det':>8} {'lead':>5} {'SNR':>4} {'A90 exact (med, range)':>24} | "
                 + " | ".join(f"chunk {w:g} d: ratio med [min, max]  TV med (max)  cover" for w in d["chunks"]))
    for ip, pt in enumerate(d["points"]):
        a = d["exact_a90"][ip]
        row = f"{pt[0]:8.0e} {pt[1]:5g} {pt[2]:4g} {np.median(a):9.0f} [{a.min():6.0f}, {a.max():6.0f}] | "
        cells = []
        for w in range(W):
            r = ratio[ip, :, w]
            cells.append(f"{np.median(r):.3f} [{r.min():.3f}, {r.max():.3f}]  {np.median(tv[ip, :, w]):.3f} "
                         f"({tv[ip, :, w].max():.3f})  {in_e[ip].sum()}/{in_c[ip, :, w].sum()}")
        lines.append(row + " | ".join(cells))
    ok = (ratio >= 0.5) & (ratio <= 2) & (in_c | ~in_e[..., None])
    lines += ["", "Criterion (ratio in [0.5, 2], truth covered by chunked whenever covered by exact): "
              + ", ".join(f"{w:g} d: {ok[..., i].sum()}/{P * D}" for i, w in enumerate(d["chunks"])),
              "Mean runtime per map (nside {:d}): exact {:.0f} s; chunked ".format(int(d["nside"]), d["t_exact"].mean())
              + ", ".join(f"{w:g} d {d['t_chunk'][..., i].mean():.1f} s ({d['n_chunk'][..., i].mean():.0f} chunks)"
                          for i, w in enumerate(d["chunks"]))]
    (RES / "testb_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def contour_level(p, frac=0.9):
    s = np.sort(p)[::-1]
    return s[np.searchsorted(np.cumsum(s), frac)]


def plot(d, ev=None):
    ratio, tv, _, _ = summaries(d)
    P, D, W = ratio.shape
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(13, 4.6))
    ax = fig.add_axes([0.065, 0.24, 0.47, 0.64])
    ax.axhspan(0.5, 2.0, color=GRID, zorder=0)
    ax.axhline(1.0, color=INK2, lw=0.8, ls="--", zorder=1)
    for w in range(W):
        x = np.arange(P)[:, None] + (w - 1) * 0.22 + np.linspace(-0.06, 0.06, D)[None]
        ax.scatter(x.ravel(), ratio[:, :, w].ravel(), s=16, color=CHUNK_COLORS[w], edgecolor="white", lw=0.5,
                   zorder=3, label=f"{d['chunks'][w]:g}-day chunks")
    ax.set_yscale("log")
    lo, hi = min(0.4, ratio.min() / 1.2), max(2.5, ratio.max() * 1.2)
    ax.set_ylim(lo, hi)
    ax.set_xticks(range(P))
    ax.set_xticklabels([label(pt).replace(", ", "\n", 1) for pt in d["points"]], fontsize=7.5)
    ax.set_ylabel("area ratio")
    ax.set_title("90% area, chunked / exact (grey band: criterion)", loc="left", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color=GRID, lw=0.6)

    if ev is None:                                         # best-localized event of the high-SNR points
        ip, k = np.unravel_index(np.argmin(np.where(d["points"][:, 2][:, None] >= 25, d["exact_a90"], np.inf)),
                                 d["exact_a90"].shape)
    else:
        ip, k = ev
    nside = int(d["nside"])
    tp = int(d["true_pix"][ip, k])
    th, ph = hp.pix2ang(nside, tp)
    pe = probs(d["ln_exact"][ip, k].astype(float))
    pc = probs(d["ln_chunk"][ip, k, 1].astype(float))
    vmax = max(pe.max(), pc.max())
    field = float(np.clip(5 * np.sqrt(d["exact_a90"][ip, k]), 20, 120))      # deg across
    rot = (np.degrees(ph), 90 - np.degrees(th))
    for j, (p, name) in enumerate([(pe, "exact response"), (pc, "1-day chunks")]):
        hp.gnomview(p, fig=fig.number, sub=(1, 5, 4 + j), rot=rot, xsize=400, reso=field * 60 / 400, cmap=MAP_CMAP,
                    min=0, max=vmax, cbar=False, title="", notext=True, margins=(0.005, 0.2, 0.005, 0.1))
        hp.projscatter(th, ph, marker="*", s=80, color="#f47230", edgecolor=INK, lw=0.4)
        hp.graticule(dpar=10, dmer=10, color=INK2, alpha=0.3, lw=0.4)
        plt.gca().set_title(f"{name}: A90 = {[d['exact_a90'], d['chunk_a90'][..., 1]][j][ip, k]:.0f} deg$^2$",
                            fontsize=9, color=INK)
    fig.text(0.785, 0.06, f"{label(d['points'][ip])}, draw {k}; ecliptic, nside {nside}, "
             f"{field:.0f}° field; star: truth.\nTV distance between the maps "
             f"{tv[ip, k, 1]:.3f}.", ha="center", fontsize=7.5, color=INK2)
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig2_testb.{ext}", dpi=200)
    plt.close(fig)


def main():
    d = dict(np.load(RES / "testb.npz"))
    write_table(d)
    plot(d)


if __name__ == "__main__":
    main()
