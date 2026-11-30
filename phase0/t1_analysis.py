"""Test 1 analysis: lead time at which SNR reaches 8, on (M_src, z), from results/t1_snr.npz.

M_det = M_src (1 + z) and SNR scales as D_REF / D_L(z) (Planck18), both exact for the waveform.
'22' = SNR a (2,2)-only template recovers; 'full' = coherent SNR of all six PhenomHM modes.

Writes to results/: t1_table.txt, t1_leadtime.npz, fig0_psd, fig1_leadtime, fig1b_leadtime_vs_mass
(.pdf and .png).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import Planck18
from matplotlib.colors import BoundaryNorm, ListedColormap

from t1_snr_vs_time import CUTOFFS, T_DATA, psd_AE

RES = Path(__file__).resolve().parent / "results"
SNR_THR = 8.0
DAY = 86400.0
M_SRC = np.logspace(5, 7, 81)
Z = np.linspace(0.2, 5.0, 97)
CORE = dict(m=(1e5, 3e6), z=(0.5, 3.0))                   # core regime, dashed box in Fig. 1

# Chart ink and palette: dataviz reference palette; blue/orange validated for CVD separation.
INK, INK2, INK3, GRID, AXIS = "#191919", "#666666", "#9c9c9c", "#e7e7e7", "#c2c2c2"
CUT_COLORS = ["#257de0", "#f47230"]                        # 0.1 mHz, 0.03 mHz in every figure
SEQ = ["#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
       "#1b64be", "#1757ac"]
LEVELS_D = np.array([1 / 24, 6 / 24, 1, 3, 7, 14, 30, 60, 91, 182, 365])
LEVEL_NAMES = ["1 h", "6 h", "1 d", "3 d", "1 wk", "2 wk", "1 mo", "2 mo", "3 mo", "6 mo", "1 yr"]
MASS_LABEL = r"Total source-frame mass $M_{\rm src}$ [$M_\odot$]"


# ---------------------------------------------------------------- lead time

def snr_per_draw(d):
    """SNR at D_REF per draw, shape (cfg, M_det, draw, dt, cutoff), for '22' and 'full'."""
    return {"22": np.sqrt(d["snr2"][:, :, :, 0]),
            "full": np.sqrt(np.clip(d["snr2"].sum(3) + d["snr2_cross"], 0, None))}


def _lead_1d(s, dt):
    """Lead time [s] of one SNR(dt) curve: nan if SNR_THR is never reached, 0 if only within 1 h."""
    if s[0] < SNR_THR:
        return np.nan
    below = np.nonzero(s < SNR_THR)[0]
    if len(below) == 0:
        return dt[-1]
    k = below[0]
    if k == 1:
        return 0.0
    ls = np.log(np.clip(s, 1e-300, None))
    f = (ls[k - 1] - np.log(SNR_THR)) / (ls[k - 1] - ls[k])
    return float(np.exp(np.log(dt[k - 1]) + f * (np.log(dt[k]) - np.log(dt[k - 1]))))


def lead_time(snr, M_det, dt, d_ref, m_src, z):
    """Lead time [s] on (z, m_src) from snr (M_det, dt) at d_ref.

    The lead time is found on the M_det nodes (SNR scaled to D_L(z)) and log(lead time) is
    interpolated in log M_det: lead time is smooth in mass, while SNR at fixed dt jumps from 0
    when a mode enters the band above the low-frequency cutoff.
    """
    scale = d_ref / Planck18.luminosity_distance(z).to("m").value
    lx = np.log(M_det)
    out = np.full((len(z), len(m_src)), np.nan)
    for i in range(len(z)):
        L = np.array([_lead_1d(snr[n] * scale[i], dt) for n in range(len(M_det))])
        valid = np.isfinite(L)
        lL = np.log(np.where(valid, np.maximum(L, 60.0), 1.0))
        x = np.log(m_src * (1 + z[i]))
        inside = (x >= lx[0]) & (x <= lx[-1])
        v = np.exp(np.interp(x[inside], lx, lL))
        ok = np.interp(x[inside], lx, valid.astype(float)) > 0.5
        out[i, inside] = np.where(ok, np.where(v < 3600.0, 0.0, v), np.nan)
    return out


def fmt_days(t):
    return "never" if np.isnan(t) else "<1 h" if t == 0 else f"{t / DAY:.3g} d"


# ---------------------------------------------------------------- outputs

def write_table(med, d):
    cfgs, cuts, M_det, dt, d_ref = d["configs"], d["cutoffs"], d["M_det"], d["dt"], float(d["d_ref"])
    lines = ["Lead time at which the median SNR (200 sky/orientation draws) reaches 8; 1 yr of data before merger.",
             "'22' = (2,2)-only template; 'all' = coherent SNR of all six PhenomHM modes.", ""]
    head = " | ".join(f"{f'{c * 1e3:g} mHz 22':>13} {'all':>9}" for c in cuts)
    for c, (q, chi) in enumerate(cfgs):
        lines += [f"q = {q}, chi1z = chi2z = {chi}", f"{'M_src':>8} {'z':>4} | {head}"]
        for z in (0.5, 1.0, 3.0, 5.0):
            for m in (1e5, 3e5, 1e6, 3e6, 1e7):
                cells = [" ".join(f"{fmt_days(lead_time(med[kind][c, :, :, k], M_det, dt, d_ref, np.array([m]), np.array([z]))[0, 0]):>{w}}"
                                  for kind, w in (("22", 13), ("full", 9))) for k in range(len(cuts))]
                lines.append(f"{m:8.0e} {z:4.1f} | " + " | ".join(cells))
            lines.append("")
    (RES / "t1_table.txt").write_text("\n".join(lines))
    print("\n".join(lines))


def style(ax):
    ax.tick_params(colors=INK2, labelsize=9)
    for s in ax.spines.values():
        s.set_color(AXIS)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_psd():
    """Fig. 0: A/E noise amplitude, instrument alone and with the 1 yr galactic foreground."""
    f = np.logspace(-5, 0, 4000)
    fig, ax = plt.subplots(figsize=(6.0, 3.8), constrained_layout=True)
    for fc, col in zip(CUTOFFS, CUT_COLORS):
        ax.axvline(fc, color=col, lw=1.5)
        ax.annotate(f"cutoff {fc * 1e3:g} mHz", (fc, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -12),
                    textcoords="offset points", fontsize=8, color=INK, rotation=90, va="top")
    tot, ins = np.sqrt(psd_AE(f)[0]), np.sqrt(psd_AE(f, foreground=False)[0])
    ax.plot(f, ins, color=INK3, lw=2, ls="--")
    ax.plot(f, tot, color=INK, lw=2)
    ax.annotate("instrument only", (3e-3, ins[np.searchsorted(f, 3e-3)]), xytext=(6, -14), textcoords="offset points",
                fontsize=8, color=INK2)
    ax.annotate(f"+ galactic foreground ({T_DATA / 3.15581498e7:g} yr fit)", (1.2e-3, tot[np.searchsorted(f, 1.2e-3)]),
                xytext=(-10, 12), textcoords="offset points", fontsize=8, color=INK, ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(f[0], f[-1])
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel(r"$\sqrt{S_n}$ [1/$\sqrt{\rm Hz}$]")
    ax.set_title("TDI-1 A (= E) noise PSD, lisatools 'sangria' model\n"
                 "(includes the TDI transfer function; not a sky-averaged sensitivity curve)",
                 fontsize=10, color=INK, loc="left")
    style(ax)
    save(fig, "fig0_psd")


def plot_map(lt, cuts):
    """Fig. 1: lead time on (M_src, z), (2,2)-only template, q = 0.5 non-spinning, both cutoffs."""
    lev = np.log10(LEVELS_D)
    cmap, norm = ListedColormap(SEQ), BoundaryNorm(lev, len(SEQ))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True, constrained_layout=True)
    for k, ax in enumerate(axes):
        L = np.log10(lt[("22", 0, k)] / DAY)
        L = np.where(np.isfinite(L), np.clip(L, lev[0], lev[-1] - 1e-6), np.nan)
        cf = ax.contourf(M_SRC, Z, L, levels=lev, cmap=cmap, norm=norm)
        cs = ax.contour(M_SRC, Z, L, levels=lev[1:-1], colors="white", linewidths=1.0, linestyles="solid")
        ax.clabel(cs, fmt=dict(zip(lev[1:-1], LEVEL_NAMES[1:-1])), fontsize=8, colors=INK)
        (m0, m1), (z0, z1) = CORE["m"], CORE["z"]
        ax.add_patch(plt.Rectangle((m0, z0), m1 - m0, z1 - z0, fill=False, ec=INK2, ls="--", lw=1.0))
        ax.set_xscale("log")
        ax.set_xlabel(MASS_LABEL)
        ax.set_title(f"Low-frequency cutoff {cuts[k] * 1e3:g} mHz", fontsize=10, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("Redshift z")
    cb = fig.colorbar(cf, ax=axes, ticks=lev, pad=0.02)
    cb.ax.set_yticklabels(LEVEL_NAMES, fontsize=8, color=INK2)
    cb.set_label("Lead time to median SNR 8, (2,2)-only template", color=INK2, fontsize=9)
    cb.outline.set_edgecolor(AXIS)
    save(fig, "fig1_leadtime")


def plot_vs_mass(snr, d, cfg=0, zs=(1.0, 3.0), whisker_m=(1e5, 3e5, 1e6, 3e6, 1e7)):
    """Fig. 1b: per-draw lead time vs mass; median line and 16-84 percentile whiskers.

    A draw that never reaches SNR 8 counts as lead time 0.
    """
    cfgs, cuts, M_det, dt, d_ref = d["configs"], d["cutoffs"], d["M_det"], d["dt"], float(d["d_ref"])
    q, chi = cfgs[cfg]
    spin = "non-spinning" if chi == 0 else rf"$\chi_{{1z}} = \chi_{{2z}}$ = {chi:g}"
    wi = [np.argmin(np.abs(M_SRC - m)) for m in whisker_m]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True, constrained_layout=True)
    for ax, z in zip(axes, zs):
        for k in range(len(cuts)):
            for kind, ls, mfc, off in (("22", "-", CUT_COLORS[k], (0.86, 0.95)[k]),
                                       ("full", "--", "white", (1.05, 1.16)[k])):
                L = np.stack([lead_time(snr[kind][cfg, :, j, :, k], M_det, dt, d_ref, M_SRC, np.array([z]))[0]
                              for j in range(snr[kind].shape[2])]) / DAY            # (draw, M_src)
                L = np.nan_to_num(L, nan=0.0)
                med_l = np.median(L, 0)
                ax.plot(M_SRC, np.where(med_l > 0, med_l, np.nan), color=CUT_COLORS[k], ls=ls, lw=1.5)
                lo, mid, hi = (np.percentile(L[:, wi], p, 0) for p in (16, 50, 84))
                ax.errorbar(M_SRC[wi] * off, mid, yerr=[mid - np.where(lo > 0, lo, 1e-3), hi - mid], fmt="o", ms=5,
                            color=CUT_COLORS[k], mfc=mfc, mec=CUT_COLORS[k], elinewidth=1.2, capsize=2.5)
            ax.annotate(f"{cuts[k] * 1e3:g} mHz", (M_SRC[-1] * 1.12, med_l[-1]), xytext=(6, 0),
                        textcoords="offset points", color=INK, fontsize=8, va="center")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(M_SRC[0] * 0.8, M_SRC[-1] * 2.6)
        ax.set_ylim(0.05, 400)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_title(f"z = {z:g}   (q = m$_2$/m$_1$ = {q:g}, {spin})", fontsize=10, color=INK, loc="left")
        ax.set_xlabel(MASS_LABEL)
        style(ax)
    axes[0].set_ylabel("Lead time to SNR 8 [days]")
    handles = [plt.Line2D([], [], color=INK2, ls="-", lw=1.5, marker="o", ms=5),
               plt.Line2D([], [], color=INK2, ls="--", lw=1.5, marker="o", ms=5, mfc="white")] + \
              [plt.Line2D([], [], color=c, lw=2) for c in CUT_COLORS]
    labels = ["(2,2)-only template", "all modes"] + [f"cutoff {c * 1e3:g} mHz" for c in cuts]
    axes[1].legend(handles, labels, fontsize=8, frameon=False, loc="lower left", labelcolor=INK2)
    fig.text(0.01, -0.03, "Lines and points: median over 200 sky/orientation draws; "
             "error bars: 16th-84th percentile.", fontsize=8, color=INK2)
    save(fig, "fig1b_leadtime_vs_mass")


def main():
    d = np.load(RES / "t1_snr.npz")
    snr = snr_per_draw(d)
    med = {kind: np.median(v, 2) for kind, v in snr.items()}               # (cfg, M_det, dt, cutoff)
    cfgs, cuts, M_det, dt, d_ref = d["configs"], d["cutoffs"], d["M_det"], d["dt"], float(d["d_ref"])
    lt = {(kind, c, k): lead_time(med[kind][c, :, :, k], M_det, dt, d_ref, M_SRC, Z)
          for kind in med for c in range(len(cfgs)) for k in range(len(cuts))}
    np.savez(RES / "t1_leadtime.npz", m_src=M_SRC, z=Z, configs=cfgs, cutoffs=cuts,
             **{f"lt_{kind}_cfg{c}_cut{k}": v for (kind, c, k), v in lt.items()})
    write_table(med, d)
    plot_psd()
    plot_map(lt, cuts)
    plot_vs_mass(snr, d)
    print("figures written to", RES)


if __name__ == "__main__":
    main()
