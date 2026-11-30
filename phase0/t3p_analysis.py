"""Test D' analysis: sky-area gain from higher modes. From results/t3p_fisher_hm_q<q>.npz.

Area ratio A90(all PhenomHM modes) / A90((2,2) only), same windows, priors as Test D (t3_analysis.PRIOR), with
the intrinsics marginalized (what the localizer with a template cloud sees) and fixed. Also the SNR ratio and
the intrinsic-marginalization penalty A90(marginalized) / A90(fixed) with and without higher modes, and the
fraction of draws whose window has signal above the cutoff only in the higher modes ((3,3), (4,4) sit at
1.5x, 2x the (2,2) frequency, so they enter the band earlier for heavy systems). Cells where
the (2,2) fixed-intrinsic area at z = 1 exceeds MAX_AREA are flagged (Fisher unreliable).

Writes to results/: t3p_table.txt (both cutoffs), fig3p_hm_gain (.pdf and .png; 0.03 mHz cutoff, where the (2,2)
mode is in band, so the ratio is the physical gain rather than modes crossing the 0.1 mHz cutoff first).
"""
import matplotlib.pyplot as plt
import numpy as np

from t1_analysis import DAY, GRID, INK, INK2, RES, save, style
from t3_analysis import MASS_COLORS, MAX_AREA, PRIOR
from t3_fisher import INTRINSIC, sky_area90

QS = (0.5, 0.2)
LS = {0.5: "-", 0.2: "--"}


def load(q):
    d = dict(np.load(RES / f"t3p_fisher_hm_q{q:g}.npz"))
    for k in ("22", "hm"):
        d[f"fix_{k}"] = sky_area90(d[f"fisher_{k}"], fixed=INTRINSIC, prior_sigma=PRIOR)
        d[f"mar_{k}"] = sky_area90(d[f"fisher_{k}"], prior_sigma=PRIOR)
    return d


def stats(d, ci):
    """Per (mass, lead) statistics at cutoff index ci."""
    g = lambda a: a[..., ci]
    r_mar = g(d["mar_hm"]) / g(d["mar_22"])
    r_fix = g(d["fix_hm"]) / g(d["fix_22"])
    return {
        "median SNR_hm / SNR_22": np.nanmedian(np.sqrt(g(d["snr2_hm"]) / np.where(g(d["snr2_22"]) > 0,
                                                                                g(d["snr2_22"]), np.nan)), 1),
        "fraction of draws with signal only in higher modes": np.where(
            (g(d["snr2_hm"]) > 0).any(1), ((g(d["snr2_22"]) == 0) & (g(d["snr2_hm"]) > 0)).mean(1), np.nan),
        "median area_hm / area_22, intrinsics marginalized": np.nanmedian(r_mar, 1),
        "10th percentile area_hm / area_22, intrinsics marginalized": np.nanpercentile(r_mar, 10, 1),
        "median area_hm / area_22, intrinsics fixed": np.nanmedian(r_fix, 1),
        "median marginalization penalty (marg / fixed), (2,2)": np.nanmedian(g(d["mar_22"]) / g(d["fix_22"]), 1),
        "median marginalization penalty (marg / fixed), all modes": np.nanmedian(g(d["mar_hm"]) / g(d["fix_hm"]), 1),
    }, np.nanmedian(g(d["fix_22"]), 1)


def write_table(ds):
    d0 = ds[QS[0]]
    leads = d0["leads"] / DAY
    lines = ["Test D': higher modes (PhenomHM: " + ", ".join(f"({l},{m})" for l, m in d0["modes"]) + ") vs (2,2) "
             f"only. Fisher, chi = 0, {d0['fisher_22'].shape[1]} draws, growing window from 1 yr before merger.",
             "Priors: " + ", ".join(f"{k} {v:g}" for k, v in PRIOR.items()) + f". '*' = median (2,2) fixed area at "
             f"z = 1 above {MAX_AREA:g} deg^2 (Fisher not reliable); '-' = no signal.", ""]
    for q, d in ds.items():
        for ci, fc in enumerate(d["cutoffs"]):
            st, med_fix = stats(d, ci)
            for name, s in st.items():
                lines.append(f"q = {q:g}, cutoff {fc * 1e3:g} mHz: {name}")
                lines.append("  M_det     " + "".join(f"dt={x:<7g}" for x in leads))
                for mi, m in enumerate(d["M_det"]):
                    cells = [("-" if not np.isfinite(v) else f"{v:.3f}" + ("*" if med_fix[mi, li] > MAX_AREA else ""))
                             for li, v in enumerate(s[mi])]
                    lines.append(f"  {m:8.2e}  " + "".join(f"{c:<10}" for c in cells))
                lines.append("")
    (RES / "t3p_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(ds, ci=1):                                                  # 0.03 mHz: no cutoff artifact
    d0 = ds[QS[0]]
    leads = d0["leads"] / DAY
    x = np.where(leads > 0, leads, 0.3)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    keys = ["median area_hm / area_22, intrinsics marginalized",
            "10th percentile area_hm / area_22, intrinsics marginalized", "median SNR_hm / SNR_22"]
    titles = ["Median area ratio, all modes / (2,2)", "10th percentile area ratio (best-helped draws)",
              "Median SNR ratio, all modes / (2,2)"]
    for q, d in ds.items():
        st, med_fix = stats(d, ci)
        for ax, key in zip(axes, keys):
            for mi, (m, col) in enumerate(zip(d["M_det"], MASS_COLORS)):
                y = st[key][mi]
                good = np.isfinite(y)
                ax.plot(x[good], y[good], LS[q], color=col, lw=2,
                        label=f"{m:.0e}".replace("e+0", "e") if q == QS[0] else None)
                rel = good & (med_fix[mi] <= MAX_AREA)
                ax.plot(x[rel], y[rel], "o", color=col, ms=6, mec="white", mew=1.5)
                ax.plot(x[good & ~rel], y[good & ~rel], "o", color="white", ms=6, mec=col, mew=1.5)
    for ax, title in zip(axes, titles):
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(["merger"] + [f"{v:g} d" for v in leads[1:]], fontsize=8)
        ax.set_xlabel("Window ends before merger")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.axhline(1.0, color=INK2, lw=1, ls=":")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        style(ax)
    axes[0].set_ylabel("ratio")
    for ax in axes[:2]:
        ax.set_yscale("log")
    axes[0].plot([], [], "-", color=INK2, label="q = 0.5")
    axes[0].plot([], [], "--", color=INK2, label="q = 0.2")
    axes[0].legend(title=r"$M_{\rm det}$ [$M_\odot$]", fontsize=8, title_fontsize=8, frameon=False, ncol=2)
    fig.suptitle("Test D' (Fisher): sky area and SNR with all PhenomHM modes vs (2,2) only; intrinsics, t_c, phi, "
                 f"D, inc, psi marginalized. chi = 0, cutoff {d0['cutoffs'][ci] * 1e3:g} mHz. Hollow: (2,2) fixed "
                 f"area > {MAX_AREA:g} deg$^2$", fontsize=9.5, color=INK, x=0.0, ha="left")
    save(fig, "fig3p_hm_gain")


def main():
    ds = {q: load(q) for q in QS if (RES / f"t3p_fisher_hm_q{q:g}.npz").exists()}
    write_table(ds)
    plot(ds)


if __name__ == "__main__":
    main()
