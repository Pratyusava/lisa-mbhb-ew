"""Test D analysis: does marginalizing the intrinsics widen the sky maps? From results/t3_fisher.npz.

Ratio R = A90(log Mc, q, chi1, chi2 marginalized) / A90(fixed); t_c, phi, D, inc, psi marginalized in both.
In the Fisher approximation R does not depend on SNR; the areas scale as 1/SNR^2 (shown at z = 1).
Priors (Gaussian, added to the Fisher matrix): chi1, chi2, cos(inc) sigma 0.58 (uniform on [-1, 1]),
q sigma 0.3. Cells with median fixed-intrinsic area > MAX_AREA are flagged: the linear (Fisher) picture of
the sky does not hold there, so those ratios are indicative only.

Writes to results/: t3_table.txt, fig3_sky_intrinsic (.pdf and .png).
"""
import matplotlib.pyplot as plt
import numpy as np

from t1_analysis import AXIS, DAY, GRID, INK, INK2, RES, SEQ, save, style
from t3_fisher import INTRINSIC, PARAMS, sky_area90

PRIOR = dict(chi1=0.58, chi2=0.58, q=0.3, cosi=0.58)
PRIOR_VARIANTS = {"default": PRIOR, "wide (spins 1, q 1)": dict(chi1=1.0, chi2=1.0, q=1.0, cosi=0.58),
                  "no spin/q prior": dict(cosi=0.58)}
MAX_AREA = 1000.0                                                # deg^2
FULL_SKY = 41253.0
MASS_COLORS = [SEQ[i] for i in (1, 3, 5, 6, 8, 9)]               # light -> dark with mass


def areas(d, prior):
    F = d["fisher"]
    return sky_area90(F, fixed=INTRINSIC, prior_sigma=prior), sky_area90(F, prior_sigma=prior)


def which_intrinsic(d, prior, cut=0):
    """Median ratio when only one intrinsic parameter is marginalized (others fixed): (mass, lead) per param."""
    F = d["fisher"][:, :, :, cut]
    fixed_all = sky_area90(F, fixed=INTRINSIC, prior_sigma=prior)
    out = {}
    for i in INTRINSIC:
        a = sky_area90(F, fixed=tuple(j for j in INTRINSIC if j != i), prior_sigma=prior)
        out[PARAMS[i]] = np.nanmedian(a / fixed_all, 1)
    return out


def row(vals):
    return "".join(f"{v:<10.2f}" if np.isfinite(v) else f"{'-':<10}" for v in vals)


def write_table(d, A_fix, A_mar):
    leads = d["leads"] / DAY
    lines = ["Test D: sky area with intrinsics (log Mc, q, chi1, chi2) marginalized / fixed. Fisher, (2,2), "
             f"q = {float(d['q']):g}, chi = 0, {A_fix.shape[1]} draws, growing window from 1 yr before merger.",
             "Priors: " + ", ".join(f"{k} {v:g}" for k, v in PRIOR.items()) + f". '*' = median fixed area at z = 1 "
             f"above {MAX_AREA:g} deg^2 (Fisher not reliable); '-' = no signal.", ""]
    for ci, fc in enumerate(d["cutoffs"]):
        R = A_mar[..., ci] / A_fix[..., ci]
        med_fix = np.nanmedian(A_fix[..., ci], 1)
        for name, stat in (("median ratio", np.nanmedian(R, 1)), ("90th percentile ratio", np.nanpercentile(R, 90, 1)),
                           ("median fixed area at z = 1 [deg^2]", med_fix)):
            lines.append(f"{name}, cutoff {fc * 1e3:g} mHz")
            lines.append("  M_det     " + "".join(f"dt={x:<7g}" for x in leads))
            for mi, m in enumerate(d["M_det"]):
                cells = []
                for li in range(len(leads)):
                    v = stat[mi, li]
                    if not np.isfinite(v):
                        cells.append("-")
                    else:
                        txt = f"{v:.0f}" if "area" in name else f"{v:.2f}"
                        cells.append(txt + ("*" if med_fix[mi, li] > MAX_AREA else ""))
                lines.append(f"  {m:8.2e}  " + "".join(f"{c:<10}" for c in cells))
            lines.append("")
    lines.append("Prior sensitivity, median ratio, cutoff 0.1 mHz (rows M_det; columns dt):")
    for name, pr in PRIOR_VARIANTS.items():
        af, am = (a[..., 0] for a in areas(d, pr))
        lines.append(f"  {name}")
        for mi, m in enumerate(d["M_det"]):
            lines.append(f"    {m:8.2e}  " + row(np.nanmedian(am[mi] / af[mi], 0)))
    lines.append("")
    lines.append("Which intrinsic matters: median ratio with only that parameter marginalized, cutoff 0.1 mHz")
    for p, r in which_intrinsic(d, PRIOR).items():
        lines.append(f"  {p}")
        for mi, m in enumerate(d["M_det"]):
            lines.append(f"    {m:8.2e}  " + row(r[mi]))
    (RES / "t3_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(d, A_fix, A_mar, cut=0):
    leads = d["leads"] / DAY
    x = np.where(leads > 0, leads, 0.3)                          # dt = 0 (whole signal) drawn at 0.3 d
    R = A_mar[..., cut] / A_fix[..., cut]
    med_fix = np.nanmedian(A_fix[..., cut], 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    panels = [(axes[0], np.nanmedian(R, 1), "Median area ratio", "marginalized / fixed intrinsics"),
              (axes[1], np.nanpercentile(R, 90, 1), "90th percentile area ratio", "marginalized / fixed intrinsics"),
              (axes[2], med_fix, "Median 90% sky area, intrinsics fixed, z = 1", r"deg$^2$")]
    for ax, stat, title, ylab in panels:
        for mi, (m, col) in enumerate(zip(d["M_det"], MASS_COLORS)):
            y = stat[mi]
            good = np.isfinite(y)
            ax.plot(x[good], y[good], color=col, lw=2, label=f"{m:.0e}".replace("e+0", "e"))
            rel = good & (med_fix[mi] <= MAX_AREA)
            ax.plot(x[rel], y[rel], "o", color=col, ms=8, mec="white", mew=2)
            unrel = good & ~rel
            ax.plot(x[unrel], y[unrel], "o", color="white", ms=8, mec=col, mew=2)
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(["merger"] + [f"{v:g} d" for v in leads[1:]], fontsize=8)
        ax.set_xlabel("Window ends before merger")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        style(ax)
    for ax in axes[:2]:
        ax.axhline(1.0, color=INK2, lw=1, ls="--")
        ax.set_ylim(0.9, max(2.0, np.nanmax(np.nanpercentile(R, 90, 1)) * 1.1))
    axes[2].set_yscale("log")
    axes[2].set_ylim(1, 3 * FULL_SKY)                            # Fisher areas beyond the sky are off-scale
    axes[2].axhline(FULL_SKY, color=INK2, lw=1, ls="--")
    axes[2].annotate("full sky", (x[-1], FULL_SKY), xytext=(-4, -12), textcoords="offset points", ha="right",
                     fontsize=8, color=INK2)
    axes[2].axhline(MAX_AREA, color=AXIS, lw=1)
    axes[0].legend(title=r"$M_{\rm det}$ [$M_\odot$]", fontsize=8, title_fontsize=8, frameon=False, ncol=2)
    fig.suptitle("Test D (Fisher): sky area with (log Mc, q, chi1, chi2) marginalized vs fixed; t_c, phi, D, inc, "
                 f"psi marginalized in both. (2,2), q = 0.5, chi = 0, cutoff {d['cutoffs'][cut] * 1e3:g} mHz. "
                 f"Hollow: fixed area > {MAX_AREA:g} deg$^2$, Fisher unreliable", fontsize=9.5, color=INK, x=0.0,
                 ha="left")
    save(fig, "fig3_sky_intrinsic")


def main():
    d = dict(np.load(RES / "t3_fisher.npz"))
    A_fix, A_mar = areas(d, PRIOR)
    write_table(d, A_fix, A_mar)
    plot(d, A_fix, A_mar)


if __name__ == "__main__":
    main()
