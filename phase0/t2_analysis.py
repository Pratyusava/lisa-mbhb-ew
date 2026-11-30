"""Test A analysis: SNR lost by a frozen-response template, from results/t2_frozen.npz.

Fig. 2: Stage 1 statistic (free complex amplitude per channel, best time shift): SNR^2 lost, median and
5th percentile over sky/orientation/merger time, on (M_det x window length), one panel per lead time.
Fig. 2b: chunk-model mismatch (true amplitudes, no shift), median: the error of freezing the response over
one localizer chunk.
Cells whose median window SNR at z = 1 is below 1 (no signal above the cutoff) are blank; in the table a
(mass, lead) is 'n/s' when even the 1-day window has none.

Writes to results/: t2_table.txt, fig2_frozen_stage1, fig2b_frozen_chunk (.pdf and .png).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from t1_analysis import AXIS, DAY, GRID, INK, INK2, RES, SEQ, save, style

LOSS_LEV = np.array([0, 0.1, 0.3, 1, 2, 5, 10, 20, 50, 100])    # % of SNR^2
LOSS_SEQ = [SEQ[i] for i in (0, 1, 2, 3, 5, 6, 7, 8, 9)]
MIN_SNR = 1.0
S1_MED, S1_P5, CHUNK_MATCH = 0.95, 0.90, 0.99                    # thresholds in the table


def masked(d, x, cut):
    """x[mass, draw, lead, W] at a cutoff, NaN where the median window SNR (z = 1) is below MIN_SNR."""
    snr_med = np.sqrt(np.nanmedian(d["snr2_win"][..., cut], 1))      # (mass, lead, W)
    return np.where((snr_med >= MIN_SNR)[:, None], x[..., cut], np.nan)


def fmt(v):
    if not np.isfinite(v):
        return ""
    return "100+" if v >= 100 else (f"{v:.1f}" if v < 10 else f"{v:.0f}")


def heat(ax, loss, d, title):
    """loss[mass, W] in %: cells on M_det (x) by W (y), value written in each cell."""
    cmap, norm = ListedColormap(LOSS_SEQ), BoundaryNorm(LOSS_LEV, len(LOSS_SEQ))
    M, W = d["M_det"], d["windows"] / DAY
    im = ax.pcolormesh(np.arange(len(M) + 1), np.arange(len(W) + 1), np.clip(loss.T, 0, 99.9), cmap=cmap,
                       norm=norm, edgecolors="white", linewidth=1.0)
    for i in range(len(M)):
        for j in range(len(W)):
            v = loss[i, j]
            if np.isfinite(v):
                dark = norm(np.clip(v, 0, 99.9)) >= 5
                ax.text(i + 0.5, j + 0.5, fmt(v), ha="center", va="center", fontsize=6.5,
                        color="white" if dark else INK)
    ax.set_xticks(np.arange(len(M)) + 0.5)
    ax.set_xticklabels([f"{m:.0e}".replace("e+0", "e") for m in M], rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(W)) + 0.5)
    ax.set_yticklabels([f"{w:g} d" for w in W], fontsize=8)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_facecolor(GRID)
    style(ax)
    return im


def colorbar(fig, im, axes, label):
    cb = fig.colorbar(im, ax=axes, ticks=LOSS_LEV, pad=0.01, shrink=0.9)
    cb.ax.set_yticklabels([f"{v:g}%" for v in LOSS_LEV], fontsize=8, color=INK2)
    cb.set_label(label, color=INK2, fontsize=9)
    cb.outline.set_edgecolor(AXIS)


def plot_stage1(d, cut=0):
    fr = masked(d, d["frac_s1"], cut)
    rows = [("median", 100 * (1 - np.nanmedian(fr, 1))), ("5th percentile", 100 * (1 - np.nanpercentile(fr, 5, 1)))]
    leads = d["leads"] / DAY
    fig, axes = plt.subplots(2, len(leads), figsize=(15, 5.6), sharex=True, sharey=True, constrained_layout=True)
    for r, (name, loss) in enumerate(rows):
        for k, dt in enumerate(leads):
            im = heat(axes[r, k], loss[:, k], d, f"window ends {dt:g} d before $t_c$" if r == 0 else "")
        axes[r, 0].set_ylabel(f"{name}\nWindow length W")
    for ax in axes[-1]:
        ax.set_xlabel(r"$M_{\rm det}$ [$M_\odot$]")
    colorbar(fig, im, axes, "SNR$^2$ lost by the frozen template")
    fig.suptitle(f"Test A, Stage 1 statistic: response frozen at the window midpoint, free complex amplitude per "
                 f"channel, best time shift. (2,2), q = {float(d['q']):g}, non-spinning, cutoff "
                 f"{d['cutoffs'][cut] * 1e3:g} mHz, {d['frac_s1'].shape[1]} draws", fontsize=10, color=INK,
                 x=0.0, ha="left")
    save(fig, "fig2_frozen_stage1")


def plot_chunk(d, cut=0):
    mm = masked(d, d["match_fix"], cut)
    loss = 100 * (1 - np.nanmedian(mm, 1))
    leads = d["leads"] / DAY
    fig, axes = plt.subplots(1, len(leads), figsize=(15, 3.2), sharey=True, constrained_layout=True)
    for k, dt in enumerate(leads):
        im = heat(axes[k], loss[:, k], d, f"window ends {dt:g} d before $t_c$")
        axes[k].set_xlabel(r"$M_{\rm det}$ [$M_\odot$]")
    axes[0].set_ylabel("median\nWindow (chunk) length")
    colorbar(fig, im, axes, "Mismatch 1 - match (100+: match < 0)")
    fig.suptitle("Test A, chunk model: response frozen at the window midpoint, true amplitudes, no time shift "
                 f"(cutoff {d['cutoffs'][cut] * 1e3:g} mHz)", fontsize=10, color=INK, x=0.0, ha="left")
    save(fig, "fig2b_frozen_chunk")


def write_table(d):
    """Longest window meeting each threshold, per M_det and lead time, both cutoffs."""
    W, leads = d["windows"] / DAY, d["leads"] / DAY

    def longest(ok):
        """ok[mass, lead, W] -> longest W that passes along with every shorter W ('<1' if the 1-day fails)."""
        good = np.cumprod(ok, axis=-1).astype(bool)
        return np.array([[f"{W[g][-1]:g}" if g.any() else "<1" for g in row] for row in good], dtype=object)

    lines = ["Test A: longest window [d] that meets the threshold (rows M_det, columns lead time dt).",
             f"Stage 1: median SNR^2 kept >= {S1_MED} and 5th percentile >= {S1_P5}.",
             f"Chunk model: median match >= {CHUNK_MATCH}. 'n/s' = no signal above the cutoff "
             f"(median window SNR < {MIN_SNR:g} at z = 1). Windows tested: {', '.join(f'{w:g}' for w in W)} d.", ""]
    for cut, fc in enumerate(d["cutoffs"]):
        fr, mm = masked(d, d["frac_s1"], cut), masked(d, d["match_fix"], cut)
        nosig = ~np.isfinite(np.nanmedian(fr, 1))[..., 0]                # no signal even in the 1-day window
        s1 = longest((np.nanmedian(fr, 1) >= S1_MED) & (np.nanpercentile(fr, 5, 1) >= S1_P5))
        ch = longest(np.nanmedian(mm, 1) >= CHUNK_MATCH)
        for name, tab in (("Stage 1", s1), ("Chunk model", ch)):
            lines.append(f"{name}, cutoff {fc * 1e3:g} mHz")
            lines.append("  M_det     " + "".join(f"dt={x:<5g}" for x in leads))
            for i, m in enumerate(d["M_det"]):
                cells = ["n/s" if nosig[i, k] else tab[i, k] for k in range(len(leads))]
                lines.append(f"  {m:8.2e}  " + "".join(f"{c:<8}" for c in cells))
            lines.append("")
    (RES / "t2_table.txt").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    d = dict(np.load(RES / "t2_frozen.npz"))
    write_table(d)
    plot_stage1(d)
    plot_chunk(d)


if __name__ == "__main__":
    main()
