"""Paper I P-P run: the pp.py injections 0-1199 (200 per point), each analysed three ways on one code version:
  truth - intrinsics fixed at the injected values;
  peak  - intrinsics fixed at the AMIS posterior peak (BAYESTAR's assumption, with the best template);
  amis  - intrinsics marginalized by the AMIS cloud (localizer.amis_cloud; the default).
Per map: credible level of the true sky position, A90/A50/searched area, and the P-P levels of the distance
P(D <= D_true) and of the SSB merger time P(t_c <= t_true). truth/peak: distance_map and tc_map; amis: the cloud's
distance layer (32 members) and t_c layer (all members).

Usage (one job per injection; results/pp_final/ev_XXXXX.npz, XXXXX = pp.py index):
  python pp_final.py run I [N_PROC]
  python pp_final.py collect            # -> results/pp_final_table.txt
  python pp_final.py plot               # -> results/fig_pp_final.pdf/.png (rows truth/peak/amis; sky, distance, t_c)
Append mc to any command (14 Dec 2026) for injections drawn from the analysis prior (pp.injection(mc=True): lnMc
uniform over the point's Mc span, q independent; analysis BOUNDS[0] = that box) -> results/pp_final_mc/,
pp_final_mc_table.txt, fig_pp_final_mc. The fixed-total-mass injections biased the AMIS t_c level at 3e6 (+0.65 sd).
"""
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "pp_final"
SUF = ""
MAPS = ("truth", "peak", "amis")
STATS = ("p_cum_true", "dist_p_cum_true", "tc_p_cum_true")


def run_one(i, n_proc, mc=False):
    import localizer as L
    import pp
    ip, lead, src, snr, noise_seed = pp.injection(i, mc=mc)
    L.RHO_MIN = pp.SNR_MIN                                  # analysis prior = injection prior (before any fork)
    if mc:                                                  # lnMc prior = the injection box (not +-0.3 of the truth)
        L.BOUNDS[0] = pp.lnmc_box(pp.POINTS[ip][0])
    t0 = time.time()
    dtab = L.DistanceTable()
    ev = L.Event(pp._MODEL, src, lead=lead * L.DAY, noise_seed=noise_seed, target_snr=snr)
    s = ev.truth
    dd = L.delta_grid(ev, center=ev.tau_bar(s.lam, s.beta)[0])
    ch = L.chunks_for(ev, snr)
    out = dict(i=i, point=ip, lead=lead, snr=snr, theta=L.intrinsics(s), lam=s.lam, beta=s.beta, dist=s.dist,
               t_ref=s.t_ref)

    def record(name, uniq, prob, dt):
        st = L.moc_stats(uniq, prob, s.lam, s.beta)
        for k in ("a90", "a50", "searched", "p_cum_true"):
            out[f"{name}_{k}"] = st[k]
        out[f"{name}_time"] = dt
        out[f"{name}_uniq"], out[f"{name}_prob"] = uniq, prob.astype(np.float32)

    def layers(name, uniq, prob, ddet, tmpl=None):
        t = time.time()
        fn = lambda la, be: L.chunk_terms(ch, la, be, ddet, tmpl=tmpl)
        for k, v in L.distance_map(fn, uniq, prob, dtab, s.dist).items():
            if k in ("dist_post_mean", "dist_post_sd", "dist_p_cum_true"):
                out[f"{name}_{k}"] = v
        for k, v in L.tc_map(ch, uniq, prob, dtab, ddet, s.t_ref, s.t_ref, tmpl=tmpl).items():
            out[f"{name}_{k}"] = v
        out[f"{name}_layers_time"] = time.time() - t

    L.log(f"inj {i} (point {ip}, SNR {snr:.1f}): truth map")
    t = time.time()
    u, _, p = L.sky_map(lambda la, be: L.chunk_terms(ch, la, be, dd), dtab, snr)
    record("truth", u, p, time.time() - t)
    layers("truth", u, p, dd)

    L.log("truth done; AMIS cloud")
    t = time.time()
    tg = L.IntrinsicTarget(ch, dd, dtab, s, snr)
    ln, info = L.amis_cloud(tg, u, snr, n_proc=n_proc, seed=i, dist=True, d_true=s.dist, tc=True, t_true=s.t_ref,
                            lnmc_range=np.inf if mc else 0.3)
    lp = ln + np.log(L.uniq_area(u))
    pa = np.exp(lp - lp.max())
    record("amis", u, pa / pa.sum(), time.time() - t)
    for k in ("dist_post_mean", "dist_post_sd", "dist_p_cum_true", "tc_post_mean", "tc_post_sd", "tc_p_cum_true"):
        out[f"amis_{k}"] = info.get(k, np.nan)            # missing only if no finite weight (base map returned)
    for k in ("ess", "n_samples", "n_rounds", "n_sky", "converged", "theta_peak", "samples", "log_w"):
        out[f"amis_{k}"] = info[k]

    L.log("AMIS done; peak map")
    t = time.time()
    tp, cc = tg.member(info["theta_peak"])
    ddp = cc - tg.c0 + dd
    u2, _, p2 = L.sky_map(lambda la, be: L.chunk_terms(ch, la, be, ddp, tmpl=tp), dtab, snr)
    record("peak", u2, p2, time.time() - t)
    layers("peak", u2, p2, ddp, tp)
    out["total_time"] = time.time() - t0
    np.savez_compressed(OUT / f"ev_{i:05d}.npz", **out)
    print(f"inj {i} (point {ip}, SNR {snr:.1f}): sky level truth/peak/amis "
          + "/".join(f"{out[f'{m}_p_cum_true']:.2f}" for m in MAPS) + ", distance "
          + "/".join(f"{out[f'{m}_dist_p_cum_true']:.2f}" for m in MAPS) + ", t_c "
          + "/".join(f"{out[f'{m}_tc_p_cum_true']:.2f}" for m in MAPS) + f", A90 "
          + "/".join(f"{out[f'{m}_a90']:.0f}" for m in MAPS) + f" deg2, t_c sd amis {out['amis_tc_post_sd'] / 3600:.2f} h, "
          f"AMIS {out['amis_time']:.0f} s, total {out['total_time']:.0f} s", flush=True)


def load():
    rows = [dict(np.load(f)) for f in sorted(glob.glob(str(OUT / "ev_*.npz")))]
    return rows


def collect():
    import pp
    from scipy.stats import kstest
    rows = load()
    ks = lambda v: kstest(v[np.isfinite(v)], "uniform").pvalue if np.isfinite(v).sum() >= 5 else np.nan
    c90 = lambda v: np.mean(np.abs(v[np.isfinite(v)] - 0.5) <= 0.45) if np.isfinite(v).any() else np.nan
    lines = [f"Paper I P-P (pp_final.py): {len(rows)} injections. Per map: KS p and two-sided 90% coverage of the sky "
             "(searched probability <= 0.9), distance and t_c levels; median A90 [deg2]; medians of AMIS time, ESS.", ""]
    for ip in [None] + list(range(len(pp.POINTS))):
        m = [r for r in rows if ip is None or int(r["point"]) == ip]
        if len(m) < 5:
            continue
        g = lambda k: np.array([float(r.get(k, np.nan)) for r in m])
        name = "all" if ip is None else "{:.0e}, {:g} d".format(*pp.POINTS[ip]).replace("e+0", "e")
        cells = []
        for mp in MAPS:
            sky = g(f"{mp}_p_cum_true")
            cells.append(f"{mp}: sky {ks(sky):.3f} ({np.mean(sky <= 0.9):.2f}), D {ks(g(f'{mp}_dist_p_cum_true')):.3f} "
                         f"({c90(g(f'{mp}_dist_p_cum_true')):.2f}), t_c {ks(g(f'{mp}_tc_p_cum_true')):.3f} "
                         f"({c90(g(f'{mp}_tc_p_cum_true')):.2f}), A90 {np.median(g(f'{mp}_a90')):.0f}")
        lines.append(f"{name:>12} n={len(m):4d} | " + " | ".join(cells) +
                     f" | AMIS {np.median(g('amis_time')):.0f} s, ESS {np.median(g('amis_ess')):.0f}, conv "
                     f"{np.mean(g('amis_converged')):.2f}, t_c sd {np.median(g('amis_tc_post_sd')) / 3600:.2f} h")
    (RES / f"pp_final{SUF}_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import beta as B, kstest
    import pp
    rows = load()
    col = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    pt = np.array([int(r["point"]) for r in rows])
    x = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 12.5))
    for a, mp in enumerate(MAPS):
        for b, (st, lab) in enumerate(zip(STATS, ("sky", "distance", "merger time"))):
            ax = axes[a, b]
            v_all = np.array([float(r.get(f"{mp}_{st}", np.nan)) for r in rows])
            n_typ = int(np.median([n for n in np.bincount(pt, minlength=len(pp.POINTS)) if n > 0]))
            k = np.arange(n_typ + 1)
            lo, hi = B.ppf(0.05, k, n_typ - k + 1), B.ppf(0.95, k + 1, n_typ - k)
            ax.fill_between(k / n_typ, np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=1.0), color="#d9d9d9", lw=0,
                            step="mid", label=f"90% band (n={n_typ})")
            ax.plot([0, 1], [0, 1], color="#9c9c9c", lw=1)
            for j, (M, lead) in enumerate(pp.POINTS):
                v = np.sort(v_all[(pt == j) & np.isfinite(v_all)])
                if len(v) < 5:
                    continue
                ax.plot(x, np.searchsorted(v, x, side="right") / len(v), color=col[j], lw=2,
                        label=f"{M:.0e}, {lead:g} d (p={kstest(v, 'uniform').pvalue:.2f})".replace("e+0", "e"))
            ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=f"{lab}: {mp}", xlabel="credible level")
            ax.grid(color="#ececec", lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.legend(fontsize=7, frameon=False, loc="upper left", title="M_det [Msun], lead (KS p)", title_fontsize=7)
        axes[a, 0].set_ylabel("fraction of injections")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_pp_final{SUF}.{ext}", dpi=150)
    print(RES / f"fig_pp_final{SUF}.png")


def main():
    global OUT, SUF
    mc = sys.argv[-1] == "mc"
    args = sys.argv[:-1] if mc else sys.argv
    if mc:
        OUT, SUF = RES / "pp_final_mc", "_mc"
    if args[1] == "run":
        os.environ.setdefault("NUMBA_NUM_THREADS", "2")
        OUT.mkdir(parents=True, exist_ok=True)
        run_one(int(args[2]), int(args[3]) if len(args) > 3 else 1, mc=mc)
    elif args[1] == "collect":
        collect()
    elif args[1] == "plot":
        plot()


if __name__ == "__main__":
    main()
