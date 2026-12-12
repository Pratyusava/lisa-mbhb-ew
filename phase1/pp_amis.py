"""AMIS template cloud (localizer.amis_cloud) on the P-P injections of pp.py at its 2e5 Msun points, where the
fixed-template (peak) map fails P-P. Same injection, noise and truth-map pixels as pp.py, so each AMIS map can be set
against that injection's Eryn cloud and truth maps (results/pp/ev_XXXXX.npz) one to one.

Usage (one job per injection; results/pp_amis/ev_XXXXX.npz, XXXXX = pp.py's injection index):
  python pp_amis.py run J [N_PROC]     # J-th 2e5 injection: i = 6 (J // 2) + J % 2
  python pp_amis.py collect            # -> results/pp_amis_table.txt
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "pp_amis"
PTS = (0, 1)                                               # pp.POINTS indices: (2e5, 30 d), (2e5, 7 d)


def index(j):
    return 6 * (j // len(PTS)) + PTS[j % len(PTS)]


def run_one(j, n_proc):
    import localizer as L
    import pp
    i = index(j)
    ip, lead, src, snr, noise_seed = pp.injection(i)
    L.RHO_MIN = pp.SNR_MIN
    t0 = time.time()
    dtab = L.DistanceTable()
    ev = L.Event(pp._MODEL, src, lead=lead * L.DAY, noise_seed=noise_seed, target_snr=snr)
    s = ev.truth
    dd = L.delta_grid(ev, center=ev.tau_bar(s.lam, s.beta)[0])
    ch = L.chunks_for(ev, snr)
    u, _, p = L.sky_map(lambda la, be: L.chunk_terms(ch, la, be, dd), dtab, snr)
    st0 = L.moc_stats(u, p, s.lam, s.beta)
    t = time.time()
    tg = L.IntrinsicTarget(ch, dd, dtab, s, snr)
    ln, info = L.amis_cloud(tg, u, snr, n_proc=n_proc, seed=i, dist=True, d_true=s.dist, tc=True, t_true=s.t_ref)
    lp = ln + np.log(L.uniq_area(u))
    pa = np.exp(lp - lp.max())
    pa /= pa.sum()
    st = L.moc_stats(u, pa, s.lam, s.beta)
    out = dict(i=i, point=ip, snr=snr, lam=s.lam, beta=s.beta, uniq=u, prob=pa.astype(np.float32),
               truth_p_cum_true=st0["p_cum_true"], truth_a90=st0["a90"], amis_time=time.time() - t,
               total_time=time.time() - t0, theta=L.intrinsics(s),
               **{f"amis_{k}": st[k] for k in ("a90", "a50", "searched", "p_cum_true")},
               **{f"amis_{k}": info[k] for k in ("ess", "n_samples", "n_rounds", "n_draws", "n_sky", "converged", "theta_peak", "n_opt",
                                                   "samples", "log_w")},
               **{f"amis_{k}": info[k] for k in ("dist_p_cum_true", "dist_post_mean", "dist_post_sd", "tc_p_cum_true",
                                                   "tc_post_mean", "tc_post_sd") if k in info},
               **{f"truth_{k}": v for k, v in L.tc_map(ch, u, p, dtab, dd, s.t_ref).items()})
    np.savez_compressed(OUT / f"ev_{i:05d}.npz", **out)
    print(f"inj {i} (point {ip}, SNR {snr:.1f}): level truth/AMIS {st0['p_cum_true']:.2f}/{st['p_cum_true']:.2f}, "
          f"A90 {st0['a90']:.0f}/{st['a90']:.0f} deg2, ESS {info['ess']:.0f} of {info['n_samples']}, "
          f"distance level AMIS {info.get('dist_p_cum_true', np.nan):.2f}, t_c level/sd [h] AMIS "
          f"{info.get('tc_p_cum_true', np.nan):.2f}/{info.get('tc_post_sd', np.nan) / 3600:.2f}, truth "
          f"{out['truth_tc_p_cum_true']:.2f}/{out['truth_tc_post_sd'] / 3600:.2f}, AMIS {out['amis_time']:.0f} s", flush=True)


def collect():
    from scipy.stats import kstest
    rows = [dict(np.load(f)) for f in sorted(OUT.glob("ev_*.npz"))]
    ref = {r["i"].item(): dict(np.load(RES / "pp" / f"ev_{r['i'].item():05d}.npz")) for r in rows
           if (RES / "pp" / f"ev_{r['i'].item():05d}.npz").exists()}
    lines = [f"AMIS cloud P-P: {len(rows)} injections (pp.py 2e5 points). KS p of the credible level; median A90 [deg2];"
             " AMIS/Eryn A90 ratio and |level difference| per injection; median AMIS time, ESS.", ""]
    for ip in (None,) + PTS:
        m = [r for r in rows if ip is None or r["point"] == ip]
        if len(m) < 5:
            continue
        g = lambda k, rr=m: np.array([r[k] for r in rr])
        c = [r for r in m if r["i"].item() in ref]
        ce = np.array([ref[r["i"].item()]["cloud_p_cum_true"] for r in c])
        ca = np.array([r["amis_p_cum_true"] for r in c])
        ratio = np.array([r["amis_a90"] / ref[r["i"].item()]["cloud_a90"] for r in c])
        pk = np.array([ref[r["i"].item()]["peak_p_cum_true"] for r in c])
        lines.append(f"{'all' if ip is None else str((2e5, (30.0, 7.0)[ip])):>14} n={len(m):3d} | AMIS KS "
                     f"{kstest(g('amis_p_cum_true'), 'uniform').pvalue:.3f}, A90 {np.median(g('amis_a90')):.0f} | "
                     f"truth KS {kstest(g('truth_p_cum_true'), 'uniform').pvalue:.3f} | same {len(c)}: Eryn KS "
                     f"{kstest(ce, 'uniform').pvalue:.3f}, peak KS {kstest(pk, 'uniform').pvalue:.3f}, A90 AMIS/Eryn "
                     f"median {np.median(ratio):.2f} [5-95%: {np.percentile(ratio, 5):.2f}-{np.percentile(ratio, 95):.2f}]"
                     f", |dlevel| median {np.median(np.abs(ca - ce)):.3f} | {np.median(g('amis_time')):.0f} s, "
                     f"ESS {np.median(g('amis_ess')):.0f}, conv {np.mean(g('amis_converged')):.2f}")
        cd = [r for r in c if "amis_dist_p_cum_true" in r]
        if len(cd) >= 5:
            ks = lambda v: kstest(np.array(v), "uniform").pvalue
            lines.append(f"{'':>14} distance (n={len(cd)}): KS AMIS "
                         f"{ks([r['amis_dist_p_cum_true'] for r in cd]):.3f}, truth "
                         f"{ks([ref[r['i'].item()]['truth_dist_p_cum_true'] for r in cd]):.3f}, peak "
                         f"{ks([ref[r['i'].item()]['peak_dist_p_cum_true'] for r in cd]):.3f}; AMIS in90 "
                         f"{np.mean([abs(float(r['amis_dist_p_cum_true']) - 0.5) <= 0.45 for r in cd]):.2f}")
    (RES / "pp_amis_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    if sys.argv[1] == "run":
        os.environ.setdefault("NUMBA_NUM_THREADS", "2")
        OUT.mkdir(parents=True, exist_ok=True)
        run_one(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    elif sys.argv[1] == "collect":
        collect()


if __name__ == "__main__":
    main()
