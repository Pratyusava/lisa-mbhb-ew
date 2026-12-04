"""High-SNR P-P test of the localizer (sky + distance, intrinsics at truth): the regime where the (cos i, psi)
quadrature, 1-d chunks and a fixed base grid fail (fixed 4 Dec 2026: amplitude-space marginalization, chunks_for,
sky_map). Same construction as pp.py, with the selection cut at optimal SNR >= SNR_MIN = 100 in both the injections
and the analysis prior, and D_MAX lowered to 15 Gpc in both (any D_MAX is a valid prior if shared; at SNR >= 100 the
default 100 Gpc makes rejection sampling slow).

Usage (one job per injection; results/pp_hi/ev_XXXXX.npz):
  python pp_hi.py run I
  python pp_hi.py collect             # -> results/pp_hi_table.txt
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "pp_hi"
POINTS = [(2e5, 1.0), (2e5, 0.25), (1e6, 0.25)]           # (M_det [Msun], lead [d])
SEED = 20261204
SNR_MIN = 100.0
D_MAX_GPC = 15.0


def setup():
    import localizer as L
    import pp
    pp.POINTS, pp.SEED, pp.SNR_MIN = POINTS, SEED, SNR_MIN
    L.D_MAX = D_MAX_GPC * L.GPC
    L.RHO_MIN = SNR_MIN
    return L, pp


def run_one(i):
    L, pp = setup()
    t0 = time.time()
    ip, lead, src, snr, noise_seed = pp.injection(i)
    dtab = L.DistanceTable()
    ev = L.Event(pp._MODEL, src, lead=lead * L.DAY, noise_seed=noise_seed, target_snr=snr)
    s = ev.truth
    dd = L.delta_grid(ev, center=ev.tau_bar(s.lam, s.beta)[0])
    ch = L.chunks_for(ev, snr)
    fn = lambda la, be: L.chunk_terms(ch, la, be, dd)
    t = time.time()
    u, _, p = L.sky_map(fn, dtab, snr)
    st = L.moc_stats(u, p, s.lam, s.beta)
    dm = L.distance_map(fn, u, p, dtab, s.dist)
    out = dict(i=i, point=ip, snr=snr, lam=s.lam, beta=s.beta, inc=s.inc, dist=s.dist, n_chunks=len(ch.idx),
               map_time=time.time() - t, total_time=time.time() - t0, uniq=u, prob=p.astype(np.float32),
               **{k: st[k] for k in ("a90", "a50", "searched", "p_cum_true")},
               **{k: dm[k] for k in ("dist_post_mean", "dist_post_sd", "dist_p_cum_true")})
    np.savez_compressed(OUT / f"ev_{i:05d}.npz", **out)
    print(f"inj {i} (point {ip}, SNR {snr:.0f}): level {st['p_cum_true']:.2f}, A90 {st['a90']:.3g} deg2, distance "
          f"level {dm['dist_p_cum_true']:.2f}, sd/D {dm['dist_post_sd'] / s.dist:.3f}, {len(ch.idx)} chunks, "
          f"{out['total_time']:.0f} s", flush=True)


def collect():
    from scipy.stats import kstest
    rows = [dict(np.load(f)) for f in sorted(OUT.glob("ev_*.npz"))]
    d = {k: np.array([r[k] for r in rows]) for k in ("point", "snr", "a90", "p_cum_true", "dist_p_cum_true",
                                                       "dist_post_sd", "dist", "total_time")}
    lines = [f"High-SNR P-P (SNR >= {SNR_MIN:g}, D_MAX {D_MAX_GPC:g} Gpc, intrinsics at truth): {len(rows)} injections.",
             "KS p of the sky / distance credible level; fraction of truths inside the 90% region; median SNR, A90, "
             "sd/D, time.", ""]
    for ip, pt in [(None, "all")] + list(enumerate(POINTS)):
        m = np.ones(len(rows), bool) if ip is None else d["point"] == ip
        if m.sum() < 5:
            continue
        c, cd = d["p_cum_true"][m], d["dist_p_cum_true"][m]
        lines.append(f"{str(pt):>14} n={m.sum():4d} | sky KS {kstest(c, 'uniform').pvalue:.2f}, in90 {(c < 0.9).mean():.2f}"
                     f" | dist KS {kstest(cd, 'uniform').pvalue:.2f} | SNR {np.median(d['snr'][m]):.0f}, A90 "
                     f"{np.median(d['a90'][m]):.3g} deg2, sd/D {np.median(d['dist_post_sd'][m] / d['dist'][m]):.3f}, "
                     f"{np.median(d['total_time'][m]):.0f} s")
    (RES / "pp_hi_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    if sys.argv[1] == "run":
        os.environ.setdefault("NUMBA_NUM_THREADS", "4")
        OUT.mkdir(parents=True, exist_ok=True)
        run_one(int(sys.argv[2]))
    elif sys.argv[1] == "collect":
        collect()


if __name__ == "__main__":
    main()
