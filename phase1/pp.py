"""P-P test of the localizer: fixed-intrinsics vs template-cloud sky maps over injections drawn from the prior.

Per injection (one Gaussian noise realization, 1-day chunks, adaptive multi-order maps):
  truth  - intrinsics fixed at the injected values (BAYESTAR's assumption with a perfect template);
  peak   - intrinsics fixed at the posterior peak (what a fixed-template pipeline would use);
  cloud  - intrinsics marginalized with Eryn (localizer.cloud_sampler).
Recorded: credible level of the true sky position (the P-P statistic), A90, A50, searched area, Eryn diagnostics;
for truth and peak also the distance layer (per-pixel posterior mean/sd of D) and P(D <= D_true) (distance P-P).

Injections, per (M_det, lead) point of Test B, are draws from the localizer's prior restricted to optimal SNR >= 8 at
the point's lead time: sky and orientation isotropic, phase/psi uniform, merger time uniform in [1.2, 2.2] yr, q and
spins uniform over localizer.BOUNDS, total detector-frame mass fixed at the point (injection(mc=True): lnMc
uniform over the point's Mc span instead, the analysis prior box), p(D) ~ D^2 on (0, D_MAX]. Drawn
exactly by rejection: accept (sky, orientation, intrinsics) with probability (min(D_8, D_MAX) / D_MAX)^3, D_8 the
distance where the optimal SNR is 8, then D ~ D^2 on (0, min(D_8, D_MAX)). The analysis prior carries the same cut
(localizer.RHO_MIN = 8), so the P-P test is exact. (Before 3 Dec 2026 the sky was drawn isotropic and the SNR as
8 u^(-1/3), which ignores that detectable sources favour directions and orientations where LISA is more sensitive,
and put some sources beyond D_MAX: the 3e6 points failed P-P for that reason.)

Usage (one job per index range; jobs are independent, results/pp/ev_XXXXX.npz):
  python pp.py run START COUNT [N_PROC]     # injections START .. START+COUNT-1
  python pp.py collect                       # -> results/pp_summary.npz and a P-P table
  python pp.py redist I                      # recompute only the truth/peak distance layers of ev_I (fixed
                                             # distance CDF, 4 Dec 2026); reads ./ev_I.npz or results/pp/ev_I.npz,
                                             # writes results/pp_redist/ev_I.npz (old levels kept as *_v1)
Injection i is a deterministic function of (SEED, i), so jobs can be split any way.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "pp"
POINTS = [(2e5, 30.0), (2e5, 7.0), (1e6, 14.0), (1e6, 3.0), (3e6, 7.0), (3e6, 1.0)]   # (M_det [Msun], lead [d])
SEED = 20261202
SNR_MIN = 8.0


_MODEL = None


def lnmc_box(M):
    """ln Mc [Msun] span of total mass M over q in BOUNDS[1]: the lnMc prior box of point M under mc=True."""
    import localizer as L
    return tuple(float(np.log(M * (q / (1 + q) ** 2) ** 0.6)) for q in L.BOUNDS[1])


def injection(i, mc=False):
    """Point index, lead [d], Source (distance set), optimal SNR and noise seed of injection i.
    mc=False: total detector-frame mass fixed at the point, q uniform (truths on the curve lnMc = f(q), not a draw
    from the analysis prior, which is uniform in (lnMc, q) independently). mc=True (14 Dec 2026): lnMc uniform over
    lnmc_box(M) and q uniform, independent: a draw from the analysis prior with BOUNDS[0] = lnmc_box(M) (own seeds)."""
    global _MODEL
    import localizer as L
    from bbhx.utils.constants import YRSID_SI
    _MODEL = _MODEL or L.Model()
    rng = np.random.default_rng([SEED, i, 1] if mc else [SEED, i])
    ip = i % len(POINTS)
    M, lead = POINTS[ip]
    d_ref = 10 * L.GPC
    while True:
        q = rng.uniform(*L.BOUNDS[1])
        if mc:
            M = np.exp(rng.uniform(*lnmc_box(POINTS[ip][0]))) * (1 + q) ** 1.2 / q ** 0.6
        src = L.Source(m1=M / (1 + q), m2=M * q / (1 + q), chi1=rng.uniform(*L.BOUNDS[2]),
                       chi2=rng.uniform(*L.BOUNDS[3]), dist=d_ref, phi=rng.uniform(0, 2 * np.pi),
                       inc=np.arccos(rng.uniform(-1, 1)), lam=rng.uniform(0, 2 * np.pi),
                       beta=np.arcsin(rng.uniform(-1, 1)), psi=rng.uniform(0, np.pi),
                       t_ref=rng.uniform(1.2, 2.2) * YRSID_SI)
        snr_ref = L.Event(_MODEL, src, lead=lead * L.DAY).snr()
        d_top = min(d_ref * snr_ref / SNR_MIN, L.D_MAX)
        if rng.uniform() < (d_top / L.D_MAX) ** 3:
            break
    dist = d_top * rng.uniform() ** (1 / 3)
    src = L.Source(**{**src.__dict__, "dist": dist})
    return ip, lead, src, snr_ref * d_ref / dist, int(rng.integers(2 ** 31))


def run_one(i, n_proc):
    import localizer as L
    ip, lead, src, snr, noise_seed = injection(i)
    L.RHO_MIN = SNR_MIN                                    # analysis prior = injection prior (set before any fork)
    t0 = time.time()
    model, dtab = L.Model(), L.DistanceTable()
    ev = L.Event(model, src, lead=lead * L.DAY, noise_seed=noise_seed, target_snr=snr)
    s = ev.truth
    dd = L.delta_grid(ev, center=ev.tau_bar(s.lam, s.beta)[0])
    ch = L.chunks_for(ev, snr)
    out = dict(i=i, point=ip, snr=snr, theta=L.intrinsics(s), lam=s.lam, beta=s.beta, inc=s.inc, dist=s.dist,
               n_bins=len(ev.f))

    def record(name, uniq, prob, dt, terms_fn=None):
        st = L.moc_stats(uniq, prob, s.lam, s.beta)
        for k in ("a90", "a50", "searched", "p_cum_true"):
            out[f"{name}_{k}"] = st[k]
        out[f"{name}_time"] = dt
        out[f"{name}_uniq"], out[f"{name}_prob"] = uniq, prob.astype(np.float32)
        if terms_fn is not None:                           # distance layer
            t = time.time()
            for k, v in L.distance_map(terms_fn, uniq, prob, dtab, s.dist).items():
                out[f"{name}_{k}"] = v
            out[f"{name}_dist_time"] = time.time() - t

    L.log(f"inj {i}: event ready ({len(ev.f)} bins), truth map")
    t = time.time()
    u, _, p = L.sky_map(lambda la, be: L.chunk_terms(ch, la, be, dd), dtab, snr)
    record("truth", u, p, time.time() - t, lambda la, be: L.chunk_terms(ch, la, be, dd))

    L.log("truth map done; cloud")
    t = time.time()
    tg = L.IntrinsicTarget(ch, dd, dtab, s, snr)
    ln, info = L.cloud_sampler(tg, u, n_proc=n_proc, seed=i)
    pc = np.exp(ln + np.log(L.uniq_area(u)) - (ln + np.log(L.uniq_area(u))).max())
    record("cloud", u, pc / pc.sum(), time.time() - t)
    for k in ("tau", "n_eff", "n_steps", "converged", "acceptance", "theta_peak"):
        out[f"eryn_{k}"] = info[k]
    out["eryn_samples"] = info["samples"]

    L.log("cloud done; peak map")
    t = time.time()
    tp, cc = tg.member(info["theta_peak"])
    ddp = cc - tg.c0 + dd
    u2, _, p2 = L.sky_map(lambda la, be: L.chunk_terms(ch, la, be, ddp, tmpl=tp), dtab, snr)
    record("peak", u2, p2, time.time() - t, lambda la, be: L.chunk_terms(ch, la, be, ddp, tmpl=tp))
    out["total_time"] = time.time() - t0
    np.savez_compressed(OUT / f"ev_{i:05d}.npz", **out)
    print(f"inj {i} (point {ip}, SNR {snr:.1f}): credible level truth/peak/cloud {out['truth_p_cum_true']:.2f}/"
          f"{out['peak_p_cum_true']:.2f}/{out['cloud_p_cum_true']:.2f}, A90 {out['truth_a90']:.0f}/{out['peak_a90']:.0f}/"
          f"{out['cloud_a90']:.0f} deg2, distance level truth/peak {out['truth_dist_p_cum_true']:.2f}/"
          f"{out['peak_dist_p_cum_true']:.2f}, Eryn tau {info['tau']:.0f} n_eff {info['n_eff']:.0f} conv {info['converged']}, "
          f"{out['total_time']:.0f} s", flush=True)


def redist(i):
    import localizer as L
    src_f = Path(f"ev_{i:05d}.npz")
    r = dict(np.load(src_f if src_f.exists() else OUT / src_f))
    ip, lead, src, snr, noise_seed = injection(i)
    L.RHO_MIN = SNR_MIN
    t0 = time.time()
    dtab = L.DistanceTable()
    ev = L.Event(_MODEL, src, lead=lead * L.DAY, noise_seed=noise_seed, target_snr=snr)
    s = ev.truth
    dd = L.delta_grid(ev, center=ev.tau_bar(s.lam, s.beta)[0])
    ch = L.chunks_for(ev, snr)
    tg = L.IntrinsicTarget(ch, dd, dtab, s, snr)
    tp, cc = tg.member(r["eryn_theta_peak"])
    ddp = cc - tg.c0 + dd
    fns = {"truth": lambda la, be: L.chunk_terms(ch, la, be, dd),
           "peak": lambda la, be: L.chunk_terms(ch, la, be, ddp, tmpl=tp)}
    for name, fn in fns.items():
        r[f"{name}_dist_p_cum_true_v1"] = r[f"{name}_dist_p_cum_true"]
        for k, v in L.distance_map(fn, r[f"{name}_uniq"], r[f"{name}_prob"].astype(float), dtab, s.dist).items():
            r[f"{name}_{k}"] = v
    out = RES / "pp_redist"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"ev_{i:05d}.npz", **r)
    print(f"inj {i}: distance level truth {float(r['truth_dist_p_cum_true_v1']):.3f} -> {r['truth_dist_p_cum_true']:.3f}, "
          f"peak {float(r['peak_dist_p_cum_true_v1']):.3f} -> {r['peak_dist_p_cum_true']:.3f}, {time.time() - t0:.0f} s",
          flush=True)


def collect():
    from scipy.stats import kstest
    files = sorted(OUT.glob("ev_*.npz"))
    keys = ["i", "point", "snr"] + [f"{m}_{k}" for m in ("truth", "peak", "cloud")
                                    for k in ("a90", "a50", "searched", "p_cum_true", "time")] \
        + [f"{m}_dist_{k}" for m in ("truth", "peak") for k in ("p_cum_true", "post_mean", "post_sd")] \
        + ["dist", "eryn_tau", "eryn_n_eff", "eryn_converged", "total_time"]
    rows = [dict(np.load(f)) for f in files]
    d = {k: np.array([r[k] for r in rows]) for k in keys}
    np.savez(RES / "pp_summary.npz", **d)
    lines = [f"P-P test: {len(rows)} injections; credible level of the truth should be U(0, 1). KS p-values and median "
             "A90 [deg2]; Eryn converged in {:d}/{:d}.".format(int(d["eryn_converged"].sum()), len(rows)), ""]
    for ip, pt in [(None, "all")] + list(enumerate(POINTS)):
        m = np.ones(len(rows), bool) if ip is None else d["point"] == ip
        if m.sum() < 5:
            continue
        cells = [f"{name}: KS p {kstest(d[f'{name}_p_cum_true'][m], 'uniform').pvalue:.3f}, "
                 f"A90 {np.median(d[f'{name}_a90'][m]):.0f}" for name in ("truth", "peak", "cloud")]
        cells += [f"D {name}: KS p {kstest(d[f'{name}_dist_p_cum_true'][m], 'uniform').pvalue:.3f}, "
                  f"sd/D {np.median(d[f'{name}_dist_post_sd'][m] / d['dist'][m]):.2f}" for name in ("truth", "peak")]
        lines.append(f"{str(pt):>16} n={m.sum():4d} | " + " | ".join(cells))
    (RES / "pp_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    if sys.argv[1] == "run":
        os.environ.setdefault("NUMBA_NUM_THREADS", "2")
        OUT.mkdir(parents=True, exist_ok=True)
        start, count = int(sys.argv[2]), int(sys.argv[3])
        n_proc = int(sys.argv[4]) if len(sys.argv) > 4 else 1
        for i in range(start, start + count):
            if not (OUT / f"ev_{i:05d}.npz").exists():
                run_one(i, n_proc)
    elif sys.argv[1] == "redist":
        os.environ.setdefault("NUMBA_NUM_THREADS", "4")
        redist(int(sys.argv[2]))
    elif sys.argv[1] == "collect":
        collect()


if __name__ == "__main__":
    main()
