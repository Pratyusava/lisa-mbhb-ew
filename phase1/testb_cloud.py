"""Test B, template-cloud part: chunked vs exact-response sky maps with the intrinsics marginalized.

Same six (M_det, lead, SNR) points as testb.py, N_DRAW draws each (random sky, orientation, merger time, q, spins;
one noise realization). Per event, on the nside-16 grid (NESTED, 3072 pixels):
  1. Eryn samples the intrinsic posterior from the chunked likelihood (localizer.cloud_sampler);
  2. the same N_SAMP samples, each with the same arrival-time grid, are evaluated with the chunked (1 d) and with the
     exact response (BBHx at t(f) for every bin and pixel); each map is the posterior predictive mean of L_i / Z_i;
  3. the fixed-truth chunked and exact maps are kept for reference.
Criterion (plan): chunked cloud map's A90 within 2x of the exact cloud map, and the truth inside the chunked 90%
region whenever it is inside the exact one.

Usage (one job per event; results/testb_cloud/ev_XX.npz):
  python testb_cloud.py run JOB [N_PROC]     # JOB = 0 .. 6 * N_DRAW - 1
  python testb_cloud.py collect              # -> results/testb_cloud_table.txt
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "testb_cloud"
POINTS = [(2e5, 30.0, 10.0), (2e5, 7.0, 25.0), (1e6, 14.0, 10.0), (1e6, 3.0, 25.0), (3e6, 7.0, 10.0), (3e6, 1.0, 30.0)]
N_DRAW = 2
N_SAMP = 32
ORDER = 4                                                  # nside 16
SEED = 20261203

_EV = _LAM = _BETA = None


def event(job):
    import localizer as L
    from bbhx.utils.constants import YRSID_SI
    rng = np.random.default_rng([SEED, job])
    ip = job % len(POINTS)
    M, lead, snr = POINTS[ip]
    q = rng.uniform(*L.BOUNDS[1])
    src = L.Source(m1=M / (1 + q), m2=M * q / (1 + q), chi1=rng.uniform(*L.BOUNDS[2]), chi2=rng.uniform(*L.BOUNDS[3]),
                   dist=10 * L.GPC, phi=rng.uniform(0, 2 * np.pi), inc=np.arccos(rng.uniform(-1, 1)),
                   lam=rng.uniform(0, 2 * np.pi), beta=np.arcsin(rng.uniform(-1, 1)), psi=rng.uniform(0, np.pi),
                   t_ref=rng.uniform(1.2, 2.2) * YRSID_SI)
    return ip, lead, snr, src, int(rng.integers(2 ** 31))


def _exact_map(args):
    import localizer as L
    tmpl, dd = args
    return L.marginalize(*L.exact_terms(_EV, _LAM, _BETA, dd, tmpl=tmpl), L.DistanceTable())


def run_one(job, n_proc):
    global _EV, _LAM, _BETA
    import localizer as L
    ip, lead, snr, src, noise_seed = event(job)
    t0 = time.time()
    model, dtab = L.Model(), L.DistanceTable()
    ev = L.Event(model, src, lead=lead * L.DAY, noise_seed=noise_seed, target_snr=snr)
    s = ev.truth
    dd = L.delta_grid(ev, center=ev.tau_bar(s.lam, s.beta)[0])
    ch = L.Chunks(ev, L.DAY)
    uniq = 4 * 4 ** ORDER + np.arange(12 * 4 ** ORDER)
    lam, beta = L.uniq_lam_beta(uniq)
    area = L.uniq_area(uniq)

    L.log(f"job {job}: event ready ({len(ev.f)} bins), building target")
    tg = L.IntrinsicTarget(ch, dd, dtab, s, snr, coarse_order=ORDER)
    _, info = L.cloud_sampler(tg, uniq, n_proc=n_proc, seed=job, n_sky=N_SAMP)
    t_eryn = time.time() - t0
    members = [tg.member(th) for th in info["samples"]]
    jobs = [(t, cc - tg.c0 + dd) for t, cc in members]

    def predictive(lns):
        lns = np.array(lns)
        lns -= np.logaddexp.reduce(lns + np.log(area), axis=1)[:, None]
        return np.logaddexp.reduce(lns, axis=0)

    ln_chunk = predictive([L.marginalize(*L.chunk_terms(ch, lam, beta, d, tmpl=t, resp=tg.resp), dtab)
                           for t, d in jobs])
    L.log(f"chunked cloud map done; exact maps for {len(jobs) + 1} templates")
    _EV, _LAM, _BETA = ev, lam, beta
    t1 = time.time()
    if n_proc > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(n_proc) as pool:
            ln_ex = pool.map(_exact_map, jobs + [(ev.tmpl, dd)], chunksize=1)
    else:
        ln_ex = [_exact_map(j) for j in jobs + [(ev.tmpl, dd)]]
    t_exact = time.time() - t1
    ln_exact, ln_exact_fixed = predictive(ln_ex[:-1]), ln_ex[-1]
    ln_chunk_fixed = tg.ln0

    def stats(ln):
        p = np.exp(ln + np.log(area) - (ln + np.log(area)).max())
        return L.moc_stats(uniq, p / p.sum(), s.lam, s.beta), p / p.sum()

    out = dict(job=job, point=ip, snr=snr, theta=L.intrinsics(s), eryn_tau=info["tau"], eryn_n_eff=info["n_eff"],
               eryn_converged=info["converged"], t_eryn=t_eryn, t_exact=t_exact, total_time=time.time() - t0)
    for name, ln in [("chunk_cloud", ln_chunk), ("exact_cloud", ln_exact), ("chunk_fixed", ln_chunk_fixed),
                     ("exact_fixed", ln_exact_fixed)]:
        st, p = stats(ln)
        out[f"{name}_prob"] = p.astype(np.float32)
        for k in ("a90", "a50", "searched", "p_cum_true"):
            out[f"{name}_{k}"] = st[k]
    out["tv_cloud"] = 0.5 * np.abs(out["chunk_cloud_prob"] - out["exact_cloud_prob"]).sum()
    np.savez_compressed(OUT / f"ev_{job:02d}.npz", **out)
    print(f"job {job} (point {ip}): A90 cloud chunk/exact {out['chunk_cloud_a90']:.0f}/{out['exact_cloud_a90']:.0f}, "
          f"fixed {out['chunk_fixed_a90']:.0f}/{out['exact_fixed_a90']:.0f} deg2, TV {out['tv_cloud']:.3f}, "
          f"Eryn conv {info['converged']}, {out['total_time'] / 60:.0f} min", flush=True)


def collect():
    rows = [dict(np.load(f)) for f in sorted(OUT.glob("ev_*.npz"))]
    lines = [f"Test B with template cloud: {len(rows)} events, nside 16, {N_SAMP} Eryn samples each, 1-day chunks.",
             "ratio = A90(chunked) / A90(exact); cover = truth inside 90% region (exact/chunked); "
             "cloud/fixed = A90(exact cloud) / A90(exact fixed).", ""]
    ok = 0
    for r in rows:
        ratio = r["chunk_cloud_a90"] / r["exact_cloud_a90"]
        ce, cc = r["exact_cloud_p_cum_true"] <= 0.9, r["chunk_cloud_p_cum_true"] <= 0.9
        good = 0.5 <= ratio <= 2 and (cc or not ce)
        ok += good
        M, lead, snr = POINTS[int(r["point"])]
        lines.append(f"job {int(r['job']):2d} {M:.0e} {lead:4g} d SNR {snr:4g}: ratio {ratio:.3f}, TV {float(r['tv_cloud']):.3f}, "
                     f"cover {int(ce)}/{int(cc)}, cloud/fixed {r['exact_cloud_a90'] / r['exact_fixed_a90']:.2f}, "
                     f"Eryn conv {bool(r['eryn_converged'])}, {float(r['total_time']) / 60:.0f} min "
                     f"{'PASS' if good else 'FAIL'}")
    lines += ["", f"Criterion: {ok}/{len(rows)} pass."]
    (RES / "testb_cloud_table.txt").write_text("\n".join(lines) + "\n")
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
