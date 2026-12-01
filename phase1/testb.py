"""Test B: chunked vs exact-response sky maps, intrinsics fixed at the truth.

Six (M_det, lead time, SNR) points spanning the early-warning regime, N_DRAW random sky/orientation/merger-time
draws each, one Gaussian noise realization per event; the distance is set so the optimal SNR equals the target.
Both maps use the same data, frequency bins, arrival-time grid, priors and marginalization (localizer.py); they
differ only in the response: BBHx at t(f) for every bin (exact) vs frozen per chunk (0.5, 1, 2 d).
Criterion (plan): chunked 90% area within 2x of the exact map, and the truth inside the chunked 90% region
whenever it is inside the exact one.

Usage: python testb.py [n_proc]   ->   results/testb.npz (maps and summaries). Template cloud: later.
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
NSIDE = 32
CHUNKS = np.array([0.5, 1.0, 2.0])                        # days
POINTS = [  # (M_det [Msun], lead [d], target SNR)
    (2e5, 30.0, 10.0), (2e5, 7.0, 25.0),
    (1e6, 14.0, 10.0), (1e6, 3.0, 25.0),
    (3e6, 7.0, 10.0), (3e6, 1.0, 30.0),
]
Q = 0.5
N_DRAW = 8
SEED = 20261201


def draw(rng):
    from bbhx.utils.constants import YRSID_SI
    return dict(lam=rng.uniform(0, 2 * np.pi), beta=np.arcsin(rng.uniform(-1, 1)), inc=np.arccos(rng.uniform(-1, 1)),
                psi=rng.uniform(0, np.pi), phi=rng.uniform(0, 2 * np.pi), t_ref=rng.uniform(1.2, 2.2) * YRSID_SI)


def run_one(args):
    ip, idraw, e, seed = args
    import healpy as hp
    import localizer as L
    M, lead, snr = POINTS[ip]
    t0 = time.time()
    model, dtab = L.Model(), L.DistanceTable()
    s = L.Source(m1=M / (1 + Q), m2=M * Q / (1 + Q), chi1=0.0, chi2=0.0, dist=10 * L.GPC, **e)
    ev = L.Event(model, s, lead=lead * L.DAY, noise_seed=seed, target_snr=snr)
    lam, beta = L.sky_grid(NSIDE)
    pix_area = hp.nside2pixarea(NSIDE, degrees=True)
    tp = hp.ang2pix(NSIDE, 0.5 * np.pi - e["beta"], e["lam"])
    dd = L.delta_grid(ev, center=ev.tau_bar(e["lam"], e["beta"])[0])
    B, Mm = L.exact_terms(ev, lam, beta, dd)
    lne = L.marginalize(B, Mm, dtab)
    t_exact = time.time() - t0
    out = dict(ln_exact=lne.astype(np.float32), true_pix=tp, n_bins=len(ev.f), dist=ev.truth.dist,
               exact=L.area_stats(L.normalize(lne), pix_area, tp), chunk=[], ln_chunk=[], t_chunk=[], n_chunk=[])
    for W in CHUNKS:
        t1 = time.time()
        ch = L.Chunks(ev, W * L.DAY)
        B, Mm = L.chunk_terms(ch, lam, beta, dd)
        lnc = L.marginalize(B, Mm, dtab)
        out["t_chunk"].append(time.time() - t1)
        out["ln_chunk"].append(lnc.astype(np.float32))
        out["chunk"].append(L.area_stats(L.normalize(lnc), pix_area, tp))
        out["n_chunk"].append(len(ch.t_k))
    out["t_exact"] = t_exact
    print(f"point {ip} draw {idraw}: {len(ev.f)} bins, exact {t_exact:.0f}s, A90 exact {out['exact']['a90']:.0f} | "
          + " ".join(f"{W:g}d {c['a90']:.0f}" for W, c in zip(CHUNKS, out["chunk"])), flush=True)
    return ip, idraw, out


def main(n_proc=6):
    os.environ.setdefault("NUMBA_NUM_THREADS", "2")
    rng = np.random.default_rng(SEED)
    jobs = [(ip, k, draw(rng), int(rng.integers(2 ** 31))) for ip in range(len(POINTS)) for k in range(N_DRAW)]
    t0 = time.time()
    with Pool(n_proc) as pool:
        res = pool.map(run_one, jobs, chunksize=1)
    nP, nD, nW = len(POINTS), N_DRAW, len(CHUNKS)
    keys = ["a90", "a50", "searched", "p_cum_true"]
    exact = {k: np.zeros((nP, nD)) for k in keys}
    chunk = {k: np.zeros((nP, nD, nW)) for k in keys}
    ln_exact = np.zeros((nP, nD, 12 * NSIDE ** 2), np.float32)
    ln_chunk = np.zeros((nP, nD, nW, 12 * NSIDE ** 2), np.float32)
    misc = {k: np.zeros((nP, nD)) for k in ("true_pix", "n_bins", "dist", "t_exact")}
    t_chunk, n_chunk = np.zeros((nP, nD, nW)), np.zeros((nP, nD, nW))
    for ip, k, o in res:
        for key in keys:
            exact[key][ip, k] = o["exact"][key]
            chunk[key][ip, k] = [c[key] for c in o["chunk"]]
        ln_exact[ip, k], ln_chunk[ip, k] = o["ln_exact"], np.array(o["ln_chunk"])
        for key in misc:
            misc[key][ip, k] = o[key]
        t_chunk[ip, k], n_chunk[ip, k] = o["t_chunk"], o["n_chunk"]
    RES.mkdir(exist_ok=True)
    np.savez(RES / "testb.npz", points=np.array(POINTS), chunks=CHUNKS, nside=NSIDE, ln_exact=ln_exact,
             ln_chunk=ln_chunk, t_chunk=t_chunk, n_chunk=n_chunk,
             **{f"exact_{k}": v for k, v in exact.items()}, **{f"chunk_{k}": v for k, v in chunk.items()},
             **misc)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
