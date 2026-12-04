"""Sky area vs lead time on (M_src, z) (paper I, Fig. 7).

Grid: total source-frame mass M_SRC x redshift Z (Planck18 luminosity distance, M_det = M_src (1 + z)); per cell
N_DRAW sources with sky and orientation isotropic, q and spins uniform over localizer.BOUNDS, merger time uniform over
a year (the population at that (M, z), not detection-selected). Each draw is one noise stream observed at every lead
in LEADS (shared noise, truncated at each lead, as in cadence.py); at each lead with optimal SNR >= SNR_MAP the
localizer makes a sky map with intrinsics at truth (the peak template gives maps ~5-10% larger, P-P run) plus the
distance layer. Recorded: SNR, A90, A50, searched area, credible levels of the truth (sky, distance), distance sd.

Jobs: one per (cell, draw), index J = (cell * N_DRAW + draw); cells ordered M-major.
  python area_lead.py run J            # -> results/area_lead/ev_XXXXX.npz
  python area_lead.py collect          # -> results/area_lead_table.txt (median A90 over detected draws, detected
                                       #    fraction, per cell and lead)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "area_lead"
M_SRC = [1e5, 3e5, 1e6, 3e6]
Z = [0.5, 1.0, 2.0, 3.0, 5.0]
LEADS = [60.0, 30.0, 14.0, 7.0, 3.0, 1.0, 0.25]           # d before merger
N_DRAW = 40
SNR_MAP = 8.0
SEED = 20261203
N_JOBS = len(M_SRC) * len(Z) * N_DRAW


def cell(j):
    c, draw = divmod(j, N_DRAW)
    return M_SRC[c // len(Z)], Z[c % len(Z)], draw


def source(j):
    import localizer as L
    from astropy.cosmology import Planck18
    from bbhx.utils.constants import YRSID_SI
    M, z, _ = cell(j)
    rng = np.random.default_rng([SEED, j])
    q = rng.uniform(*L.BOUNDS[1])
    Md = M * (1 + z)
    src = L.Source(m1=Md / (1 + q), m2=Md * q / (1 + q), chi1=rng.uniform(*L.BOUNDS[2]),
                   chi2=rng.uniform(*L.BOUNDS[3]), dist=Planck18.luminosity_distance(z).to("m").value,
                   phi=rng.uniform(0, 2 * np.pi), inc=np.arccos(rng.uniform(-1, 1)), lam=rng.uniform(0, 2 * np.pi),
                   beta=np.arcsin(rng.uniform(-1, 1)), psi=rng.uniform(0, np.pi),
                   t_ref=rng.uniform(1.2, 2.2) * YRSID_SI)
    return src, int(rng.integers(2 ** 31))


def run_one(j):
    import localizer as L
    t0 = time.time()
    M, z, draw = cell(j)
    src, noise_seed = source(j)
    model, dtab = L.Model(), L.DistanceTable()
    last = L.Event(model, src, lead=LEADS[-1] * L.DAY)
    rng = np.random.default_rng(noise_seed)
    noise = np.sqrt(last.S / (4 * last.df)) * (rng.standard_normal(last.h.shape)
                                               + 1j * rng.standard_normal(last.h.shape))
    k_last = np.rint(last.f / last.df).astype(np.int64)
    rows = []
    for lead in LEADS:
        try:
            ev = L.Event(model, src, lead=lead * L.DAY)
            snr = ev.snr() if len(ev.f) else 0.0
        except ValueError:                                 # still below the low-frequency cutoff at this lead
            snr = 0.0
        if snr < SNR_MAP:
            rows.append((lead, snr) + (np.nan,) * 7)
            continue
        t = time.time()
        jj = np.searchsorted(k_last, np.rint(ev.f / ev.df).astype(np.int64))
        ev.d = ev.h + noise[:, jj]
        ev.wd = ev.W * np.conj(ev.d)
        dd = L.delta_grid(ev, center=ev.tau_bar(src.lam, src.beta)[0])
        ch = L.chunks_for(ev, snr)                         # 1-d chunks, shorter near the end at high SNR
        fn = lambda la, be, ch=ch, dd=dd: L.chunk_terms(ch, la, be, dd)
        u, _, p = L.sky_map(fn, dtab, snr)
        st = L.moc_stats(u, p, src.lam, src.beta)
        dm = L.distance_map(fn, u, p, dtab, src.dist)
        rows.append((lead, snr, st["a90"], st["a50"], st["searched"], st["p_cum_true"], dm["dist_p_cum_true"],
                     dm["dist_post_sd"] / src.dist, time.time() - t))
        L.log(f"J {j} (M {M:.0e}, z {z:g}): lead {lead:5.2f} d, SNR {snr:6.1f}, A90 {st['a90']:9.1f} deg2, "
              f"sd(D)/D {dm['dist_post_sd'] / src.dist:.2f}, {time.time() - t:.0f} s")
    r = np.array(rows)
    np.savez_compressed(OUT / f"ev_{j:05d}.npz", j=j, M_src=M, z=z, draw=draw, theta=L.intrinsics(src),
                        lam=src.lam, beta=src.beta, inc=src.inc, dist=src.dist, lead=r[:, 0], snr=r[:, 1],
                        a90=r[:, 2], a50=r[:, 3], searched=r[:, 4], p_cum_true=r[:, 5], dist_p_cum_true=r[:, 6],
                        dist_rel_sd=r[:, 7], map_time=r[:, 8], total_time=time.time() - t0)
    print(f"J {j} (M {M:.0e}, z {z:g}): {np.isfinite(r[:, 2]).sum()} maps, {time.time() - t0:.0f} s", flush=True)


def collect():
    rows = [dict(np.load(f)) for f in sorted(OUT.glob("ev_*.npz"))]
    lines = [f"Sky area vs lead time: {len(rows)} sources; per cell and lead: median A90 [deg2] over sources with "
             f"SNR >= {SNR_MAP:g} (fraction of sources with a map); intrinsics at truth.", "",
             f"{'M_src':>7} {'z':>4} | " + " | ".join(f"{l:>14g} d" for l in LEADS)]
    for M in M_SRC:
        for z in Z:
            rr = [r for r in rows if float(r["M_src"]) == M and float(r["z"]) == z]
            if not rr:
                continue
            a = np.array([r["a90"] for r in rr])
            cells = []
            for k in range(len(LEADS)):
                ok = np.isfinite(a[:, k])
                cells.append(f"{np.median(a[ok, k]):9.0f} ({ok.mean():.2f})" if ok.any() else f"{'-':>9} (0.00)")
            lines.append(f"{M:7.0e} {z:4g} | " + " | ".join(cells))
    (RES / "area_lead_table.txt").write_text("\n".join(lines) + "\n")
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
