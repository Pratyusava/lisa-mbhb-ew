"""Map update cadence (paper I, Fig. 9): how quickly does the sky map of one event change as data arrive?

Per injection (the P-P injections of pp.py: same sources, same SNR at the point's lead time), one Gaussian noise
realization is drawn once on the full frequency grid, so every map below sees the same data stream, truncated at
its own time. Maps (intrinsics fixed at truth, adaptive multi-order, chunk length from the Test A rule) are made at
each simulated downlink:
  daily from 2 x lead (pp point lead) down to 3 d, then every 6 h down to 6 h before merger,
keeping only times where the optimal SNR is >= SNR_START.
Each map is flattened to nside NSIDE; between every pair (older i, newer j) we record
  TV[i, j]   = total-variation distance between the two maps,
  HOLD[i, j] = probability the newer map puts inside the older map's 90% region (0.9 when nothing changed).
The allowed map age at time t_j is the largest t_i - t_j such that every older map in between is still usable:
its 90% region holds >= 80% of the newer map's probability and is at most 1.25x the newer map's 90% area (a stale
map costs an observer sky to cover). TV <= 0.1 is reported too; it is too strict for maps of 10^4 deg^2.

Usage (one job per injection; results/cadence/ev_XXXXX.npz):
  python cadence.py run I [N_PROC]
  python cadence.py collect            # -> results/cadence_table.txt
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "cadence"
NSIDE = 128
SNR_START = 6.0
MIN_LEAD = 0.25                                           # d
TV_MAX, HOLD_MIN, AREA_MAX = 0.1, 0.8, 1.25


def schedule(lead_pp):
    """Downlink times [d before merger], earliest first."""
    daily = np.arange(np.ceil(2 * lead_pp), 3.0, -1.0)
    six_h = np.arange(3.0, MIN_LEAD - 1e-9, -0.25)
    return np.concatenate([daily, six_h])


def chunk_length(ev):
    """Test A rule W <~ 3 d x (1 mHz / f_max), at most 1 d, at least 1 h [s]."""
    import localizer as L
    return float(np.clip(3 * L.DAY * 1e-3 / ev.f.max(), 3600.0, L.DAY))


def events(i):
    """Events of injection i on its downlink schedule, all sharing one noise realization (earliest first)."""
    import localizer as L
    import pp
    ip, lead_pp, src, snr_pp, noise_seed = pp.injection(i)
    model = L.Model()
    ref = L.Event(model, src, lead=lead_pp * L.DAY, target_snr=snr_pp)        # sets the distance
    src = ref.truth
    leads = schedule(lead_pp)
    last = L.Event(model, src, lead=leads[-1] * L.DAY)
    rng = np.random.default_rng(noise_seed)
    sig = np.sqrt(last.S / (4 * last.df))
    noise = sig * (rng.standard_normal(last.h.shape) + 1j * rng.standard_normal(last.h.shape))
    k_last = np.rint(last.f / last.df).astype(np.int64)
    out = []
    for lead in leads:
        ev = L.Event(model, src, lead=lead * L.DAY)
        if ev.snr() < SNR_START:
            continue
        j = np.searchsorted(k_last, np.rint(ev.f / ev.df).astype(np.int64))
        ev.d = ev.h + noise[:, j]                                             # same noise on the shared bins
        ev.wd = ev.W * np.conj(ev.d)
        out.append((lead, ev))
    return ip, lead_pp, snr_pp, src, out


def top90(p):
    idx = np.argsort(p)[::-1]
    m = np.zeros(len(p), bool)
    m[idx[:np.searchsorted(np.cumsum(p[idx]), 0.9) + 1]] = True
    return m


def run_one(i):
    import localizer as L
    t0 = time.time()
    ip, lead_pp, snr_pp, s, evs = events(i)
    dtab = L.DistanceTable()
    L.log(f"inj {i} (point {ip}): {len(evs)} downlinks from {evs[0][0]:g} d to {evs[-1][0]:g} d")
    rows, maps = [], []
    for lead, ev in evs:
        t = time.time()
        dd = L.delta_grid(ev, center=ev.tau_bar(s.lam, s.beta)[0])
        W = chunk_length(ev)
        ch = L.chunks_for(ev, ev.snr(), W)
        u, _, p = L.sky_map(lambda la, be: L.chunk_terms(ch, la, be, dd), dtab, ev.snr())
        st = L.moc_stats(u, p, s.lam, s.beta)
        maps.append(L.flatten(u, p, NSIDE).astype(np.float32))
        rows.append((lead, ev.snr(), W, st["a90"], st["a50"], st["searched"], st["p_cum_true"], time.time() - t))
        L.log(f"lead {lead:6.2f} d: SNR {ev.snr():5.1f}, chunk {W / 3600:4.1f} h, A90 {st['a90']:8.1f} deg2, "
              f"p_true {st['p_cum_true']:.2f}, {time.time() - t:.0f} s")
    P = np.array(maps, dtype=np.float64)
    n = len(P)
    tv = np.zeros((n, n), np.float32)
    hold = np.zeros((n, n), np.float32)
    regions = [top90(p) for p in P]
    for a in range(n):
        tv[a] = 0.5 * np.abs(P - P[a]).sum(1)
        hold[a] = P[:, regions[a]].sum(1)                  # hold[a, b] = P_b(90% region of map a)
    r = np.array(rows)
    np.savez_compressed(OUT / f"ev_{i:05d}.npz", i=i, point=ip, lead_pp=lead_pp, snr_pp=snr_pp,
                        theta=L.intrinsics(s), lam=s.lam, beta=s.beta, lead=r[:, 0], snr=r[:, 1], chunk=r[:, 2],
                        a90=r[:, 3], a50=r[:, 4], searched=r[:, 5], p_cum_true=r[:, 6], map_time=r[:, 7],
                        tv=tv, hold=hold, maps=np.array(maps), nside=NSIDE, total_time=time.time() - t0)
    print(f"inj {i} (point {ip}): {n} maps, A90 {r[0, 3]:.0f} -> {r[-1, 3]:.1f} deg2, "
          f"median map {np.median(r[:, 7]):.0f} s, {(time.time() - t0) / 60:.0f} min", flush=True)


def allowed_age(lead, ok):
    """Largest lead[a] - lead[b] (a older, b newer) with ok on every pair in between; per newer map b [d]."""
    n = len(lead)
    age = np.zeros(n)
    for b in range(n):
        a = b
        while a > 0 and ok[a - 1, b]:
            a -= 1
        age[b] = lead[a] - lead[b]
    return age


def collect():
    import pp
    rows = [dict(np.load(f)) for f in sorted(OUT.glob("ev_*.npz"))]
    bins = [(30, 60), (14, 30), (7, 14), (3, 7), (1, 3), (0.25, 1)]
    lines = [f"Map update cadence: {len(rows)} injections, intrinsics fixed, nside {NSIDE}.",
             f"Median allowed map age [d] per lead-time bin: TV <= {TV_MAX} | old 90% region holds >= {HOLD_MIN} of the new"
             f" map and A90(old) <= {AREA_MAX} A90(new); median A90 [deg2]; (n maps). Ages are limited by the schedule"
             " (first map at 2x the P-P lead).", ""]
    for ip, (M, lead_pp) in enumerate(pp.POINTS):
        rr = [r for r in rows if int(r["point"]) == ip]
        if not rr:
            continue
        lead = np.concatenate([r["lead"] for r in rr])
        age_tv = np.concatenate([allowed_age(r["lead"], r["tv"] <= TV_MAX) for r in rr])
        age_hold = np.concatenate([allowed_age(r["lead"], (r["hold"] >= HOLD_MIN)
                                               & (r["a90"][:, None] <= AREA_MAX * r["a90"][None, :])) for r in rr])
        a90 = np.concatenate([r["a90"] for r in rr])
        cells = []
        for lo, hi in bins:
            m = (lead > lo) & (lead <= hi)
            if m.sum():
                cells.append(f"{lo:g}-{hi:g} d: {np.median(age_tv[m]):4.2f} | {np.median(age_hold[m]):4.2f}, "
                             f"A90 {np.median(a90[m]):.0f} ({m.sum()})")
        lines.append(f"M {M:.0e}, pp lead {lead_pp:g} d, {len(rr)} inj: " + "; ".join(cells))
    (RES / "cadence_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    if sys.argv[1] == "run":
        os.environ.setdefault("NUMBA_NUM_THREADS", sys.argv[3] if len(sys.argv) > 3 else "2")
        OUT.mkdir(parents=True, exist_ok=True)
        run_one(int(sys.argv[2]))
    elif sys.argv[1] == "collect":
        collect()


if __name__ == "__main__":
    main()
