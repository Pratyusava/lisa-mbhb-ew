"""Foreground-modulation check (paper I): the localizer assumes a stationary PSD; the galactic foreground is not.

Noise model (locally stationary): the noise in bin f has the covariance of the time t(f) at which the signal sweeps
through f,
    C(f) = S_inst(f) I + S_gal(f) [[m_A, c_AE], [c_AE, m_E]](t(f)),
with S_gal the year-averaged foreground of the stationary model (psd_AE minus the instrument), and m_A, m_E, c_AE the
lisatools galactic-foreground modulation table (modulation_unequal.dat: anisotropic galaxy, unequal-arm TDI-2, XYZ
covariance every 3.7 d) projected onto A, E and normalized so the yearly mean of m_A is 1. Over a year m_A, m_E run
0.35-1.7 and the foreground correlates A and E by up to 0.38; at 1-3 mHz the foreground is up to 27x the instrument
noise. The phase of the year is set by each injection's merger time (uniform over a year in pp.injection).

Per injection (the P-P injections of pp.py, intrinsics fixed at truth, 1-day chunks), one standard normal draw and
three maps:
  stat   - stationary noise, stationary PSD (the P-P setting; baseline);
  mod    - modulated noise, stationary PSD (what the localizer does on real data);
  oracle - modulated noise, the local diagonal PSD C_AA(f), C_EE(f) (A-E correlation still ignored).
Recorded per map: A90, A50, searched area, credible level of the truth (sky and distance), and TV(mod, stat).

Usage:
  python foreground.py run I            # -> results/foreground/ev_XXXXX.npz
  python foreground.py collect          # -> results/foreground_table.txt
"""
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "foreground"
NSIDE = 64


def modulation():
    """(t [s, 0 = table start], m_A, m_E, c_AE) over one year, in units of the year-averaged A foreground."""
    from bbhx.utils.constants import YRSID_SI
    from lisatools.sensitivity import packaged_galfor_modulation_path
    t = np.loadtxt(packaged_galfor_modulation_path("modulation_unequal.dat"))
    tt = t[:, 0] - t[0, 0]
    XX, YY, ZZ, XY, XZ, YZ = t[:, 1:].T
    mA = (XX + ZZ - 2 * XZ) / 2                              # C_AA / S_gal,XX; stationary isotropic: 1.5
    mE = (XX + 4 * YY + ZZ - 4 * XY - 4 * YZ + 2 * XZ) / 6
    cAE = (ZZ - XX - 2 * YZ + 2 * XY) / np.sqrt(12)
    yr = tt < YRSID_SI
    norm = mA[yr].mean()
    return tt[yr], mA[yr] / norm, mE[yr] / norm, cAE[yr] / norm


def modulated_noise(ev, rng_seed):
    """Stationary and modulated noise (2, L) from the same standard normal draw, and the local diagonal PSD (2, L)."""
    from bbhx.utils.constants import YRSID_SI
    from lisatools.sensitivity import A1TDISens, E1TDISens
    tt, mA, mE, cAE = modulation()
    tf = ev.tmpl.tf
    ph = np.mod(tf, YRSID_SI)
    m = [np.interp(ph, tt, y, period=YRSID_SI) for y in (mA, mE, cAE)]
    inst = np.stack([A1TDISens.get_Sn(ev.f, model="sangria"), E1TDISens.get_Sn(ev.f, model="sangria")])
    gal = np.maximum(ev.S - inst, 0.0)
    gA = gal[0]                                             # A and E foregrounds agree (equal arms)
    Caa, Cee, Cae = inst[0] + gA * m[0], inst[1] + gA * m[1], gA * m[2]
    rng = np.random.default_rng(rng_seed)
    n = rng.standard_normal((2, len(ev.f))) + 1j * rng.standard_normal((2, len(ev.f)))
    k = 1.0 / (4 * ev.df)
    stat = np.sqrt(ev.S * k) * n
    l11 = np.sqrt(Caa * k)                                  # Cholesky of the 2x2 covariance per bin
    l21 = Cae * k / l11
    l22 = np.sqrt(np.maximum(Cee * k - l21 ** 2, 0.0))
    mod = np.stack([l11 * n[0], l21 * n[0] + l22 * n[1]])
    return stat, mod, np.stack([Caa, Cee]), np.stack(m)


def with_data(ev, d, S=None):
    """Copy of event ev with data d and (optionally) PSD S; the template and weights follow."""
    import localizer as L
    e = copy.copy(ev)
    if S is not None:
        e.S = S
        e.W = 4 * ev.df / S
    e.d = d
    e.wd = e.W * np.conj(d)
    e.tmpl = L.Template(e, ev.truth)
    return e


def run_one(i):
    import localizer as L
    import pp
    L.RHO_MIN = pp.SNR_MIN
    t0 = time.time()
    ip, lead, src, snr, noise_seed = pp.injection(i)
    ev = L.Event(pp._MODEL, src, lead=lead * L.DAY, target_snr=snr)
    s = ev.truth
    stat, mod, S_loc, m = modulated_noise(ev, noise_seed)
    dtab = L.DistanceTable()
    out = dict(i=i, point=ip, snr=snr, lam=s.lam, beta=s.beta, dist=s.dist, t_ref=s.t_ref,
               m_A_med=float(np.median(m[0][ev.tmpl.w_snr > 0])),
               snr_oracle=float(np.sqrt((4 * ev.df / S_loc * np.abs(ev.h) ** 2).sum())))
    maps = {}
    for name, e in [("stat", with_data(ev, ev.h + stat)), ("mod", with_data(ev, ev.h + mod)),
                    ("oracle", with_data(ev, ev.h + mod, S_loc))]:
        t = time.time()
        dd = L.delta_grid(e, center=e.tau_bar(s.lam, s.beta)[0])
        ch = L.Chunks(e, L.DAY)
        fn = lambda la, be, ch=ch, dd=dd: L.chunk_terms(ch, la, be, dd)
        u, _, p = L.adaptive_map(lambda la, be: L.marginalize(*fn(la, be), dtab))
        st = L.moc_stats(u, p, s.lam, s.beta)
        dm = L.distance_map(fn, u, p, dtab, s.dist)
        for k in ("a90", "a50", "searched", "p_cum_true"):
            out[f"{name}_{k}"] = st[k]
        out[f"{name}_dist_p_cum_true"] = dm["dist_p_cum_true"]
        out[f"{name}_dist_post_mean"] = dm["dist_post_mean"]
        out[f"{name}_time"] = time.time() - t
        maps[name] = L.flatten(u, p, NSIDE)
    out["tv_mod_stat"] = 0.5 * np.abs(maps["mod"] - maps["stat"]).sum()
    out["tv_oracle_stat"] = 0.5 * np.abs(maps["oracle"] - maps["stat"]).sum()
    out["total_time"] = time.time() - t0
    np.savez_compressed(OUT / f"ev_{i:05d}.npz", **out)
    print(f"inj {i} (point {ip}, SNR {snr:.1f}, oracle SNR {out['snr_oracle']:.1f}, m_A {out['m_A_med']:.2f}): "
          f"A90 stat/mod/oracle {out['stat_a90']:.0f}/{out['mod_a90']:.0f}/{out['oracle_a90']:.0f}, level "
          f"{out['stat_p_cum_true']:.2f}/{out['mod_p_cum_true']:.2f}/{out['oracle_p_cum_true']:.2f}, "
          f"TV(mod, stat) {out['tv_mod_stat']:.3f}, {out['total_time']:.0f} s", flush=True)


def collect():
    from scipy.stats import kstest
    import pp
    rows = [np.load(f) for f in sorted(OUT.glob("ev_*.npz"))]
    d = {k: np.array([r[k] for r in rows]) for k in rows[0].files}
    lines = [f"Foreground-modulation check: {len(rows)} injections (intrinsics at truth). Per map: KS p of the sky / "
             "distance credible level, fraction of truths inside the 90% region; median A90 ratio to stat; median "
             "TV to stat.", ""]
    for ip, pt in [(None, "all")] + list(enumerate(pp.POINTS)):
        m = np.ones(len(rows), bool) if ip is None else d["point"] == ip
        if m.sum() < 5:
            continue
        cells = []
        for n in ("stat", "mod", "oracle"):
            c, cd = d[f"{n}_p_cum_true"][m], d[f"{n}_dist_p_cum_true"][m]
            cell = (f"{n}: KS {kstest(c, 'uniform').pvalue:.2f}/{kstest(cd, 'uniform').pvalue:.2f}, "
                    f"in90 {(c < 0.9).mean():.2f}")
            if n != "stat":
                cell += (f", A90/stat {np.median(d[f'{n}_a90'][m] / d['stat_a90'][m]):.2f}, "
                         f"TV {np.median(d[f'tv_{n}_stat'][m]):.3f}")
            cells.append(cell)
        lines.append(f"{str(pt):>16} n={m.sum():4d} | " + " | ".join(cells))
    (RES / "foreground_table.txt").write_text("\n".join(lines) + "\n")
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
