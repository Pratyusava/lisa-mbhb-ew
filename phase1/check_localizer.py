"""Self-checks of localizer.py on one event (M_det = 1e6, q = 0.5, 7 d before merger, SNR 33, noise).

1. The two-amplitude basis reproduces BBHx's full signal (expect ~1e-12).
2. Chunked vs exact likelihood terms B, M at four skies: error falls as W^2 (0.5, 1, 2 d chunks).
3. Quadrature convergence of the marginalized map, 16/32/64 vs 128 nodes (nside 16).
Usage: python check_localizer.py   (about 1 min)
"""
import healpy as hp
import numpy as np
from bbhx.utils.constants import YRSID_SI

import localizer as L


def main():
    M, q = 1e6, 0.5
    s = L.Source(m1=M / (1 + q), m2=M * q / (1 + q), chi1=0.0, chi2=0.0, dist=6.79 * L.GPC, phi=0.7, inc=1.0,
                 lam=2.0, beta=0.5, psi=0.4, t_ref=1.5 * YRSID_SI)
    model = L.Model()
    ev = L.Event(model, s, lead=7 * L.DAY, noise_seed=7)
    print(f"event: {len(ev.f)} bins, {ev.f[0] * 1e3:.3f}-{ev.f[-1] * 1e3:.3f} mHz, SNR {ev.snr():.1f}")

    F, phiR = model.transfer(ev.f, ev.tf, np.array([s.lam]), np.array([s.beta]))
    G = np.conj(F[:, :, 0]) * np.exp(-1j * phiR[0]) * ev.h0
    h = np.einsum("j,jcf->cf", L.basis_amplitudes(s), G)
    print(f"1. basis reconstruction: rel. error {np.linalg.norm(h - ev.h) / np.linalg.norm(ev.h):.1e}")

    dd = L.delta_grid(ev, center=ev.tau_bar(s.lam, s.beta)[0])
    lam, beta = np.array([s.lam, 0.3, 4.0, 5.5]), np.array([s.beta, -0.8, 1.1, 0.0])
    Be, Me = L.exact_terms(ev, lam, beta, dd)
    for W in (0.5, 1.0, 2.0):
        Bc, Mc = L.chunk_terms(L.Chunks(ev, W * L.DAY), lam, beta, dd)
        print(f"2. {W:g}-day chunks: max rel. error M {np.abs(Mc - Me).max() / np.abs(Me).max():.1e}, "
              f"B {np.abs(Bc - Be).max() / np.abs(Be).max():.1e}")

    nside = 16
    lam, beta = L.sky_grid(nside)
    B, Mm = L.exact_terms(ev, lam, beta, dd)
    dtab = L.DistanceTable()
    ref = L.normalize(L.marginalize(B, Mm, dtab, 128, 128))
    for n in (16, 32, 64):
        p = L.normalize(L.marginalize(B, Mm, dtab, n, n))
        print(f"3. {n}x{n} nodes: sum|p - p(128)| = {np.abs(p - ref).sum():.1e}, "
              f"A90 {L.area_stats(p, hp.nside2pixarea(nside, True), 0)['a90']:.0f} deg^2")


if __name__ == "__main__":
    main()
