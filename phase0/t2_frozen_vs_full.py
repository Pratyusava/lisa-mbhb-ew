"""Test A: SNR kept by a template whose LISA response is frozen at one time, against the true
time-dependent response, as a function of window length W and lead time dt (independent).

Window: data with t(f) in [t_c - dt - W, t_c - dt]; dt = 0 also keeps the merger-ringdown past the peak.
Signal: PhenomHM (2,2) through BBHx's full FD response (A, E; equal-arm orbits, TDI-1), response at t(f).
Frozen template: the same amplitude and phase; BBHx transfer functions and LISA-SSB delay phase evaluated at
the window midpoint for every f.
Noise: lisatools sangria A1/E1 plus the galactic foreground (as in Test 1). No noise realization.
Needs BBHx with both FD-response fixes (Pratyusava/BBHx dev_mbhb, pinned in env.sh; see v1_delay_check.py).

Statistics per (mass, draw, dt, W, cutoff):
  frac_s1:   Stage 1, free complex amplitude per channel, maximized over a common time shift tau:
             max_tau sum_c |(g_c|h_c)(tau)|^2 / (g_c|g_c), divided by (h|h). Fraction of SNR^2 kept.
             (At fixed sky this equals the 4-amplitude D/iota/psi/phi fit: same span.)
  match_fix: chunk-model match, true amplitudes, no shift: Re sum_c (g_c|h_c) / sqrt((g|g)(h|h)).
  snr2_win:  (h|h) in the window at D_REF (z = 1), to mask windows with no signal.

Output: results/t2_frozen.npz. Runtime about 30 min on an M3 Pro.
"""
import time
from pathlib import Path

import numpy as np
from bbhx.utils.constants import AU_SI, C_SI, Omega0
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits

from t1_snr_vs_time import CUTOFFS, D_REF, SEED, draws, psd_AE, trapz_weights

OUT = Path(__file__).resolve().parent / "results" / "t2_frozen.npz"
DAY = 86400.0

M_DET = np.logspace(5, np.log10(3e7), 12)                  # detector-frame total mass [Msun]
Q, CHI = 0.5, 0.0
N_DRAW, BATCH = 200, 50
LEADS = np.array([0.0, 1.0, 3.0, 7.0, 14.0, 30.0]) * DAY   # dt: window end before t_c
WINDOWS = np.array([1.0, 3.0, 7.0, 14.0, 30.0]) * DAY      # W: window length
FREQS = np.logspace(-5, 0, 40000)                          # >= 40 points across a 1-day window at dt = 30 d
N_TAU_MAX = 401                                            # time-shift grid points, at most


def frozen_template(resp, f, amp, psi0, t_frz, ext_b):
    """A, E waveforms (2, n, L) with BBHx's response frozen at t_frz[n], on per-binary frequencies f (n, L).

    BBHx convention conj(T A exp(i (Psi + phaseRdelay))); amp and psi0 (phase before the response) on f.
    """
    n, L = f.shape
    resp(f.ravel(), ext_b["inc"], ext_b["lam"], ext_b["beta"], ext_b["psi"], ext_b["phi"], L, modes=[(2, 2)],
         phase=psi0[:, None].copy(), tf=np.repeat(t_frz, L).reshape(n, 1, L), adjust_phase=False, direct=True)
    psi = resp.phase[:, 0]
    return np.stack([np.conj(T[:, 0] * amp * np.exp(1j * psi)) for T in (resp.transferL1, resp.transferL2)])


def window_indices(inwin):
    """Per-row indices of the True entries, padded to a common length: (idx, valid), both (n, L)."""
    n, L = inwin.shape[0], max(inwin.sum(1).max(), 1)
    idx, valid = np.zeros((n, L), int), np.zeros((n, L), bool)
    for r in range(n):
        k = np.flatnonzero(inwin[r])
        idx[r, :len(k)], valid[r, :len(k)] = k, True
        idx[r, len(k):] = k[-1] if len(k) else 0
    return idx, valid


def overlaps(Wf, g, h, f, tau):
    """sum_f W conj(g) h exp(2 pi i f tau), per channel: (2, n) for tau (n,)."""
    ph = np.exp(2j * np.pi * f * tau[:, None])
    return (Wf * np.conj(g) * h * ph[None]).sum(-1)


def golden_max(obj, a, b, iters=30):
    """Vectorized golden-section maximization of obj on [a, b] (arrays): (best value, argmax)."""
    r = (np.sqrt(5) - 1) / 2
    c, e = b - r * (b - a), a + r * (b - a)
    fc, fe = obj(c), obj(e)
    for _ in range(iters):
        left = fc > fe
        a, b = np.where(left, a, c), np.where(left, e, b)
        x = np.where(left, b - r * (b - a), a + r * (b - a))
        fx = obj(x)
        c, e, fc, fe = np.where(left, x, e), np.where(left, c, x), np.where(left, fx, fe), np.where(left, fc, fx)
    return np.maximum(fc, fe), np.where(fc > fe, c, e)


def stage1(Wf, g, h, f, tau_max):
    """max over tau in [-tau_max, tau_max] of sum_c |(g_c|h_c)(tau)|^2 / (g_c|g_c), per binary: (value, tau).

    Grid with a step of 0.1 / (SNR-weighted frequency spread), then golden section around the best node.
    """
    gg = (Wf * np.abs(g) ** 2).sum(-1)                          # (2, n)
    obj = lambda tau: (np.abs(overlaps(Wf, g, h, f, tau)) ** 2 / np.where(gg > 0, gg, np.inf)).sum(0)
    w = Wf.sum(0)
    wsum = np.where(w.sum(-1) > 0, w.sum(-1), 1)
    fbar = (w * f).sum(-1) / wsum
    fsd = np.sqrt((w * (f - fbar[:, None]) ** 2).sum(-1) / wsum)
    step = min(tau_max / 20, 0.1 / max(fsd.max(), 1e-12))
    grid = np.linspace(-tau_max, tau_max, int(np.clip(2 * tau_max / step, 41, N_TAU_MAX)) | 1)
    vals = np.stack([obj(np.full(len(fbar), tau)) for tau in grid])  # (ngrid, n)
    node = grid[vals.argmax(0)]
    d = grid[1] - grid[0]
    best, tau = golden_max(obj, node - d, node + d)
    return np.maximum(best, vals.max(0)), tau


def main():
    ext = draws(np.random.default_rng(SEED), N_DRAW)
    wf = BBHWaveformFD(response_kwargs=dict(TDItag="AET", orbits=EqualArmlengthOrbits()))
    resp = wf.response_gen
    w_noise = 4.0 * trapz_weights(FREQS) / psd_AE(FREQS)       # (2, F)
    shape = (len(M_DET), N_DRAW, len(LEADS), len(WINDOWS), len(CUTOFFS))
    frac_s1, match_fix, snr2_win, tau_best = (np.full(shape, np.nan) for _ in range(4))
    m1, m2 = M_DET / (1 + Q), M_DET * Q / (1 + Q)

    t0 = time.time()
    for mi in range(len(M_DET)):
        for b0 in range(0, N_DRAW, BATCH):
            sl = slice(b0, b0 + BATCH)
            e = {k: v[sl] for k, v in ext.items()}
            n = len(e["lam"])
            one = np.ones(n)
            h_full = wf(m1[mi] * one, m2[mi] * one, CHI * one, CHI * one, D_REF * one, e["phi"], 0.0, e["inc"],
                        e["lam"], e["beta"], e["psi"], e["t_ref"], t_obs_start=0.0, t_obs_end=4.9, freqs=FREQS,
                        modes=[(2, 2)], direct=True, compress=False)[:, :2, 0].transpose(1, 0, 2)  # (2, n, F)
            amp, tf = wf.out_buffer_final[0, :, 0], wf.out_buffer_final[2, :, 0]
            psi0 = wf.amp_phase_gen.phase[:, 0].copy()          # before BBHx adds phaseRdelay
            t_rel = tf - e["t_ref"][:, None]

            for li, dt in enumerate(LEADS):
                for wi, W in enumerate(WINDOWS):
                    idx, valid = window_indices((t_rel >= -dt - W) & ((t_rel <= -dt) | (dt == 0)))
                    f = FREQS[idx]
                    g = frozen_template(resp, f, np.take_along_axis(amp, idx, 1), np.take_along_axis(psi0, idx, 1),
                                        e["t_ref"] - dt - W / 2, e)
                    h = np.take_along_axis(h_full, np.broadcast_to(idx, (2,) + idx.shape), 2)
                    tau_max = AU_SI / C_SI * Omega0 * W + 20.0  # max change of the SSB delay over the window
                    for ci, fcut in enumerate(CUTOFFS):
                        Wf = w_noise[:, idx] * (valid & (f >= fcut))[None]
                        hh = (Wf * np.abs(h) ** 2).sum((0, 2))
                        gg = (Wf * np.abs(g) ** 2).sum((0, 2))
                        ok = hh > 0
                        s1, tb = stage1(Wf, g, h, f, tau_max)
                        z0 = overlaps(Wf, g, h, f, np.zeros(n)).sum(0)
                        frac_s1[mi, sl, li, wi, ci] = np.where(ok, s1 / np.where(ok, hh, 1), np.nan)
                        match_fix[mi, sl, li, wi, ci] = np.where(ok, z0.real / np.sqrt(np.where(ok, hh * gg, 1)),
                                                                 np.nan)
                        snr2_win[mi, sl, li, wi, ci] = hh
                        tau_best[mi, sl, li, wi, ci] = tb
        med = np.nanmedian(frac_s1[mi, :, :, :, 0], 0)
        print(f"M_det {M_DET[mi]:9.3e}: median Stage-1 SNR^2 kept (0.1 mHz), dt=0: "
              + " ".join(f"W{W / DAY:.0f}d={v:.3f}" for W, v in zip(WINDOWS, med[0]))
              + f"  [{time.time() - t0:4.0f} s]", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, frac_s1=frac_s1, match_fix=match_fix, snr2_win=snr2_win, tau_best=tau_best,
                        M_det=M_DET, leads=LEADS, windows=WINDOWS, cutoffs=CUTOFFS, q=Q, chi=CHI, d_ref=D_REF,
                        seed=SEED, **ext)
    print("saved", OUT)


if __name__ == "__main__":
    main()
