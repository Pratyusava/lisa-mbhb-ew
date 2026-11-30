"""Test D': how much do higher modes shrink the sky maps? Fisher, as Test D, with all PhenomHM modes.

Same signal, noise, draws, masses and growing windows as Test D (t3_fisher.py), with the modes (2,2), (3,3),
(4,4), (2,1), (3,2), (4,3). Each mode enters the window through its own t(f) (t_lm(f) ~ t_22(2f/m)): inside
[t_c - T_DATA, t_c - dt] and f >= cutoff. The (2,2)-only Fisher comes from the same run (mode (2,2) alone), so
the ratio is exact for the approximant.

Usage: python t3p_fisher_hm.py [q]   (default q = 0.5, as Test D; odd modes grow as (1 - q) / (1 + q))
Output: results/t3p_fisher_hm_q<q>.npz with fisher_22, fisher_hm [mass, draw, lead, cutoff, 11, 11] and
snr2_22, snr2_hm. About 30 min on an M3 Pro.
"""
import sys
import time
from pathlib import Path

import numpy as np
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits

import t3_fisher as T
from t1_snr_vs_time import CUTOFFS, D_REF, SEED, T_DATA, draws, psd_AE, trapz_weights

MODES = [(2, 2), (3, 3), (4, 4), (2, 1), (3, 2), (4, 3)]
BATCH = 5                                                  # per-mode derivatives: (11, 2, 6, BATCH, F) complex


def waveform_modes(wf, th):
    """Per-mode A, E (2, modes, n, F) and t(f) - t_c (modes, n, F) for parameter rows th (n, 11)."""
    m1, m2 = T.masses(th[:, 0], th[:, 1])
    h = wf(m1, m2, th[:, 2], th[:, 3], np.exp(th[:, 6]), th[:, 5], 0.0, np.arccos(th[:, 7]), th[:, 9],
           np.arcsin(th[:, 10]), th[:, 8], th[:, 4], t_obs_start=0.0, t_obs_end=4.9, freqs=T.FREQS, modes=MODES,
           direct=True, compress=False)
    return h[:, :2].transpose(1, 2, 0, 3), wf.out_buffer_final[2].transpose(1, 0, 2) - th[None, :, 4:5]


def derivatives_modes(wf, th):
    """h (2, modes, n, F), dh/dtheta (11, 2, modes, n, F) by central differences, t(f) - t_c at th."""
    h0, t_rel = waveform_modes(wf, th)
    dh = np.empty((len(T.PARAMS),) + h0.shape, complex)
    for i, s in enumerate(T.STEPS):
        if T.PARAMS[i] == "lnD":
            dh[i] = -h0
            continue
        tp, tm = th.copy(), th.copy()
        tp[:, i] += s
        tm[:, i] -= s
        dh[i] = (waveform_modes(wf, tp)[0] - waveform_modes(wf, tm)[0]) / (2 * s)
    return h0, dh, t_rel


def fisher_modes(h0, dh, t_rel, w):
    """Fisher and SNR^2 for (2,2) alone and all modes: each (n, lead, cutoff, 11, 11) / (n, lead, cutoff)."""
    n, P = h0.shape[2], len(T.PARAMS)
    F = {k: np.zeros((n, len(T.LEADS), len(CUTOFFS), P, P)) for k in ("22", "hm")}
    s2 = {k: np.zeros((n, len(T.LEADS), len(CUTOFFS))) for k in ("22", "hm")}
    for li, dt in enumerate(T.LEADS):
        for ci, fc in enumerate(CUTOFFS):
            m = (t_rel >= -T_DATA) & ((t_rel <= -dt) | (dt == 0)) & (T.FREQS >= fc)    # (modes, n, F)
            for k, sel in (("22", slice(0, 1)), ("hm", slice(None))):
                H = (h0[:, sel] * m[None, sel]).sum(1)                                  # (2, n, F)
                X = (dh[:, :, sel] * m[None, None, sel]).sum(2) * np.sqrt(w)[None, :, None, :]
                X = np.concatenate([X.real, X.imag], 1).transpose(2, 0, 1, 3).reshape(n, P, -1)
                F[k][:, li, ci] = X @ X.transpose(0, 2, 1)
                s2[k][:, li, ci] = (np.abs(H) ** 2 * w[:, None, :]).sum((0, 2))
    return F, s2


def main(q=T.Q):
    T.Q = q
    out = T.OUT.parent / f"t3p_fisher_hm_q{q:g}.npz"
    ext = draws(np.random.default_rng(SEED), T.N_DRAW)
    wf = BBHWaveformFD(response_kwargs=dict(TDItag="AET", orbits=EqualArmlengthOrbits()))
    w = 4.0 * trapz_weights(T.FREQS) / psd_AE(T.FREQS)
    shape = (len(T.M_DET), T.N_DRAW, len(T.LEADS), len(CUTOFFS))
    F = {k: np.zeros(shape + (len(T.PARAMS),) * 2) for k in ("22", "hm")}
    s2 = {k: np.zeros(shape) for k in ("22", "hm")}
    t0 = time.time()
    for mi, M in enumerate(T.M_DET):
        for b0 in range(0, T.N_DRAW, BATCH):
            sl = slice(b0, b0 + BATCH)
            Fb, sb = fisher_modes(*derivatives_modes(wf, T.fiducial({k: v[sl] for k, v in ext.items()}, M)), w)
            for k in F:
                F[k][mi, sl], s2[k][mi, sl] = Fb[k], sb[k]
        r = np.sqrt(s2["hm"][mi, :, :, 0] / s2["22"][mi, :, :, 0])
        print(f"M_det {M:8.2e}: median SNR_hm / SNR_22 at dt = 0/7/30 d (0.1 mHz): "
              + " / ".join(f"{np.nanmedian(r[:, li]):.3f}" for li in (0, 3, 5)) + f"  [{time.time() - t0:4.0f} s]",
              flush=True)
    np.savez_compressed(out, fisher_22=F["22"], fisher_hm=F["hm"], snr2_22=s2["22"], snr2_hm=s2["hm"],
                        M_det=T.M_DET, leads=T.LEADS, cutoffs=CUTOFFS, params=T.PARAMS, modes=MODES, steps=T.STEPS,
                        q=q, chi=T.CHI, d_ref=D_REF, t_data=T_DATA, seed=SEED, **ext)
    print("saved", out)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else T.Q)
