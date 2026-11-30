"""Test D: Fisher matrices for sky-intrinsic correlations, growing windows ending dt before merger.

Do the sky maps need the intrinsics marginalized (a template cloud), or can the localizer fix them at the
trigger template? Compare the sky area with (log Mc, q, chi1, chi2) marginalized to the area with them fixed;
merger time, phase, distance, inclination and polarization are marginalized in both (the localizer does so).

Signal: PhenomHM (2,2) through BBHx's FD response (fixed BBHx, see v1_delay_check.py), A and E, equal-arm
orbits, TDI-1. Noise: sangria A1/E1 plus galactic foreground (as in Test 1). Data: t(f) in
[t_c - T_DATA, t_c - dt] on the fiducial t(f) (dt = 0: whole signal), f >= cutoff.
Parameters: log Mc, q, chi1, chi2 (aligned, equal at fiducial 0), t_c (BBHx t_ref), phi, log D, cos(inc),
psi, lambda, sin(beta). Central finite differences on fixed frequencies (log D analytic); dividing the steps
by 3 changes the sky areas by < 0.4%.
Fisher matrices are saved without priors at D_REF (z = 1); priors and inversion are in t3_analysis.py.

Output: results/t3_fisher.npz with fisher[mass, draw, lead, cutoff, 11, 11] and snr2. About 4 min on an M3 Pro.
"""
import time
from pathlib import Path

import numpy as np
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits

from t1_snr_vs_time import CUTOFFS, D_REF, SEED, T_DATA, draws, psd_AE, trapz_weights

OUT = Path(__file__).resolve().parent / "results" / "t3_fisher.npz"
DAY = 86400.0

M_DET = np.array([2e5, 5e5, 1e6, 2e6, 5e6, 1e7])           # detector-frame total mass [Msun]
Q, CHI = 0.5, 0.0
N_DRAW, BATCH = 200, 25
LEADS = np.array([0.0, 1.0, 3.0, 7.0, 14.0, 30.0]) * DAY   # window ends dt before t_c; starts T_DATA before
FREQS = np.logspace(-5, 0, 15000)
PARAMS = ["lnMc", "q", "chi1", "chi2", "tc", "phi", "lnD", "cosi", "psi", "lam", "sinb"]
STEPS = np.array([1e-7, 1e-5, 1e-4, 1e-4, 0.1, 1e-4, 0.0, 1e-5, 1e-4, 1e-6, 1e-6])   # lnD: analytic
SKY = (PARAMS.index("lam"), PARAMS.index("sinb"))
INTRINSIC = tuple(PARAMS.index(p) for p in ("lnMc", "q", "chi1", "chi2"))


def masses(lnMc, q):
    """(m1, m2) from log chirp mass and q = m2/m1 <= 1."""
    M = np.exp(lnMc) * (1 + q) ** 1.2 / q ** 0.6
    return M / (1 + q), M * q / (1 + q)


def waveform(wf, th):
    """A, E (2,2) waveforms (2, n, F) for parameter rows th (n, 11)."""
    m1, m2 = masses(th[:, 0], th[:, 1])
    h = wf(m1, m2, th[:, 2], th[:, 3], np.exp(th[:, 6]), th[:, 5], 0.0, np.arccos(th[:, 7]), th[:, 9],
           np.arcsin(th[:, 10]), th[:, 8], th[:, 4], t_obs_start=0.0, t_obs_end=4.9, freqs=FREQS, modes=[(2, 2)],
           direct=True, compress=False)
    return h[:, :2, 0].transpose(1, 0, 2)


def fiducial(e, M):
    """Parameter rows (n, 11) for draws e at detector-frame total mass M, q = Q, spins CHI, distance D_REF."""
    m1, m2 = M / (1 + Q), M * Q / (1 + Q)
    mc = (m1 * m2) ** 0.6 / M ** 0.2
    n = len(e["lam"])
    return np.stack([np.full(n, np.log(mc)), np.full(n, Q), np.full(n, CHI), np.full(n, CHI), e["t_ref"],
                     e["phi"], np.full(n, np.log(D_REF)), np.cos(e["inc"]), e["psi"], e["lam"],
                     np.sin(e["beta"])], 1)


def derivatives(wf, th, steps=STEPS):
    """h (2, n, F), dh/dtheta (11, 2, n, F) by central differences, and t(f) - t_c (n, F) at th."""
    h0 = waveform(wf, th)
    t_rel = wf.out_buffer_final[2, :, 0] - th[:, 4:5]
    dh = np.empty((len(PARAMS),) + h0.shape, complex)
    for i, s in enumerate(steps):
        if PARAMS[i] == "lnD":
            dh[i] = -h0
            continue
        tp, tm = th.copy(), th.copy()
        tp[:, i] += s
        tm[:, i] -= s
        dh[i] = (waveform(wf, tp) - waveform(wf, tm)) / (2 * s)
    return h0, dh, t_rel


def fisher(h0, dh, t_rel, w):
    """Fisher (n, lead, cutoff, 11, 11) and SNR^2 (n, lead, cutoff) over the growing windows."""
    n = h0.shape[1]
    F = np.zeros((n, len(LEADS), len(CUTOFFS), len(PARAMS), len(PARAMS)))
    s2 = np.zeros((n, len(LEADS), len(CUTOFFS)))
    for li, dt in enumerate(LEADS):
        for ci, fc in enumerate(CUTOFFS):
            m = (t_rel >= -T_DATA) & ((t_rel <= -dt) | (dt == 0)) & (FREQS >= fc)        # (n, F)
            sw = np.sqrt(w[:, None, :] * m[None])                                        # (2, n, F)
            X = dh * sw[None]                                                            # (11, 2, n, F)
            X = np.concatenate([X.real, X.imag], 1).transpose(2, 0, 1, 3).reshape(n, len(PARAMS), -1)
            F[:, li, ci] = X @ X.transpose(0, 2, 1)
            s2[:, li, ci] = (np.abs(h0) ** 2 * sw ** 2).sum((0, 2))
    return F, s2


def sky_area90(F, fixed=(), prior_sigma=None):
    """90% sky area [deg^2] from Fisher matrices F (..., 11, 11), parameters in `fixed` held fixed.

    prior_sigma: optional {param name: Gaussian prior sigma}, added as 1/sigma^2. Inverted after scaling to
    unit diagonal. Area = 2 pi ln(10) sqrt(det Cov(lam, sin beta)).
    """
    F = F.copy()
    for name, sig in (prior_sigma or {}).items():
        i = PARAMS.index(name)
        F[..., i, i] += 1.0 / sig ** 2
    keep = [i for i in range(len(PARAMS)) if i not in fixed]
    Fk = F[..., keep, :][..., :, keep]
    d = np.sqrt(np.abs(np.diagonal(Fk, axis1=-2, axis2=-1)))
    ok = (d > 0).all(-1)                                         # windows with no signal: NaN
    d = np.where(d > 0, d, 1.0)
    Fn = np.where(ok[..., None, None], Fk / (d[..., :, None] * d[..., None, :]), np.eye(len(keep)))
    C = np.linalg.inv(Fn) / (d[..., :, None] * d[..., None, :])
    a, b = keep.index(SKY[0]), keep.index(SKY[1])
    det = C[..., a, a] * C[..., b, b] - C[..., a, b] ** 2
    return np.where(ok, 2 * np.pi * np.log(10) * np.sqrt(np.abs(det)) * (180 / np.pi) ** 2, np.nan)


def main():
    ext = draws(np.random.default_rng(SEED), N_DRAW)
    wf = BBHWaveformFD(response_kwargs=dict(TDItag="AET", orbits=EqualArmlengthOrbits()))
    w = 4.0 * trapz_weights(FREQS) / psd_AE(FREQS)
    F = np.zeros((len(M_DET), N_DRAW, len(LEADS), len(CUTOFFS), len(PARAMS), len(PARAMS)))
    snr2 = np.zeros((len(M_DET), N_DRAW, len(LEADS), len(CUTOFFS)))
    t0 = time.time()
    for mi, M in enumerate(M_DET):
        for b0 in range(0, N_DRAW, BATCH):
            sl = slice(b0, b0 + BATCH)
            th = fiducial({k: v[sl] for k, v in ext.items()}, M)
            F[mi, sl], snr2[mi, sl] = fisher(*derivatives(wf, th), w)
        print(f"M_det {M:8.2e}: median SNR at dt = 0/7/30 d (0.1 mHz): "
              + " / ".join(f"{np.median(np.sqrt(snr2[mi, :, li, 0])):.0f}" for li in (0, 3, 5))
              + f"  [{time.time() - t0:4.0f} s]", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, fisher=F, snr2=snr2, M_det=M_DET, leads=LEADS, cutoffs=CUTOFFS, params=PARAMS,
                        steps=STEPS, q=Q, chi=CHI, d_ref=D_REF, t_data=T_DATA, seed=SEED, **ext)
    print("saved", OUT)


if __name__ == "__main__":
    main()
