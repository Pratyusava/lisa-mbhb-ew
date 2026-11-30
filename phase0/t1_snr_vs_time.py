"""Test 1: optimal SNR accumulated up to t_c - dt, per (l, m) mode, on a detector-frame mass grid.

Signal: PhenomHM (six modes) through BBHx's full frequency-domain TDI-1 response, A and E channels,
equal-arm orbits. Noise: lisatools 'sangria' A1/E1 PSDs plus the fitted galactic foreground at
Tobs = T_DATA. No noise realization: SNR^2 = 4 sum_c int |h_c|^2 / S_c df.

Each mode is cut at its own t_lm(f) <= t_c - dt (BBHx per-mode t(f)); data start at t_c - T_DATA.
t_c is BBHx's t_ref (peak of the (2,2) amplitude). dt = 0 means the whole signal, merger-ringdown
included, since t(f) is not defined past the peak.

snr2[..., mode, ...] is each mode's own SNR^2; the (2,2) entry is what a (2,2)-only template recovers.
snr2_cross is the sum of the cross terms 2 Re(h_j|h_k), each pair kept while both modes are before the
cut (max(t_j, t_k) <= t_c - dt), so the coherent all-mode SNR^2 = sum(snr2) + snr2_cross.

Output: results/t1_snr.npz with snr2[config, mass, draw, mode, dt, cutoff] and
snr2_cross[config, mass, draw, dt, cutoff], all at D_REF. Runtime about 6 min on an M3 Pro.
"""
import time
from pathlib import Path

import numpy as np
from astropy.cosmology import Planck18
from bbhx.utils.constants import YRSID_SI
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import A1TDISens, E1TDISens

OUT = Path(__file__).resolve().parent / "results" / "t1_snr.npz"

M_DET = np.logspace(5, np.log10(6e7), 16)                 # detector-frame total mass [Msun]
CONFIGS = [dict(q=0.5, chi=0.0), dict(q=0.2, chi=0.0), dict(q=0.5, chi=0.5)]  # q = m2/m1, chi1z = chi2z
N_DRAW = 200                                               # sky/orientation/merger-time draws per mass
BATCH = 50                                                 # binaries per BBHx call
Z_REF = 1.0
D_REF = Planck18.luminosity_distance(Z_REF).to("m").value
T_DATA = 1.0 * YRSID_SI                                    # data span before merger [s]
CUTOFFS = np.array([1e-4, 3e-5])                           # low-frequency cutoffs [Hz]
DT = np.concatenate([[0.0], np.logspace(np.log10(3600.0), np.log10(T_DATA), 160)])  # lead times [s]
FREQS = np.logspace(-5, 0, 10000)                          # matches a 2e5-point grid to 4 digits
MODES = [(2, 2), (3, 3), (4, 4), (2, 1), (3, 2), (4, 3)]
PAIRS = [(j, k) for j in range(len(MODES)) for k in range(j + 1, len(MODES))]
SEED = 20261130


def psd_AE(f, foreground=True):
    """A and E PSDs, shape (2, len(f)): sangria instrument noise, plus the galactic foreground at T_DATA."""
    kw = dict(stochastic_params=(T_DATA,)) if foreground else {}
    return np.stack([A1TDISens.get_Sn(f, model="sangria", **kw), E1TDISens.get_Sn(f, model="sangria", **kw)])


def draws(rng, n):
    """Isotropic sky and orientation; merger time spread over a year of LISA's orbit."""
    return dict(
        lam=rng.uniform(0, 2 * np.pi, n),
        beta=np.arcsin(rng.uniform(-1, 1, n)),
        inc=np.arccos(rng.uniform(-1, 1, n)),
        psi=rng.uniform(0, np.pi, n),
        phi=rng.uniform(0, 2 * np.pi, n),
        t_ref=rng.uniform(1.2, 2.2, n) * YRSID_SI,  # on the orbit's time axis; leaves T_DATA before it
    )


def trapz_weights(x):
    w = np.zeros_like(x)
    w[1:] += 0.5 * np.diff(x)
    w[:-1] += 0.5 * np.diff(x)
    return w


def cum_at(times, dens):
    """For each row: sum of dens over the frequencies with times <= -dt, for every dt in DT."""
    order = np.argsort(times, axis=-1)
    ts = np.take_along_axis(times, order, -1)
    cs = np.cumsum(np.take_along_axis(dens, order, -1), -1)
    out = np.zeros((times.shape[0], len(DT)))
    for r in range(times.shape[0]):
        idx = np.searchsorted(ts[r], -DT, side="right")
        out[r] = np.where(idx > 0, cs[r, np.maximum(idx - 1, 0)], 0.0)
    out[:, DT == 0] = cs[:, -1:]
    return out


def batch_snr2(h, t_rel, sqrt_wS):
    """Per-mode SNR^2 (n, modes, dt, cutoff) and summed cross terms (n, dt, cutoff) for one batch.

    h: (n, 3, modes, F) TDI waveforms; t_rel: (n, modes, F) per-mode t(f) - t_c; sqrt_wS: (2, F).
    """
    n, F = h.shape[0], h.shape[-1]
    G = h[:, :2] * sqrt_wS[None, :, None, :]                     # whitened A, E
    P = (np.abs(G) ** 2).sum(1)                                  # (n, modes, F)
    X = np.stack([2 * (G[:, :, j] * G[:, :, k].conj()).real.sum(1) for j, k in PAIRS], 1)
    t_pair = np.stack([np.maximum(t_rel[:, j], t_rel[:, k]) for j, k in PAIRS], 1)
    t_first = np.stack([np.minimum(t_rel[:, j], t_rel[:, k]) for j, k in PAIRS], 1)
    s2 = np.zeros((n, len(MODES), len(DT), len(CUTOFFS)))
    x2 = np.zeros((n, len(DT), len(CUTOFFS)))
    for c, fc in enumerate(CUTOFFS):
        band = FREQS >= fc
        Pc = np.where(band & (t_rel >= -T_DATA), P, 0.0)
        Xc = np.where(band & (t_first >= -T_DATA), X, 0.0)
        s2[..., c] = cum_at(t_rel.reshape(-1, F), Pc.reshape(-1, F)).reshape(n, len(MODES), -1)
        x2[..., c] = cum_at(t_pair.reshape(-1, F), Xc.reshape(-1, F)).reshape(n, len(PAIRS), -1).sum(1)
    return s2, x2


def main():
    ext = draws(np.random.default_rng(SEED), N_DRAW)
    wf = BBHWaveformFD(response_kwargs=dict(TDItag="AET", orbits=EqualArmlengthOrbits()))
    sqrt_wS = np.sqrt(4.0 * trapz_weights(FREQS) / psd_AE(FREQS))

    snr2 = np.zeros((len(CONFIGS), len(M_DET), N_DRAW, len(MODES), len(DT), len(CUTOFFS)), np.float32)
    snr2_cross = np.zeros((len(CONFIGS), len(M_DET), N_DRAW, len(DT), len(CUTOFFS)), np.float32)
    t0 = time.time()
    for ci, cfg in enumerate(CONFIGS):
        for mi, M in enumerate(M_DET):
            m1, m2 = M / (1 + cfg["q"]), M * cfg["q"] / (1 + cfg["q"])
            for b0 in range(0, N_DRAW, BATCH):
                sl = slice(b0, b0 + BATCH)
                one = np.ones(len(ext["lam"][sl]))
                h = wf(m1 * one, m2 * one, cfg["chi"] * one, cfg["chi"] * one, D_REF * one,
                       ext["phi"][sl], 0.0, ext["inc"][sl], ext["lam"][sl], ext["beta"][sl],
                       ext["psi"][sl], ext["t_ref"][sl], t_obs_start=0.0, t_obs_end=4.9,
                       freqs=FREQS, modes=MODES, direct=True, compress=False)
                t_rel = wf.out_buffer_final[2] - ext["t_ref"][sl, None, None]
                snr2[ci, mi, sl], snr2_cross[ci, mi, sl] = batch_snr2(h, t_rel, sqrt_wS)
            full = np.sqrt(snr2[ci, mi, :, :, 0, 0].sum(-1) + snr2_cross[ci, mi, :, 0, 0])
            print(f"q={cfg['q']} chi={cfg['chi']} M_det {M:9.3e}: median SNR all modes {np.median(full):7.1f}, "
                  f"(2,2) {np.median(np.sqrt(snr2[ci, mi, :, 0, 0, 0])):7.1f}  [{time.time() - t0:4.0f} s]",
                  flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT, snr2=snr2, snr2_cross=snr2_cross, M_det=M_DET, dt=DT, cutoffs=CUTOFFS, modes=np.array(MODES),
        configs=np.array([[c["q"], c["chi"]] for c in CONFIGS]), z_ref=Z_REF, d_ref=D_REF, t_data=T_DATA,
        seed=SEED, **ext)
    print("saved", OUT)


if __name__ == "__main__":
    main()
