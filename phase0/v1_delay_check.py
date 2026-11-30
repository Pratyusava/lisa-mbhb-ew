"""Validation V1: BBHx's FD response against lisatools' time-domain response (pyResponseTDI).

Signal: one (2,2) inspiral, M = 5e3 Msun (light, so 38 to 3 days before merger spans 4.7-12 mHz, where the
LISA-SSB delay phase swings by 10-30 rad), equal-arm orbits, TDI-1 A and E.
  Reference: SSB-frame h+ - i hx = Y22 h22 + Y2-2 h2-2 (h2-2 = conj(h22)) from BBHx's amplitude and phase
    (inverse FFT of the SPA mode), rotated by psi, through pyResponseTDI (exact link projections with
    light-travel delays, then TDI-1).
  BBHx: BBHWaveformFD response at t(f): conj(T A exp(i (Psi + c phiR))) with phiR = 2 pi f k.p0(t(f)) / c the
    LISA-SSB delay phase; c = 1 is BBHx as shipped.
Matched as analytic signals in the time domain inside the window, maximized over a time shift (|lag| <= 600 s)
and a constant complex factor.
  Part 1, delay: face-on, four skies, scan c. c = 2 reproduces BBHx before the delay fix (delay twice).
  Part 2, conventions: inclined sources, scan the sign conventions of psi and phi between the two codes.

Needs BBHx with both fixes (Pratyusava/BBHx dev_mbhb): the delay applied once, and the arm unit vectors
(n1, n2, n3 along links 32, 13, 21; before, 12, 23, 31 permuted the channels: LAT X matched BBHx Y, etc.).
Writes results/v1_delay_check.txt.
"""
from pathlib import Path

import numpy as np
from bbhx.utils.constants import YRSID_SI
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits
from lisatools.response.directresponse import pyResponseTDI

OUT = Path(__file__).resolve().parent / "results" / "v1_delay_check.txt"
DAY = 86400.0
M1, M2 = 3333.0, 1667.0
T_REF = 1.5 * YRSID_SI
DT = 10.0
T0, T1 = T_REF - 45 * DAY, T_REF - 0.5 * DAY             # time-domain array
TAPER = 1.5 * DAY                                          # signal tapered in over [T0 + 2 d, T0 + 3.5 d], etc.
W0, W1 = T_REF - 38 * DAY, T_REF - 3.0 * DAY             # comparison window, clear of the tapers
SKIES = [(1.0, 0.3, 0.4, 0.0), (4.0, -0.9, 1.3, 0.7), (2.5, 1.2, 2.2, 2.0), (5.5, -0.2, 0.1, 4.0)]  # lam beta psi phi
CS = np.round(np.arange(-1.0, 3.001, 0.1), 2)
MAX_LAG = 600.0


def taper_window(x, x0, x1, w):
    """1 inside [x0 + w, x1 - w], sin^2 tapers to 0 at x0 and x1."""
    return np.sin(0.5 * np.pi * np.clip((x - x0) / w, 0, 1)) ** 2 * np.sin(0.5 * np.pi * np.clip((x1 - x) / w, 0, 1)) ** 2


def analytic(x):
    """Analytic signal (positive frequencies only) of a real series."""
    X = np.fft.fft(x)
    X[len(x) // 2 + 1:] = 0
    X[1:len(x) // 2] *= 2
    return np.fft.ifft(X)


def to_time(Hpos, fpos, n):
    """Positive-frequency spectrum on fpos -> complex series on samples t = T0 + j DT."""
    H = np.zeros(n, complex)
    H[1:len(fpos) + 1] = Hpos * np.exp(2j * np.pi * fpos * T0)
    return np.fft.ifft(H)


def best_match(zb, za, win):
    """max over |lag| <= MAX_LAG of |sum conj(zb(t)) za(t + lag)| / norms, both restricted to the window."""
    a, b = np.where(win, za, 0), np.where(win, zb, 0)
    cc = np.fft.ifft(np.conj(np.fft.fft(b)) * np.fft.fft(a))
    k = int(MAX_LAG / DT)
    lags = np.r_[cc[:k + 1], cc[-k:]]
    i = np.abs(lags).argmax()
    return np.abs(lags[i]) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real), (i if i <= k else i - 2 * k - 1) * DT


SOURCES = [(1.0, 0.3, 1.0, 0.4, 0.0), (4.0, -0.9, 2.2, 1.3, 0.7), (2.5, 1.2, 0.6, 2.2, 2.0),
           (5.5, -0.2, 1.8, 0.1, 4.0)]                                    # lam beta inc psi phi (Part 2)


def ylm2(inc, phi):
    """Spin -2 spherical harmonics Y_22, Y_2-2 at (inc, phi)."""
    c = np.sqrt(5 / (64 * np.pi))
    return c * (1 + np.cos(inc)) ** 2 * np.exp(2j * phi), c * (1 - np.cos(inc)) ** 2 * np.exp(-2j * phi)


def main():
    orbits = EqualArmlengthOrbits()
    wf = BBHWaveformFD(response_kwargs=dict(TDItag="AET", orbits=orbits))
    resp = wf.response_gen
    n = int((T1 - T0) / DT)
    t = T0 + DT * np.arange(n)
    win = (t >= W0) & (t <= W1)
    fpos = np.fft.rfftfreq(n, DT)[1:]
    wf(M1, M2, 0.0, 0.0, 1e25, 0.0, 0.0, 0.0, 1.0, 0.3, 0.4, T_REF, t_obs_start=0.0, t_obs_end=4.9,
       freqs=fpos, modes=[(2, 2)], direct=True, compress=False)
    amp, psi0, tf = (x[0, 0].copy() for x in (wf.amp_phase_gen.amp, wf.amp_phase_gen.phase, wf.amp_phase_gen.tf))
    taper = taper_window(tf, T0 + 2 * DAY, T1 - 0.2 * DAY, TAPER)
    band = taper > 0
    h22 = np.conj(to_time(taper * amp * np.exp(-1j * psi0), fpos, n) * n)   # BBHx sign: Psi' = 2 pi t(f)
    f_win = fpos[band & (tf >= W0) & (tf <= W1)]
    lat = pyResponseTDI(1.0 / DT, n, order=25, tdi="1st generation", orbits=orbits, tdi_chan="AET")

    def lat_AE(lam, beta, inc, psi, phi, s_psi=1, s_phi=1):
        y22, y2m2 = ylm2(inc, s_phi * phi)
        h_in = np.exp(2j * s_psi * psi) * np.conj(y22 * h22 + y2m2 * np.conj(h22))   # h+ + i hx
        lat.get_projections(h_in, lam, beta, t0=T0, t_buffer=2 * DAY)
        return [analytic(np.asarray(x)) for x in lat.get_tdi_delays()[:2]]

    def bbhx_AE(lam, beta, inc, psi, phi, c=1.0):
        resp(fpos[band], inc, lam, beta, psi, phi, band.sum(), modes=[(2, 2)], phase=psi0[band][None, None].copy(),
             tf=tf[band][None, None].copy(), adjust_phase=False, direct=True)
        phi_r = resp.phase[0, 0] - psi0[band]
        out = []
        for T in (resp.transferL1, resp.transferL2):
            H = np.zeros(len(fpos), complex)
            H[band] = np.conj(T[0, 0] * amp[band] * np.exp(1j * (psi0[band] + c * phi_r))) * taper[band]
            out.append(to_time(H, fpos, n))
        return out

    lines = [f"V1: BBHx FD response vs lisatools pyResponseTDI, TDI-1, equal-arm orbits, M = {M1 + M2:g} Msun, "
             f"window {(W0 - T_REF) / DAY:g} to {(W1 - T_REF) / DAY:g} d ({f_win.min() * 1e3:.1f}-"
             f"{f_win.max() * 1e3:.1f} mHz). Match maximized over |lag| <= {MAX_LAG:g} s.", "",
             "Part 1, delay (face-on, A channel). c = 1: BBHx as shipped; c = 2: before the delay fix; c = 0: no delay."]
    for si, (lam, beta, psi, phi) in enumerate(SKIES):
        za = lat_AE(lam, beta, 0.0, psi, phi)[0]
        m, lag = np.array([best_match(bbhx_AE(lam, beta, 0.0, psi, phi, c)[0], za, win) for c in CS]).T
        at = lambda c: int(np.flatnonzero(CS == c)[0])
        lines.append(f"  sky {si} (lam {lam:.1f}, beta {beta:+.1f}): best c = {CS[m.argmax()]:+.1f} | c=1: 1 - match "
                     f"{1 - m[at(1)]:.1e}, lag {lag[at(1)]:+.0f} s | c=2: {m[at(2)]:.5f} | c=0: {m[at(0)]:.5f}")
    lines += ["", "Part 2, conventions (inclined): 1 - match for A, E with LAT input rotated by exp(2i s_psi psi), "
              "Y_lm at s_phi phi"]
    for si, (lam, beta, inc, psi, phi) in enumerate(SOURCES):
        zb = bbhx_AE(lam, beta, inc, psi, phi)
        res = {}
        for s_psi in (1, -1):
            for s_phi in (1, -1):
                za = lat_AE(lam, beta, inc, psi, phi, s_psi, s_phi)
                res[(s_psi, s_phi)] = [best_match(b, a, win) for a, b in zip(za, zb)]
        cells = " | ".join(f"s_psi {k[0]:+d} s_phi {k[1]:+d}: A {1 - v[0][0]:.1e} E {1 - v[1][0]:.1e}"
                           for k, v in res.items())
        lines.append(f"  src {si} (lam {lam:.1f}, beta {beta:+.1f}, inc {inc:.1f}, psi {psi:.1f}, phi {phi:.1f}): {cells}")
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
