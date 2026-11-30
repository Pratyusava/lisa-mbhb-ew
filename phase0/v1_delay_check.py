"""Validation V1: the orbital delay in BBHx's FD response, against lisatools' time-domain response.

Signal: one face-on (2,2) inspiral, M = 5e3 Msun (light, so 38 to 3 days before merger spans 4.7-12 mHz,
where the LISA-SSB delay phase swings by 10-30 rad), four sky positions, equal-arm orbits, TDI-1 A channel.
  Reference: h+ + i hx from BBHx's amplitude and phase (inverse FFT of the SPA mode) through lisatools
    pyResponseTDI, which projects onto the links with the exact light-travel delays, then forms TDI-1.
  BBHx: transfer functions T(f) at t(f), waveform conj(T A exp(i Psi)) exp(-i c phiR), where
    phiR = 2 pi f k.p0(t(f)) / c is the delay phase BBHx adds to the waveform phase.
    c = 1 is BBHx as shipped. With the fix (Pratyusava/BBHx ecaf8fc) T carries no delay, so c = 1 applies
    it once; c = 2 reproduces unpatched BBHx (delay twice); c = 0 has no delay.
Compared as analytic signals in the time domain inside the window: match maximized over a time shift up to
600 s, over the handedness pairing (h+ + i hx or its conjugate, inc = 0 or pi), scanned in c.

Needs the fixed BBHx. Writes results/v1_delay_check.txt.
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
    z = to_time(taper * amp * np.exp(-1j * psi0), fpos, n) * n   # SSB h+ + i hx (one handedness); Psi' = 2 pi t(f)
    f_win = fpos[band & (tf >= W0) & (tf <= W1)]
    lat = pyResponseTDI(1.0 / DT, n, order=25, tdi="1st generation", orbits=orbits, tdi_chan="AET")

    lines = [f"V1: BBHx FD response vs lisatools pyResponseTDI, TDI-1 A, equal-arm orbits; M = {M1 + M2:g} Msun "
             f"face-on, window {(W0 - T_REF) / DAY:g} to {(W1 - T_REF) / DAY:g} d ({f_win.min() * 1e3:.1f}-"
             f"{f_win.max() * 1e3:.1f} mHz).",
             f"Match maximized over a time shift (|lag| <= {MAX_LAG:g} s) and handedness pairing. c = 1: BBHx as "
             "shipped (fixed: delay once); c = 2: unpatched BBHx (delay twice); c = 0: no delay.", ""]
    for si, (lam, beta, psi, phi) in enumerate(SKIES):
        best = None
        for pol, h_in in (("h+ + i hx", z), ("h+ - i hx", np.conj(z))):
            lat.get_projections(h_in, lam, beta, t0=T0, t_buffer=2 * DAY)
            za = analytic(np.asarray(lat.get_tdi_delays()[0]))
            for inc in (0.0, np.pi):
                resp(fpos[band], inc, lam, beta, psi, phi, band.sum(), modes=[(2, 2)],
                     phase=psi0[band][None, None].copy(), tf=tf[band][None, None].copy(), adjust_phase=False,
                     direct=True)
                base = np.conj(resp.transferL1[0, 0] * amp[band] * np.exp(1j * psi0[band])) * taper[band]
                phi_r = resp.phase[0, 0] - psi0[band]
                res = []
                for c in CS:
                    H = np.zeros(len(fpos), complex)
                    H[band] = base * np.exp(-1j * c * phi_r)
                    res.append(best_match(to_time(H, fpos, n), za, win))
                m, lag = np.array(res).T
                if best is None or m.max() > best[0].max():
                    best = (m, lag, pol, inc)
        m, lag, pol, inc = best
        at = lambda c: int(np.flatnonzero(CS == c)[0])
        ib = m.argmax()
        lines.append(f"sky {si} (lam {lam:.1f}, beta {beta:+.1f}; {pol}, inc {inc:.2f}): best c = {CS[ib]:+.1f} "
                     f"(match {m[ib]:.5f}) | c=1 shipped: {m[at(1)]:.5f}, lag {lag[at(1)]:+.0f} s | "
                     f"c=2 unpatched: {m[at(2)]:.5f} | c=0 no delay: {m[at(0)]:.5f}")
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
