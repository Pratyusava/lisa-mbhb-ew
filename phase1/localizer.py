"""Phase 1 localizer: chunked-response sky likelihood (BAYESTAR-style) and the exact-response reference.

Signal model, (2,2) only, A and E (BBHx FD TDI-1 response, equal-arm orbits). For one sky (lam, beta), BBHx's
transfer function is linear in two complex amplitudes (checked to ~1e-12, check_localizer.py):
    T_c(iota, psi, phi) = a1 F1_c + a2 F2_c,  F1 = T(iota=0, psi=phi=0),  F2 = T(iota=pi, psi=phi=0),
    a1 = ((1+cos i)/2)^2 exp(2i(phi-psi)),  a2 = ((1-cos i)/2)^2 exp(2i(phi+psi)).
BBHx's signal is conj(T A exp(i(Psi + phiR))), phiR = 2 pi f tau(t(f)) the LISA-SSB delay phase. Hence
    h_c(f) = sum_j beta_j G_jc(f),  G_jc = conj(F_jc) exp(-i phiR) h0,  h0 = A exp(-i Psi) at D0,
    beta = x exp(-2i phi) u(cos i, psi),  x = D0/D,  u = (((1+c)/2)^2 e^{2i psi}, ((1-c)/2)^2 e^{-2i psi}).
Likelihood with (d|h) = Re sum_j beta_j B_j and (h|h) = beta^H M beta:
    B_j = 4 df sum_{c,f} conj(d_c) G_jc / S_c,   M_ij = 4 df sum_{c,f} conj(G_ic) G_jc / S_c.
Marginalization (per pixel): phi analytic (Bessel I0; phi is a common phase), distance with p(D) ~ D^2 up to D_MAX
(and, if RHO_MIN > 0, only where the optimal SNR rho = sqrt(P) D0/D >= RHO_MIN: the prior of a P-P test selected on
optimal SNR) by a 2-D table, cos i (Gauss-Legendre) and psi (periodic trapezoid) by quadrature, arrival time on a grid.

Time: the template is shifted by delta (exp(-2 pi i f delta)); per pixel delta = delta_det - tau_bar(pixel), with
tau_bar the SNR-weighted LISA-SSB delay, so all pixels share one grid of detector-frame arrival times delta_det.

Exact reference: G_jc from BBHx at every frequency bin at t(f), per pixel.
Chunked: chunk k (template times in [t_k0, t_k1)) uses the response frozen at the chunk's SNR-weighted time t_k and
frequency f_k: F_jc(f, t(f)) ~ F_jc(f_k, t_k) (f/f_k)^2 and phiR ~ 2 pi f tau_k. Then
    B_j(delta_det) = sum_{c,k} conj(F_jck) z_ck(tau_k - tau_bar + delta_det),
    z_ck(x) = 4 df sum_{f in k} conj(d_c) (f/f_k)^2 h0 exp(-2 pi i f x) / S_c   (sky-independent),
    M_ij = sum_{c,k} F_ick conj(F_jck) s_ck,  s_ck = 4 df sum_{f in k} (f/f_k)^4 |h0|^2 / S_c.
z_ck is tabulated (demodulated by exp(2 pi i f_k x)) on a fine grid and interpolated per pixel.
"""
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from bbhx.utils.constants import YRSID_SI
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import A1TDISens, E1TDISens
from math import erfc as math_erfc

from numba import njit, prange
from scipy.special import i0e, roots_legendre

DAY = 86400.0
GPC = 3.0856775814913673e25                                # m
D0 = 1.0 * GPC                                             # reference distance of the basis templates
D_MAX = 100.0 * GPC                                        # distance prior p(D) ~ D^2 on (0, D_MAX]
RHO_MIN = 0.0                                              # optional prior cut: optimal SNR >= RHO_MIN (0 = none)
T_DATA = 1.0 * YRSID_SI                                    # data start T_DATA before merger; df = 1 / T_DATA
CACHE = Path(__file__).resolve().parent / "cache"
BATCH = 64                                                 # pixels per BBHx call in the exact reference
SKY_RHO_REF = 20.0                                         # sky_map: base grid resolves posteriors up to this SNR


def psd_AE(f):
    """A and E PSDs (2, len(f)): sangria instrument noise plus the galactic foreground at T_DATA (as Phase 0)."""
    kw = dict(stochastic_params=(T_DATA,))
    return np.stack([A1TDISens.get_Sn(f, model="sangria", **kw), E1TDISens.get_Sn(f, model="sangria", **kw)])


def sky_grid(nside):
    """(lam, beta) of the HEALPix pixel centres (RING order), ecliptic coordinates."""
    import healpy as hp
    theta, lam = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    return lam, 0.5 * np.pi - theta


@dataclass
class Source:
    m1: float                                              # detector-frame component masses [Msun]
    m2: float
    chi1: float
    chi2: float
    dist: float                                            # luminosity distance [m]
    phi: float
    inc: float
    lam: float
    beta: float
    psi: float
    t_ref: float                                           # merger time on the orbit's time axis [s]


class Model:
    """BBHx wrapper: sky-independent chirp h0, transfer functions, and the injected signal."""

    def __init__(self):
        self.wf = BBHWaveformFD(response_kwargs=dict(TDItag="AET", orbits=EqualArmlengthOrbits()))
        self.resp = self.wf.response_gen

    def _call(self, s, freqs, dist, phi, inc, lam, beta, psi):
        return self.wf(s.m1, s.m2, s.chi1, s.chi2, dist, phi, 0.0, inc, lam, beta, psi, s.t_ref,
                       t_obs_start=0.0, t_obs_end=4.9, freqs=freqs, modes=[(2, 2)], direct=True, compress=False)

    def chirp(self, s, freqs):
        """h0 = A exp(-i Psi) at D0 and t(f), both (len(freqs),)."""
        self._call(s, freqs, D0, 0.0, 0.0, s.lam, s.beta, 0.0)
        g = self.wf.amp_phase_gen
        return g.amp[0, 0] * np.exp(-1j * g.phase[0, 0]), g.tf[0, 0].copy()

    def signal(self, s, freqs):
        """Injected A, E (2, len(freqs)) with the full time-dependent response."""
        return np.asarray(self._call(s, freqs, s.dist, s.phi, s.inc, s.lam, s.beta, s.psi))[0, :2, 0]

    def transfer(self, f, tf, lam, beta):
        """Basis transfer functions F (2 basis, 2 channels, n, L) and delay phase phiR (n, L).

        f, tf: (L,) shared by all pixels or (n, L) per pixel; lam, beta: (n,).
        """
        n = len(lam)
        f2 = np.broadcast_to(f, (n, np.shape(f)[-1]))
        L = f2.shape[1]
        tf2 = np.broadcast_to(tf, (n, L))
        F, phiR = np.empty((2, 2, n, L), complex), None
        z = np.zeros(n)
        for j, inc in enumerate((0.0, np.pi)):
            self.resp(np.array(f2, dtype=float).ravel(), np.full(n, inc), np.array(lam, dtype=float),
                      np.array(beta, dtype=float), z, z, L, modes=[(2, 2)],
                      phase=np.zeros((n, 1, L)), tf=np.array(tf2, dtype=float).reshape(n, 1, L),
                      adjust_phase=False, direct=True)
            F[j, 0], F[j, 1] = self.resp.transferL1[:, 0], self.resp.transferL2[:, 0]
            phiR = self.resp.phase[:, 0].copy()
        return F, phiR


def basis_amplitudes(s):
    """beta_j of the true source (2,), relative to the D0 basis."""
    c = np.cos(s.inc)
    u = np.array([((1 + c) / 2) ** 2 * np.exp(2j * s.psi), ((1 - c) / 2) ** 2 * np.exp(-2j * s.psi)])
    return (D0 / s.dist) * np.exp(-2j * s.phi) * u


@dataclass
class Event:
    """Data (signal + optional Gaussian noise) on a uniform grid df = 1/T_DATA, for a window ending at t_end."""
    model: Model
    truth: Source
    lead: float                                            # data end at t_ref - lead [s]
    f_cut: float = 1e-4
    noise_seed: int | None = None
    target_snr: float | None = None                       # rescale the distance to this optimal SNR
    f: np.ndarray = field(init=False)

    def __post_init__(self):
        s = self.truth
        t_end, t_start = s.t_ref - self.lead, s.t_ref - T_DATA
        fl = np.logspace(np.log10(self.f_cut), -0.5, 4000)
        _, tl = self.model.chirp(s, fl)
        f_hi = fl[tl <= t_end].max() * 1.001
        df = 1.0 / T_DATA
        f = np.arange(np.ceil(self.f_cut / df), np.floor(f_hi / df) + 1) * df
        _, tf = self.model.chirp(s, f)
        keep = (tf <= t_end) & (tf >= t_start)
        self.f, self.df = f[keep], df
        self.S = psd_AE(self.f)
        self.W = 4 * df / self.S                           # (2, L): (a|b) = Re sum_c sum_f W conj(a) b
        self.h = self.model.signal(s, self.f)
        if self.target_snr is not None:
            k = self.target_snr / np.sqrt((self.W * np.abs(self.h) ** 2).sum())
            self.h *= k
            self.truth = s = Source(**{**s.__dict__, "dist": s.dist / k})
        d = self.h.copy()
        if self.noise_seed is not None:
            rng = np.random.default_rng(self.noise_seed)
            sig = np.sqrt(self.S / (4 * df))
            d += sig * (rng.standard_normal(d.shape) + 1j * rng.standard_normal(d.shape))
        self.d = d
        self.wd = self.W * np.conj(d)                      # (2, L)
        self.tmpl = Template(self, s)                      # template at the true intrinsics

    def snr(self):
        return np.sqrt((self.W * np.abs(self.h) ** 2).sum())

    def tau_bar(self, lam, beta, tmpl=None):
        """SNR-weighted LISA-SSB delay (n,) at skies (lam, beta), from the full response."""
        t = tmpl or self.tmpl
        _, phiR = self.model.transfer(self.f, t.tf, np.atleast_1d(lam), np.atleast_1d(beta))
        return (phiR / (2 * np.pi * self.f) * t.w_snr).sum(1) / t.w_snr.sum()


class Template:
    """Sky-independent (2,2) chirp of one set of intrinsics on an event's frequency grid: h0 at D0 (zero where the
    template's t(f) is outside the data window), t(f), and its SNR^2 density w_snr (both channels, unit response)."""

    def __init__(self, ev, src):
        self.src = src
        h0, tf = ev.model.chirp(src, ev.f)
        inwin = (tf <= src.t_ref - ev.lead) & (tf >= src.t_ref - T_DATA)
        self.h0, self.tf = np.where(inwin, h0, 0.0), tf
        self.w_snr = (ev.W * np.abs(self.h0) ** 2).sum(0)


def delta_grid(ev, center=0.0, half_width=None, step=None):
    """Detector-frame arrival-time grid around center (the trigger's arrival time; for injections the true
    tau_bar), step width/3 and half-width 8 width, width = 1-sigma at fixed sky from the chirp's frequency spread."""
    w = ev.tmpl.w_snr / ev.tmpl.w_snr.sum()
    sig_f = np.sqrt((w * (ev.f - (w * ev.f).sum()) ** 2).sum())
    width = 1.0 / (2 * np.pi * sig_f * max(ev.snr(), 1.0))  # 1-sigma of delta_det at fixed sky
    step = step or width / 3
    half_width = half_width or 8 * width
    n = int(np.ceil(half_width / step))
    return center + np.arange(-n, n + 1) * step


# ---------------------------------------------------------------- likelihood terms per pixel

def exact_terms(ev, lam, beta, ddet, tmpl=None):
    """B (n, n_delta, 2) and M (n, 2, 2) from the full time-dependent response at every bin (template tmpl,
    default the event's true intrinsics)."""
    t = tmpl or ev.tmpl
    n = len(lam)
    B, M = np.empty((n, len(ddet), 2), complex), np.empty((n, 2, 2), complex)
    E = np.exp(-2j * np.pi * ev.f[:, None] * ddet[None, :])   # (L, n_delta)
    w = ev.tmpl.w_snr / ev.tmpl.w_snr.sum()                               # tau_bar from the base template
    for a in range(0, n, BATCH):
        sl = slice(a, min(a + BATCH, n))
        F, phiR = ev.model.transfer(ev.f, t.tf, lam[sl], beta[sl])
        tb = (phiR / (2 * np.pi * ev.f) * w).sum(1)                       # tau_bar per pixel
        G = np.conj(F) * (np.exp(-1j * phiR) * t.h0)[None, None]           # (2 j, 2 c, nb, L)
        for j in range(2):
            Y = (ev.wd[:, None, :] * G[j]).sum(0) * np.exp(2j * np.pi * ev.f * tb[:, None])
            B[sl, :, j] = Y @ E
        M[sl] = np.einsum("cf,icnf,jcnf->nij", ev.W, np.conj(G), G)
    return B, M


@dataclass
class Chunks:
    """Chunk layout of one event, set by the base template (the event's true intrinsics or the trigger's): bin
    membership, SNR-weighted reference time t_k and frequency f_k, and weights w_k. Chunks with less than min_frac of
    the base chirp's SNR^2 are dropped. Other templates (the cloud) reuse the layout and the response tables."""
    ev: Event
    length: float                                          # chunk length [s]; the last chunk ends at t_end
    min_frac: float = 1e-6
    short: float | None = None                             # optional shorter chunks [s] ...
    near: float = 0.0                                      # ... for template times within `near` [s] of t_end

    def __post_init__(self):
        ev, b = self.ev, self.ev.tmpl
        t_end = ev.truth.t_ref - ev.lead
        tau = t_end - b.tf                                                 # time before the data end
        if self.short:
            n_near = int(np.ceil(self.near / self.short))
            k = np.where(tau < n_near * self.short, np.floor(tau / self.short),
                         n_near + np.floor((tau - n_near * self.short) / self.length)).astype(int)
        else:
            k = np.floor(tau / self.length).astype(int)                    # 0 = last chunk
        ks, tot = [], b.w_snr.sum()
        for kk in np.unique(k):
            m = (k == kk) & (b.w_snr > 0)
            if b.w_snr[m].sum() >= self.min_frac * tot:
                ks.append(np.flatnonzero(m))
        self.idx = ks
        w = [b.w_snr[i] for i in ks]
        self.t_k = np.array([(wi * b.tf[i]).sum() / wi.sum() for wi, i in zip(w, ks)])
        self.f_k = np.array([(wi * ev.f[i]).sum() / wi.sum() for wi, i in zip(w, ks)])
        self.w_k = np.array([wi.sum() for wi in w]) / tot

    def response(self, lam, beta):
        """Frozen basis responses conj(F) (2, 2, n, K) and delays tau_k - tau_bar (n, K) at the chunk times."""
        F, phiR = self.ev.model.transfer(self.f_k, self.t_k, lam, beta)
        tau = phiR / (2 * np.pi * self.f_k)
        return F, tau - ((tau * self.w_k).sum(1) / self.w_k.sum())[:, None]

    def tau_bar(self, lam, beta):
        """Chunk-weighted LISA-SSB delay (n,): the tau_bar that response() subtracts, so a template shifted by
        delta_det on pixel (lam, beta) has SSB merger time t_ref + delta_det - tau_bar."""
        _, phiR = self.ev.model.transfer(self.f_k, self.t_k, np.atleast_1d(lam), np.atleast_1d(beta))
        tau = phiR / (2 * np.pi * self.f_k)
        return (tau * self.w_k).sum(1) / self.w_k.sum()

    def z_tables(self, tmpl, x_lo, x_hi, acc=400):
        """Demodulated z_ck of template tmpl on uniform x grids: (x0, h (K,), nx (K,), Y (K, 2, nx_max))."""
        ev, tabs = self.ev, []
        for i, fk in zip(self.idx, self.f_k):
            a = ev.wd[:, i] * (ev.f[i] / fk) ** 2 * tmpl.h0[i]             # (2, Li)
            bw = max(np.abs(ev.f[i] - fk).max(), 1e-12)
            nx = int(np.clip(np.ceil((x_hi - x_lo) * acc * bw), 2, 20000)) + 1
            x = np.linspace(x_lo, x_hi, nx)
            y = np.empty((2, nx), complex)
            df = ev.f[i, None] - fk
            step = max(1, int(2 ** 22 // max(len(i), 1)))               # cap the (bins x grid) temporary at ~64 MB
            for b in range(0, nx, step):
                y[:, b:b + step] = a @ np.exp(-2j * np.pi * df * x[None, b:b + step])
            tabs.append((x[1] - x[0], y))
        nx = np.array([y.shape[1] for _, y in tabs])
        Y = np.zeros((len(tabs), 2, nx.max()), complex)
        for k, (_, y) in enumerate(tabs):
            Y[k, :, :y.shape[1]] = y
        return x_lo, np.array([h for h, _ in tabs]), nx, Y

    def s_ck(self, tmpl):
        ev = self.ev
        return np.array([[(ev.W[c, i] * (ev.f[i] / fk) ** 4 * np.abs(tmpl.h0[i]) ** 2).sum() for c in range(2)]
                         for i, fk in zip(self.idx, self.f_k)])          # (K, 2)


CHUNK_K, CHUNK_NEAR = 20.0, 2 * DAY


def chunks_for(ev, snr, length=DAY):
    """Chunk layout for an event at SNR snr. Below SNR CHUNK_K: `length` chunks (validated: Test B, P-P). Above: over
    the last CHUNK_NEAR of data the chunks shorten to min(length * CHUNK_K / snr, 3 d * 1 mHz / f_max, 6 h) (>= 5 min).
    The frozen-response error in ln L grows as SNR^2 W^2 and with frequency (Phase 0 rule W <~ 3 d mHz / f_max):
    1-d chunks bias maps at SNR >~ 100 in the last day (converged at SNR 571 with W <~ 0.5 h), and at SNR 27 the
    SNR rule alone (17 h) is worse than 1 d for 3e6 Msun at 1 d (A90 -16% vs exact; uniform 12-24 h chunks scatter
    by +-10% there; 1 d + 6 h over the last 2 d: -2.4%; 1 d + 2 h: -1.5%)."""
    if snr <= CHUNK_K:
        return Chunks(ev, length)
    w = min(length * CHUNK_K / snr, 3 * DAY * 1e-3 / ev.f.max(), 6 * 3600.0)
    return Chunks(ev, length, short=max(w, 300.0), near=CHUNK_NEAR)


@njit(parallel=True, fastmath=True, cache=True)
def _chunk_accumulate(dx, ddet, x0, h, nx, Y, fk, Fc):
    """B[n, d, j] = sum_{c,k} Fc[j, c, n, k] y_ck(x) exp(-2 pi i f_k x), x = dx[n, k] + ddet[d], y linear-interpolated.

    Y (K, 2, nx_max) demodulated tables on x0 + h[k] * i; Fc = conj(F)."""
    n, K = dx.shape
    nd = len(ddet)
    B = np.zeros((n, nd, 2), np.complex128)
    for p in prange(n):
        for k in range(K):
            for d in range(nd):
                x = dx[p, k] + ddet[d]
                u = (x - x0) / h[k]
                i = min(max(int(np.floor(u)), 0), nx[k] - 2)
                t = u - i
                car = np.exp(-2j * np.pi * fk[k] * x)
                z0 = ((1 - t) * Y[k, 0, i] + t * Y[k, 0, i + 1]) * car
                z1 = ((1 - t) * Y[k, 1, i] + t * Y[k, 1, i + 1]) * car
                B[p, d, 0] += Fc[0, 0, p, k] * z0 + Fc[0, 1, p, k] * z1
                B[p, d, 1] += Fc[1, 0, p, k] * z0 + Fc[1, 1, p, k] * z1
    return B


def chunk_terms(ch, lam, beta, ddet, tmpl=None, resp=None, acc=400):
    """B (n, n_delta, 2) and M (n, 2, 2) from the chunked, frozen response, for template tmpl (default: the event's
    true intrinsics). resp = ch.response(lam, beta) can be passed to share it between templates."""
    tmpl = tmpl or ch.ev.tmpl
    F, dx = resp if resp is not None else ch.response(lam, beta)
    x0, h, nx, Y = ch.z_tables(tmpl, dx.min() + ddet.min() - 1.0, dx.max() + ddet.max() + 1.0, acc)
    B = _chunk_accumulate(np.ascontiguousarray(dx), ddet, x0, h, nx, Y, ch.f_k, np.ascontiguousarray(np.conj(F)))
    M = np.einsum("kc,icnk,jcnk->nij", ch.s_ck(tmpl), F, np.conj(F))
    return B, M


# ---------------------------------------------------------------- template cloud (intrinsics)
# Intrinsics theta = (lnMc, q, chi1, chi2), uniform prior inside BOUNDS. cloud_quadrature converges when the intrinsic
# posterior is broad and smooth (tested: SNR 10, 14 d out; effective nodes >~ 50). At SNR ~25 the posterior is thin,
# curved and can touch the spin bound: the quadrature does not converge there (its info['ess'] drops to 1-30).
# A sampler-based cloud (Eryn) is the reference for that regime.

FD_STEPS = np.array([1e-7, 1e-5, 1e-4, 1e-4])               # central-difference steps (as Phase 0 Test D)
PRIOR_SIGMA = np.array([np.inf, 0.3, 0.58, 0.58])            # Gaussian prior widths for whitening (Phase 0)
BOUNDS = np.array([[-np.inf, np.inf], [0.05, 1.0], [-0.99, 0.99], [-0.99, 0.99]])   # q >= 0.05: PhenomD calibration


def intrinsics(src):
    M = src.m1 + src.m2
    q = src.m2 / src.m1
    return np.array([np.log(M * (q / (1 + q) ** 2) ** 0.6), q, src.chi1, src.chi2])


def with_intrinsics(src, th):
    lnMc, q = th[0], min(th[1], 1.0)
    M = np.exp(lnMc) * (1 + q) ** 1.2 / q ** 0.6
    return Source(**{**src.__dict__, "m1": M / (1 + q), "m2": M * q / (1 + q), "chi1": th[2], "chi2": th[3]})


def chirp_fisher(ev, src, snr):
    """Fisher matrix of (lnMc, q, chi1, chi2, t_c) for the sky-independent chirp with a free complex amplitude
    (projected out), normalized to optimal SNR snr. Unit response in both channels: the sky enters weeks out mainly
    through slow amplitude/phase modulation, which the cloud's widening factor covers."""
    th0 = intrinsics(src)
    h0 = Template(ev, src).h0
    d = []
    for i, st in enumerate(FD_STEPS):
        e = np.zeros(4)
        e[i] = st
        d.append((Template(ev, with_intrinsics(src, th0 + e)).h0 - Template(ev, with_intrinsics(src, th0 - e)).h0)
                 / (2 * st))
    d.append(-2j * np.pi * ev.f * h0)                                      # d/dt_c
    d += [h0, 1j * h0]                                                     # complex amplitude (nuisance)
    D = np.array(d)
    w = (ev.W).sum(0)
    G = np.real(np.einsum("if,jf,f->ij", np.conj(D), D, w))
    G *= snr ** 2 / G[5, 5]
    a, b = slice(0, 5), slice(5, 7)
    return G[a, a] - G[a, b] @ np.linalg.solve(G[b, b], G[b, a])


def best_arrival(ch, tmpl, lam, beta, center, half_width, step, resp=None, acc=400):
    """Arrival time (delta_det) maximizing the F-statistic B^H M^-1 B of template tmpl over a wide grid, at a few
    sky pixels (lam, beta): locates each cloud member on the Mc-t_c ridge without a Fisher prediction."""
    dd = center + np.arange(-half_width, half_width + step, step)
    B, M = chunk_terms(ch, lam, beta, dd, tmpl=tmpl, resp=resp, acc=acc)
    ridge = 1e-12 * np.abs(np.trace(M, axis1=-2, axis2=-1))[..., None, None] * np.eye(M.shape[-1]) + 1e-300
    F = 0.5 * np.einsum("ndi,nij,ndj->nd", B, np.linalg.inv(M + ridge), np.conj(B)).real   # F = B^T M^-1 B* / 2
    i = np.unravel_index(F.argmax(), F.shape)
    return dd[i[1]], F[i]


def cloud_quadrature(ch, dd0, dtab, uniq, center_src, snr, n_gh=3, coarse_order=4, top=16, max_pix=512, hstep=0.5,
                  maxiter=400):
    """Sky ln L on pixels uniq, marginalized over the intrinsics by Gauss-Hermite quadrature on the posterior's axes.

    1. Target: ln Z(theta) = ln sum_pix area * L(theta, pix) over the coarse pixels holding the base map's mass (the
       intrinsic posterior up to the uniform prior); each template's arrival-time grid has dd0's step and length and is
       centred, on dd0's lattice, at its F-statistic peak over a wide window.
    2. Maximize ln Z with Nelder-Mead in coordinates whitened by the chirp Fisher matrix with the q/spin priors.
    3. Hessian of -ln Z there by central differences (step hstep in whitened units) -> axes and widths.
    4. Tensor rule around the peak, n_gh nodes per axis: Gauss-Hermite (importance-weighted, w e^{x^2/2}) along
       likelihood-limited axes, Gauss-Legendre over the prior box (clipped to +-4 sigma) along prior-limited ones;
       zero weight outside BOUNDS; members evaluated on the coarse pixels; the fine map gets ln L_cloud - ln L_base of the parent pixel.
    Returns (ln L on uniq, info dict).
    """
    import itertools
    from scipy.optimize import minimize
    lam, beta = uniq_lam_beta(uniq)
    order, ipix = uniq_order_ipix(uniq)
    base = marginalize(*chunk_terms(ch, lam, beta, dd0), dtab)
    nc = 12 * 4 ** coarse_order
    cl, cb = uniq_lam_beta(4 * 4 ** coarse_order + np.arange(nc))
    area_c = uniq_area(4 * 4 ** coarse_order + np.arange(nc))
    resp = ch.response(cl, cb)
    ln0 = marginalize(*chunk_terms(ch, cl, cb, dd0, resp=resp), dtab)
    p0 = np.exp(ln0 - ln0.max())
    srt = np.argsort(p0)[::-1]
    keep = srt[:min(max_pix, np.searchsorted(np.cumsum(p0[srt]) / p0.sum(), 0.999) + 1)]
    sub_k = (resp[0][:, :, keep], resp[1][keep])
    best = srt[:top]
    sub_b = (resp[0][:, :, best], resp[1][best])
    G = chirp_fisher(ch.ev, center_src, snr)
    Gi = G.copy()
    Gi[np.arange(4), np.arange(4)] += 1 / PRIOR_SIGMA ** 2
    C = np.linalg.inv(Gi)
    Lw = np.linalg.cholesky(C[:4, :4])
    step, c0 = dd0[1] - dd0[0], 0.5 * (dd0[0] + dd0[-1])
    wide = min(8 * np.sqrt(C[4, 4]), 3 * 86400.0)
    th0 = intrinsics(center_src)
    cache = {}

    def member(th):
        t = Template(ch.ev, with_intrinsics(center_src, th))
        cc, _ = best_arrival(ch, t, cl[best], cb[best], c0, wide, max(step, wide / 4000), resp=sub_b)
        return t, c0 + np.round((cc - c0) / step) * step

    def lnz(u):
        key = tuple(np.round(u, 10))
        if key not in cache:
            th = th0 + Lw @ u
            if np.any(th < BOUNDS[:, 0]) or np.any(th > BOUNDS[:, 1]):
                cache[key] = -np.inf
            else:
                t, cc = member(th)
                ln = marginalize(*chunk_terms(ch, cl[keep], cb[keep], cc - c0 + dd0, tmpl=t, resp=sub_k), dtab)
                cache[key] = np.logaddexp.reduce(ln + np.log(area_c[keep]))
        return cache[key]

    res = minimize(lambda u: -lnz(u), np.zeros(4), method="Nelder-Mead",
                   options=dict(initial_simplex=np.vstack([np.zeros(4), 0.5 * np.eye(4)]), xatol=0.02, fatol=0.01,
                                maxiter=maxiter))
    u0, f0 = res.x, -res.fun
    H = np.zeros((4, 4))
    e = np.eye(4) * hstep
    for i in range(4):
        for j in range(i, 4):
            if i == j:
                H[i, i] = -(lnz(u0 + e[i]) - 2 * f0 + lnz(u0 - e[i])) / hstep ** 2
            else:
                H[i, j] = H[j, i] = -(lnz(u0 + e[i] + e[j]) - lnz(u0 + e[i] - e[j]) - lnz(u0 - e[i] + e[j])
                                      + lnz(u0 - e[i] - e[j])) / (4 * hstep ** 2)
    H = np.where(np.isfinite(H), H, 0.0)
    ev_, V = np.linalg.eigh(0.5 * (H + H.T))
    thp = th0 + Lw @ u0
    xh, wh = np.polynomial.hermite_e.hermegauss(n_gh)
    xl, wl = np.polynomial.legendre.leggauss(n_gh)
    sig, axes_x, axes_lw, kind = np.empty(4), [], [], []
    for i in range(4):
        d = Lw @ V[:, i]                                                   # theta change per unit along axis i
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.concatenate([(BOUNDS[:, 1] - thp) / d, (BOUNDS[:, 0] - thp) / d])
        hi, lo = r[r > 0].min(), r[r < 0].max()                            # box extent along the axis
        sig[i] = 1 / np.sqrt(ev_[i]) if ev_[i] > 0 else np.inf
        if 3 * sig[i] < min(hi, -lo):                                      # likelihood-limited: Gauss-Hermite
            axes_x.append(sig[i] * xh)
            axes_lw.append(np.log(wh) + 0.5 * xh ** 2)
            kind.append("H")
        else:                                                              # prior-limited: Gauss-Legendre over the box
            a_, b_ = max(lo, -4 * sig[i]), min(hi, 4 * sig[i])
            axes_x.append(a_ + (b_ - a_) * (xl + 1) / 2)
            axes_lw.append(np.log(wl * (b_ - a_) / 2) - np.log(sig[i] if np.isfinite(sig[i]) else 1.0))
            kind.append("L")
    acc, pts = [], []
    for idx in itertools.product(range(n_gh), repeat=4):
        x = np.array([axes_x[i][k] for i, k in enumerate(idx)])
        u = u0 + V @ x
        th = th0 + Lw @ u
        if np.any(th < BOUNDS[:, 0]) or np.any(th > BOUNDS[:, 1]):
            continue
        t, cc = member(th)
        ln = marginalize(*chunk_terms(ch, cl, cb, cc - c0 + dd0, tmpl=t, resp=resp), dtab)
        acc.append(sum(axes_lw[i][k] for i, k in enumerate(idx)) + ln)
        pts.append(th)
    lz = np.array([np.logaddexp.reduce(a_ + np.log(area_c)) for a_ in acc])
    wz = np.exp(lz - lz.max())
    wz /= wz.sum()
    lnc = np.logaddexp.reduce(np.array(acc), axis=0)
    corr = lnc - ln0
    parent = ipix >> (2 * (order - coarse_order))
    return base + corr[parent], dict(theta_peak=thp, sigma=sig, axes=V, hess_eig=ev_, n_eval=len(acc),
                                     n_opt=len(cache), lnz_peak=f0, nit=res.nit, members=np.array(pts),
                                     kind="".join(kind), w_max=wz.max(), ess=1 / (wz ** 2).sum())


class IntrinsicTarget:
    """ln Z(theta) = ln sum_pix area L(theta, pix): the intrinsic posterior (uniform prior) of one event, summed over the
    coarse pixels (order coarse_order) that hold 99.9% of the base map, at most max_pix of them. Each template's
    arrival-time grid has dd0's step and length and is centred, on dd0's lattice, at its F-statistic peak over a
    window of +-arrival_window around dd0's centre, searched at the `top` best pixels."""

    def __init__(self, ch, dd0, dtab, center_src, snr, coarse_order=4, top=16, max_pix=64, arrival_window=None):
        self.ch, self.dd0, self.dtab, self.src = ch, dd0, dtab, center_src
        self.order = coarse_order
        nc = 12 * 4 ** coarse_order
        self.uniq_c = 4 * 4 ** coarse_order + np.arange(nc)
        self.cl, self.cb = uniq_lam_beta(self.uniq_c)
        self.area = uniq_area(self.uniq_c)
        self.resp = ch.response(self.cl, self.cb)
        self.ln0 = marginalize(*chunk_terms(ch, self.cl, self.cb, dd0, resp=self.resp), dtab)
        self.top = top
        self._select(max_pix)
        Fi = chirp_fisher(ch.ev, center_src, snr)
        self.C = np.linalg.inv(Fi)
        self.step, self.c0 = dd0[1] - dd0[0], 0.5 * (dd0[0] + dd0[-1])
        var_tc = self.C[4, 4]
        if not (np.isfinite(var_tc) and var_tc > 0):       # near-degenerate q/spin directions: add their priors
            G = Fi.copy()
            G[np.arange(4), np.arange(4)] += 1 / PRIOR_SIGMA ** 2
            var_tc = np.linalg.inv(G)[4, 4]
        self.wide = arrival_window or (min(8 * np.sqrt(var_tc), 3 * 86400.0)
                                       if np.isfinite(var_tc) and var_tc > 0 else 3 * 86400.0)
        w = ch.ev.tmpl.w_snr / ch.ev.tmpl.w_snr.sum()
        sig_f = np.sqrt((w * (ch.ev.f - (w * ch.ev.f).sum()) ** 2).sum())
        self.coarse = max(self.step, 0.25 / (2 * np.pi * sig_f))           # quarter of the F-statistic envelope width
        self.n_eval = 0

    def _select(self, max_pix):
        p0 = np.exp(self.ln0 - self.ln0.max()) * self.area
        srt = np.argsort(p0)[::-1]
        self.keep = srt[:min(max_pix, np.searchsorted(np.cumsum(p0[srt]) / p0.sum(), 0.999) + 1)]
        self.best = srt[:self.top]
        self.sub_k = (self.resp[0][:, :, self.keep], self.resp[1][self.keep])
        self.sub_b = (self.resp[0][:, :, self.best], self.resp[1][self.best])

    def use_pixels(self, uniq, max_pix=256):
        """Evaluate ln Z and the member maps on the multi-order pixels uniq (the base adaptive map) instead of the
        coarse grid. Needed when the map is narrower than a coarse pixel (SNR >~ 60): coarse-pixel centres then sample
        a peaked L erratically, which corrupts both Z(theta) and the grafted correction."""
        self.uniq_c = np.asarray(uniq)
        self.cl, self.cb = uniq_lam_beta(self.uniq_c)
        self.area = uniq_area(self.uniq_c)
        self.resp = self.ch.response(self.cl, self.cb)
        self.ln0 = marginalize(*chunk_terms(self.ch, self.cl, self.cb, self.dd0, resp=self.resp), self.dtab)
        self.order = None
        self._select(max_pix)

    def member(self, th):
        """Template and arrival-grid centre: coarse search of the F-statistic envelope (low table accuracy), then a
        fine search within +-2 coarse steps."""
        t = Template(self.ch.ev, with_intrinsics(self.src, th))
        la, be = self.cl[self.best], self.cb[self.best]
        cc, _ = best_arrival(self.ch, t, la, be, self.c0, self.wide, self.coarse, resp=self.sub_b, acc=40)
        cc, _ = best_arrival(self.ch, t, la, be, cc, 2 * self.coarse, self.step, resp=self.sub_b)
        return t, self.c0 + np.round((cc - self.c0) / self.step) * self.step

    def __call__(self, th):
        th = np.asarray(th, float)
        if np.any(th < BOUNDS[:, 0]) or np.any(th > BOUNDS[:, 1]):
            return -np.inf
        self.n_eval += 1
        try:
            t, cc = self.member(th)
        except np.linalg.LinAlgError:
            return -np.inf
        if not t.w_snr.any():   # whole template outside the data window
            return -np.inf
        ln = marginalize(*chunk_terms(self.ch, self.cl[self.keep], self.cb[self.keep], cc - self.c0 + self.dd0,
                                      tmpl=t, resp=self.sub_k), self.dtab)
        lz = np.logaddexp.reduce(ln + np.log(self.area[self.keep]))
        return lz if np.isfinite(lz) or lz == -np.inf else -np.inf   # NaN -> -inf (it poisoned the AMIS covariance)

    def sky(self, th):
        """ln L(theta) on all pixels (coarse grid, or uniq after use_pixels)."""
        t, cc = self.member(th)
        return marginalize(*chunk_terms(self.ch, self.cl, self.cb, cc - self.c0 + self.dd0, tmpl=t, resp=self.resp),
                           self.dtab)

    def sky_dist(self, th, dkeep, d_cut, tc=None, with_dist=True):
        """sky(th) plus, on the pixels dkeep, the per-pixel distance posterior mean, sd and P(D <= d_cut)
        (distance_terms) of this member. Returns (ln L, mean, sd, cdf), the last three of length len(dkeep).
        tc = (tau_bar on dkeep, t_cut): also the member's per-pixel t_c mean, sd and P(t_c <= t_cut) (tc_terms)."""
        t, cc = self.member(th)
        dg = cc - self.c0 + self.dd0
        B, M = chunk_terms(self.ch, self.cl, self.cb, dg, tmpl=t, resp=self.resp)
        out = (marginalize(B, M, self.dtab),) + (distance_terms(B[dkeep], M[dkeep], self.dtab, d_cut) if with_dist
                                                 else (None, None, None))
        if tc is not None:
            out += tc_terms(B[dkeep], M[dkeep], self.dtab, dg, tc[0], self.src.t_ref, tc[1])
        return out


_TARGET = None                                             # IntrinsicTarget seen by forked pool workers


def _target_lnl(th):
    return _TARGET(th)


def find_peak(target, maxiter=400):
    """Maximize ln Z with Nelder-Mead from the trigger's intrinsics, in coordinates whitened by the chirp Fisher
    matrix with the q/spin priors. Returns (theta_peak, ln Z_peak, whitening matrix)."""
    from scipy.optimize import minimize
    G = np.linalg.inv(target.C)
    G[np.arange(4), np.arange(4)] += 1 / PRIOR_SIGMA ** 2
    Lw = np.linalg.cholesky(np.linalg.inv(G)[:4, :4])
    th0 = intrinsics(target.src)
    res = minimize(lambda u: -target(th0 + Lw @ u), np.zeros(4), method="Nelder-Mead",
                   options=dict(initial_simplex=np.vstack([np.zeros(4), 0.5 * np.eye(4)]), xatol=0.02, fatol=0.01,
                                maxiter=maxiter))
    return th0 + Lw @ res.x, -res.fun, Lw


def autocorr_time(chain, c=5.0):
    """Integrated autocorrelation time [steps] per parameter of an ensemble chain (nsteps, nwalkers, ndim): the
    walker-averaged autocorrelation function summed with Sokal's automatic window (smallest M >= c tau(M))."""
    x = chain - chain.mean(0)
    n = len(x)
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.irfft(np.abs(np.fft.rfft(x, nfft, axis=0)) ** 2, nfft, axis=0)[:n]   # (n, nwalkers, ndim)
    acf = f.mean(1)
    acf /= acf[0]
    taus = 2 * np.cumsum(acf, axis=0) - 1
    out = np.empty(chain.shape[2])
    for k in range(chain.shape[2]):
        m = np.flatnonzero(np.arange(n) >= c * taus[:, k])
        out[k] = taus[m[0] if len(m) else n - 1, k]
    return out


def _target_sky(th):
    return _TARGET.sky(th)


_DIST = None                                               # (dkeep, d_cut) for _target_sky_dist in forked workers


def _target_sky_dist(th):
    return _TARGET.sky_dist(th, *_DIST)


def _target_member(arg):
    """(theta, with_distance) -> sky_dist(theta) (distance terms None unless with_distance), or (sky(theta),) when
    neither distance nor t_c is wanted."""
    if not arg[1] and len(_DIST) < 3:
        return (_TARGET.sky(arg[0]),)
    return _TARGET.sky_dist(arg[0], *_DIST, with_dist=arg[1])


def log(msg):
    """Timestamped progress line (flushed, so condor_tail shows it while a job runs)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cloud_sampler(target, uniq, nwalkers=32, ntemps=2, burn=100, block=100, max_steps=2000, min_tau=50.0,
                  n_eff_min=400, min_kept=200, n_sky=128, n_proc=1, seed=0, lnmc_range=0.3):
    """Sky ln L on pixels uniq, marginalized over the intrinsics with samples of their posterior from Eryn.

    Eryn (parallel-tempered ensemble MCMC, stretch move) samples ln Z(theta) of `target` (uniform prior: BOUNDS, lnMc
    within +-lnmc_range of the trigger), started in a small ball at the Nelder-Mead peak. After `burn` steps it runs in
    blocks of `block` steps until the kept cold chain is >= min_tau autocorrelation times and >= min_kept steps long
    (the tau estimate is biased low on short chains) and holds >= n_eff_min independent samples (or max_steps). The first half of the kept chain is then discarded as further burn-in.
    n_sky samples, spaced by the autocorrelation time, are evaluated on all coarse pixels and averaged as posterior
    predictive maps, p(pix) = mean_i L_i(pix) / Z_i; the fine map gets the coarse correction ln p - ln p_base of the
    parent pixel. Returns (ln L on uniq, info dict; info['converged'] says whether both criteria were met).
    """
    global _TARGET
    from eryn.ensemble import EnsembleSampler
    from eryn.prior import ProbDistContainer, uniform_dist
    from eryn.state import State
    ch, dd0, dtab = target.ch, target.dd0, target.dtab
    lam, beta = uniq_lam_beta(uniq)
    order, ipix = uniq_order_ipix(uniq)
    base = marginalize(*chunk_terms(ch, lam, beta, dd0), dtab)
    thp, lzp, Lw = find_peak(target)
    n_opt = target.n_eval
    log(f"cloud: peak found after {n_opt} evaluations, ln Z {lzp:.2f}")
    lo, hi = BOUNDS[:, 0].copy(), BOUNDS[:, 1].copy()
    lm = intrinsics(target.src)[0]
    lo[0], hi[0] = lm - lnmc_range, lm + lnmc_range
    rng = np.random.default_rng(seed)
    start = np.empty((ntemps * nwalkers, 4))
    for i in range(len(start)):                            # ball of 0.05 whitened units at the peak, inside the box
        while True:
            x = thp + Lw @ (0.05 * rng.standard_normal(4))
            if np.all((x > lo) & (x < hi)):
                start[i] = x
                break
    priors = ProbDistContainer({i: uniform_dist(lo[i], hi[i]) for i in range(4)})
    _TARGET = target
    pool = None
    if n_proc > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(n_proc)
    try:
        smp = EnsembleSampler(nwalkers, 4, _target_lnl, priors, tempering_kwargs=dict(ntemps=ntemps), pool=pool)
        state = smp.run_mcmc(State({"model_0": start.reshape(ntemps, nwalkers, 1, 4)}), block, burn=burn,
                             progress=False)
        while True:
            chain = smp.get_chain()["model_0"][:, 0, :, 0, :]             # (nsteps, nwalkers, 4), cold chain
            kept = chain[len(chain) // 2:]
            tau = autocorr_time(kept).max()
            n_eff = nwalkers * len(kept) / tau
            converged = len(kept) >= max(min_tau * tau, min_kept) and n_eff >= n_eff_min
            log(f"cloud: {len(chain)} steps, tau {tau:.1f}, n_eff {n_eff:.0f}, converged {converged}")
            if converged or len(chain) >= max_steps:
                break
            state = smp.run_mcmc(state, block, progress=False)
        step = max(1, int(np.ceil(tau)))
        ind = kept[::step].reshape(-1, 4)
        pick = ind[rng.choice(len(ind), min(n_sky, len(ind)), replace=False)]
        log(f"cloud: sky maps for {len(pick)} samples")
        lns = np.array(pmap(pool, _target_sky, list(pick)) if pool is not None else [target.sky(t) for t in pick])
    finally:
        if pool is not None:
            pool.terminate()   # results are in (pmap exits hard on a dead worker)
    lns -= np.logaddexp.reduce(lns + np.log(target.area), axis=1)[:, None]   # L_i / Z_i
    corr = np.logaddexp.reduce(lns, axis=0) - target.ln0
    parent = ipix >> (2 * (order - target.order))
    return base + corr[parent], dict(theta_peak=thp, lnz_peak=lzp, n_opt=n_opt, chain=chain, samples=pick, tau=tau,
                                     n_eff=n_eff, n_steps=len(chain), converged=converged,
                                     acceptance=float(np.mean(smp.acceptance_fraction[0])))


MSUN_S = 4.925490947641267e-06


def _psi_coeffs(th):
    """TaylorF2 phase coefficients (psi_0, psi_2, psi_3) of Psi(f) = sum_k psi_k f^((k-5)/3); th = (lnMc, q, chi1, chi2)
    rows. Used only to build coordinates, so the PN truncation sets efficiency, not accuracy."""
    th = np.atleast_2d(th)
    mc, q, c1, c2 = np.exp(th[:, 0]), th[:, 1], th[:, 2], th[:, 3]
    eta = q / (1 + q) ** 2
    M = mc * eta ** -0.6 * MSUN_S
    x1, x2 = 1 / (1 + q), q / (1 + q)
    beta = (113 / 12 * x1 ** 2 + 25 / 4 * eta) * c1 + (113 / 12 * x2 ** 2 + 25 / 4 * eta) * c2
    phi = (np.ones_like(eta), 3715 / 756 + 55 / 9 * eta, -16 * np.pi + 4 * beta)
    return np.stack([3 / (128 * eta) * (np.pi * M) ** ((k - 5) / 3) * p for k, p in zip((0, 2, 3), phi)], 1)


class MuMap:
    """mu coordinates (Morisaki & Raymond 2020): mu = sqrt(lam) V^T (psi - psi_ref), (V, lam) the eigen-decomposition of
    the phase-only Fisher matrix in (psi_0, psi_2, psi_3) with t_c and phi_c projected out; the first two components
    (unit Fisher each) replace (lnMc, chi1), with (q, chi2) kept."""

    def __init__(self, ev, snr, th_ref):
        f, w = ev.f, ev.tmpl.w_snr
        w = w / w.sum() * snr ** 2
        B = np.stack([f ** (-5 / 3), f ** (-1.0), f ** (-2 / 3), np.ones_like(f), 2 * np.pi * f], 1)
        F = (B * w[:, None]).T @ B
        Fs = F[:3, :3] - F[:3, 3:] @ np.linalg.solve(F[3:, 3:], F[3:, :3])
        lam, V = np.linalg.eigh(Fs)
        o = np.argsort(lam)[::-1]
        self.V, self.lam = V[:, o], lam[o]
        self.ref = _psi_coeffs(th_ref)[0]

    def mu(self, th):
        return ((_psi_coeffs(th) - self.ref) @ self.V * np.sqrt(self.lam))[:, :2]

    def jac(self, th, h=1e-6):
        """d(mu1, mu2) / d(lnMc, chi1) at th."""
        J = np.empty((2, 2))
        for k, j in enumerate((0, 2)):
            d = np.zeros(4)
            d[j] = h
            J[:, k] = (self.mu(th + d)[0] - self.mu(th - d)[0]) / (2 * h)
        return J

    def inverse(self, m, q, c2, guess, tol=1e-6):
        """theta with mu(theta) = m at (q, chi2), by Newton in (lnMc, chi1) from guess; None if it fails. tol 1e-6 (mu
        widths ~1): roundoff in mu is ~3e-8 at SNR 235, so the old 1e-9 failed ~half the draws there."""
        x = np.array(guess, float)
        for _ in range(40):
            th = np.array([x[0], q, x[1], c2])
            r = self.mu(th)[0] - m
            if np.abs(r).max() < tol:
                return th
            try:
                x = x - np.linalg.solve(self.jac(th), r)
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(x)):
                return None
        return None


def amis_cloud(target, uniq, snr, n_per=200, min_rounds=3, max_rounds=20, ess_min=400.0, df=5.0, widen=1.5, n_proc=1,
               seed=0, lnmc_range=0.3, n_sky=128, fine=True, n_map=2048, dist=False, d_true=None, tc=False,
               t_true=None, n_dist=32):
    """Sky ln L on pixels uniq, marginalized over the intrinsics by adaptive multiple importance sampling (AMIS) in
    y = (mu1, mu2, logit q', logit chi2') (q', chi2' the fractions of their prior ranges). Same prior and output as
    cloud_sampler (uniform in theta over BOUNDS, lnMc within +-lnmc_range of the trigger). fine=True (default since
    6 Dec 2026): ln Z (the weights) on the base map's own pixels uniq (the top <= 256 holding 99.9%;
    a coarser set made ln Z noisy at SNR 235 and too crude at SNR 12, 7 Dec 2026); the n_sky member maps on uniq coarsened to <= n_map pixels in the 99.9% set, and the posterior-predictive density there
    copied to their children in uniq (sky_map puts ~7000 pixels in the 90% region at any SNR, so member maps on uniq
    itself cost ~90% of the run; grafting the cloud/base ratio onto the base map kept the base's fine structure). fine=False is the old scheme
    (fixed nside-16 pixels), which collapses above SNR ~60, where the map is narrower than an nside-16 pixel. Round 0: Student-t (df) at the ln Z peak moved by one Newton step, shape = (-H/4 + P0)^-1, H the 4x4
    Hessian of ln Z in y (per-axis steps shrunk until the drop is <= 2) and P0 = 1/1.8^2 on the logits (N(0, 1.8^2) is
    close to uniform q, chi2). Before 6 Dec 2026 only the (mu1, mu2) block was used, with the logits at N(0, 1.8^2):
    at SNR ~200 logit q has sd ~0.02, so round 0 had ESS ~1. Later rounds:
    Student-t with the weighted mean and widen x the weighted covariance of all samples. Weights are deterministic
    mixture (balance heuristic) over all proposals, w = Z(theta) |d theta/d y| / mean_r t_r(y), recomputed every
    round, with each proposal weighted by its number of draws (draws whose chi1 or lnMc leaves the prior are redrawn at
    no cost; they still count). Stops when the ESS >= ess_min after >= min_rounds rounds (or max_rounds).
    Weights use target(theta), ln Z on the kept coarse pixels (the density Eryn samples; ~1/50 of a full sky
    evaluation); the map uses n_sky members drawn by weight (systematic resampling), each one target.sky, averaged as
    posterior-predictive L_i / Z_i like cloud_sampler. (Before 5 Dec 2026 every member was a full sky evaluation.)
    dist=True (fine only; 9 Dec 2026): the cloud's distance layer, the mixture over members of each member's per-pixel
    distance posterior (distance_terms) weighted by its pixel posterior L_i area / Z_i, on the member-map pixels holding
    99.9% of the base map: info gets dist_mean, dist_sd (on uniq; NaN outside), dist_post_mean, dist_post_sd and
    dist_p_cum_true = P(D <= d_true) (the distance P-P statistic; d_true defaults to D_MAX).
    tc=True (with dist; 11 Dec 2026): likewise the merger-time posterior, each member's per-pixel t_c posterior (its own
    arrival-time grid; tc_terms) mixed with the same weights: info gets tc_post_mean, tc_post_sd [s] and tc_p_cum_true
    = P(t_c <= t_true) (t_true defaults to the trigger's t_ref).
    n_dist (12 Dec 2026): the distance layer uses n_dist of the n_sky members (every (n_sky/n_dist)-th of the
    systematic resample, itself systematic); a member's map with distance costs 2.5x one without, and each member's
    distance posterior is broad, so 32 members give the mixture (P(D <= D_true) within ~0.04 of 128). The t_c layer uses
    all members (cheap; each member's t_c posterior is ~minutes wide, so the mixture needs them all: 32 moved the level
    by 0.09). n_dist >= n_sky: all members.
    """
    global _TARGET, _DIST
    from scipy.stats import multivariate_t
    ch, dd0, dtab, ev = target.ch, target.dd0, target.dtab, target.ch.ev
    lam, beta = uniq_lam_beta(uniq)
    base = marginalize(*chunk_terms(ch, lam, beta, dd0), dtab)
    if fine:
        target.use_pixels(uniq)
    else:
        order, ipix = uniq_order_ipix(uniq)
    thp, lzp, _ = find_peak(target)
    n_opt = target.n_eval
    lm0 = intrinsics(target.src)[0]
    (qa, qb), (ca, cb) = BOUNDS[1], BOUNDS[3]
    mm = MuMap(ev, snr, thp)
    g0 = (thp[0], thp[2])

    def to_theta(y):
        uq, uc = 1 / (1 + np.exp(-y[2])), 1 / (1 + np.exp(-y[3]))
        th = mm.inverse(y[:2], qa + uq * (qb - qa), ca + uc * (cb - ca), g0)
        if (th is None or not (BOUNDS[2, 0] < th[2] < BOUNDS[2, 1]) or not (BOUNDS[0, 0] <= th[0] <= BOUNDS[0, 1])
                or abs(th[0] - lm0) > lnmc_range):
            return None, -np.inf
        return th, (-np.log(abs(np.linalg.det(mm.jac(th)))) + np.log((qb - qa) * uq * (1 - uq))
                    + np.log((cb - ca) * uc * (1 - uc)))

    # round-0 proposal: 4x4 Hessian of ln Z in y at the peak, per-axis steps shrunk until the drop is <= 2 (at SNR ~200
    # logit q has sd ~0.02, 1/100 of the prior-like 1.8), one Newton step to recentre, logit precision + 1/1.8^2
    lg = lambda x, a, b: np.log((x - a) / (b - x))
    y0 = np.array([0.0, 0.0, lg(thp[1], qa, qb), lg(thp[3], ca, cb)])

    def lz_y(y):
        th = to_theta(y)[0]
        return target(th) if th is not None else -np.inf

    E, hs, fp, fm = np.eye(4), np.full(4, 0.5), np.empty(4), np.empty(4)
    for a in range(4):
        for _ in range(8):
            fp[a], fm[a] = lz_y(y0 + hs[a] * E[a]), lz_y(y0 - hs[a] * E[a])
            if np.isfinite(fp[a]) and np.isfinite(fm[a]) and lzp - max(fp[a], fm[a]) <= 2:
                break
            hs[a] /= 3
    H = np.diag((fp - 2 * lzp + fm) / hs ** 2)
    for a in range(4):
        for b in range(a + 1, 4):
            ea, eb = hs[a] * E[a], hs[b] * E[b]
            H[a, b] = H[b, a] = (lz_y(y0 + ea + eb) - lz_y(y0 + ea - eb) - lz_y(y0 - ea + eb)
                                 + lz_y(y0 - ea - eb)) / (4 * hs[a] * hs[b])
    P0 = np.diag([0, 0, 1.8 ** -2, 1.8 ** -2])
    ok_h = np.all(np.isfinite(H)) and np.all(np.linalg.eigvalsh(-H) > 0)
    if not ok_h:   # keep the correlations, floor the curvature at 0.16 (sd 2.5, flat mu1) along bad eigen-directions
        if not np.all(np.isfinite(H)):
            H = np.diag(np.where(np.isfinite(np.diag(H)) & (np.diag(H) < 0), np.diag(H), -0.16))
        ev_, V_ = np.linalg.eigh(-H)
        H = -(V_ * np.maximum(ev_, 0.16)) @ V_.T
    S = np.linalg.inv(-H / 4 + P0)
    loc = y0.copy()
    if ok_h:
        step = np.linalg.solve(-H, (fp - fm) / (2 * hs))
        if step @ np.linalg.solve(S, step) < 1:   # within ~2 sd of the round-0 proposal (S = 4x covariance); in the
            loc = y0 + step                        # -H metric a step along a flat axis can be huge (cluster, 8 Dec 2026)
    log(f"amis: peak after {n_opt} evaluations, ln Z {lzp:.2f}, Hessian {'ok' if ok_h else 'clipped'}, "
        f"y sd {np.sqrt(np.diag(S) / 4).round(3)}")

    rng = np.random.default_rng(seed)
    props, n_dr, Y, TH, LJ, LZ = [], [], [], [], [], []
    _TARGET = target
    pool = mp_pool(n_proc)
    try:
        for r in range(max_rounds):
            props.append(multivariate_t(loc=loc, shape=S, df=df, seed=rng.integers(2 ** 31)))
            got, nd = [], 0
            while len(got) < n_per and nd < 50 * n_per:
                y = props[-1].rvs(n_per).reshape(n_per, 4)
                for yi in y:
                    nd += 1
                    th, lj = to_theta(yi)
                    if th is not None:
                        got.append((yi, th, lj))
                        if len(got) == n_per:
                            break
            n_dr.append(nd)
            todo = [g[1] for g in got]
            lzs = pmap(pool, _target_lnl, todo) if pool is not None else [target(t) for t in todo]
            for g, l in zip(got, lzs):
                Y.append(g[0]); TH.append(g[1]); LJ.append(g[2]); LZ.append(l)
            Ya = np.array(Y)
            fr = np.array(n_dr, float) / sum(n_dr)
            lmix = np.logaddexp.reduce(np.stack([p.logpdf(Ya) + np.log(f) for p, f in zip(props, fr)]), axis=0)
            lw = np.array(LJ) - lmix + np.array(LZ)
            lw[np.isnan(lw)] = -np.inf
            if not np.isfinite(lw.max()):   # no sample with finite weight yet: redraw around the peak
                log(f"amis: round {r}, no finite weight")
                loc = y0.copy()
                continue
            w = np.exp(lw - lw.max())
            w /= w.sum()
            ess = 1 / (w ** 2).sum()
            log(f"amis: round {r}, {n_per}/{nd} draws valid, {len(Y)} samples, ESS {ess:.0f}")
            if r + 1 >= min_rounds and ess >= ess_min:
                break
            loc = w @ Ya
            d = Ya - loc
            S = widen * (w[:, None] * d).T @ d + 1e-6 * np.eye(4)
        if not np.isfinite(lw.max()):   # never a finite weight: return the base map, flagged
            log("amis: no finite weight in any round; returning the base map (converged=False)")
            return base, dict(theta_peak=thp, lnz_peak=lzp, n_opt=n_opt, samples=np.array(TH), log_w=lw, ess=0.0,
                              n_samples=len(Y), n_rounds=r + 1, n_draws=sum(n_dr), n_sky=0, converged=False)
        # systematic resampling by weight -> n_sky members (with multiplicity) for the map
        cw = np.cumsum(w)
        pick = np.minimum(np.searchsorted(cw, (rng.uniform() + np.arange(n_sky)) / n_sky), len(w) - 1)
        uq_i, mult = np.unique(pick, return_counts=True)
        todo = [TH[i] for i in uq_i]
        if fine:   # member maps on finer pixels (<= n_map in the 99.9% set); re-fork so the workers see the new target
            cu_m, cidx = coarsen_uniq(uniq, base, n_map)
            target.use_pixels(cu_m)
            if dist:   # pixels of cu_m holding 99.9% of the base map (at most ~n_map)
                pc = np.bincount(cidx, np.exp(base - base.max()) * uniq_area(uniq), len(cu_m))
                srt = np.argsort(pc / target.area)[::-1]
                dkeep = np.sort(srt[:np.searchsorted(np.cumsum(pc[srt]) / pc.sum(), 0.999) + 1])
                _DIST = (dkeep, D_MAX if d_true is None else d_true)
                if tc:
                    _DIST += ((ch.tau_bar(target.cl[dkeep], target.cb[dkeep]),
                               target.src.t_ref if t_true is None else t_true),)
            if pool is not None:
                pool.terminate()
                pool = mp_pool(n_proc)
        log(f"amis: sky maps for {len(uq_i)} distinct members")
        dist = dist and fine
        if dist:   # distance / t_c on a systematic subsample of the resampled members, multiplicity dmult
            dsel = pick[::max(1, n_sky // max(n_dist, 1))]
            dmult = np.array([np.sum(dsel == i) for i in uq_i])
            args = [(t, bool(k)) for t, k in zip(todo, dmult)]
            res = pmap(pool, _target_member, args) if pool is not None else [_target_member(a) for a in args]
            LNa = np.array([r[0] for r in res])
            rd = [r for r, k in zip(res, dmult) if k]
            DMa, DSa, DCa = (np.array([r[k] for r in rd]) for k in range(1, 4))
            tc = tc and len(rd[0]) == 7
            if tc:
                TMa, TSa, TCa = (np.array([r[k] for r in res]) for k in range(4, 7))
        else:
            LNa = np.array(pmap(pool, _target_sky, todo) if pool is not None else [target.sky(t) for t in todo])
        log(f"amis: sky maps done ({len(target.area)} pixels"
            f"{f', distance on {len(dkeep)} for {int((dmult > 0).sum())} members' if dist else ''})")
    finally:
        if pool is not None:
            pool.terminate()   # results are in (pmap exits hard on a dead worker)
    lzs = np.logaddexp.reduce(LNa + np.log(target.area), axis=1)
    lp = np.logaddexp.reduce(np.log(mult)[:, None] + LNa - lzs[:, None], axis=0)   # sum_i L_i / Z_i
    lp -= np.logaddexp.reduce(lp + np.log(target.area))
    if fine:
        out = lp[cidx]   # density on the coarse pixel, copied to its children in uniq
    else:
        parent = ipix >> (2 * (order - target.order))
        out = base + (lp - target.ln0)[parent]
    info = dict(theta_peak=thp, lnz_peak=lzp, n_opt=n_opt, samples=np.array(TH), log_w=lw, ess=ess, n_samples=len(Y),
                n_rounds=r + 1, n_draws=sum(n_dr), n_sky=len(uq_i), converged=ess >= ess_min)
    if dist:   # member i's pixel posterior x multiplicity: W[i, p] = dmult_i L_i(p) area_p / Z_i, on dkeep
        sel = dmult > 0
        Wd = np.exp(np.log(dmult[sel])[:, None] + LNa[sel][:, dkeep] - lzs[sel][:, None] + np.log(target.area[dkeep]))
        W = Wd
        W = np.where(np.isfinite(DMa) & np.isfinite(DSa) & np.isfinite(DCa), W, 0.0)
        DMa, DSa, DCa = (np.nan_to_num(a) for a in (DMa, DSa, DCa))
        wp = W.sum(0)
        m1p = (W * DMa).sum(0) / np.where(wp > 0, wp, 1)
        m2p = (W * (DSa ** 2 + DMa ** 2)).sum(0) / np.where(wp > 0, wp, 1)
        mean_c, sd_c = np.full(len(cu_m), np.nan), np.full(len(cu_m), np.nan)
        ok = wp > 0
        mean_c[dkeep[ok]], sd_c[dkeep[ok]] = m1p[ok], np.sqrt(np.maximum(m2p[ok] - m1p[ok] ** 2, 0.0))
        m1, m2 = (W * DMa).sum() / W.sum(), (W * (DSa ** 2 + DMa ** 2)).sum() / W.sum()
        info.update(dist_mean=mean_c[cidx].astype(np.float32), dist_sd=sd_c[cidx].astype(np.float32),
                    dist_post_mean=m1, dist_post_sd=np.sqrt(max(m2 - m1 ** 2, 0.0)),
                    dist_p_cum_true=(W * DCa).sum() / W.sum())
        if tc:
            Wt = np.exp(np.log(mult)[:, None] + LNa[:, dkeep] - lzs[:, None] + np.log(target.area[dkeep]))
            Wt = np.where(np.isfinite(TMa) & np.isfinite(TSa), Wt, 0.0)
            TMa, TSa, TCa = (np.nan_to_num(a) for a in (TMa, TSa, TCa))
            t1 = (Wt * TMa).sum() / Wt.sum()
            info.update(tc_post_mean=t1,
                        tc_post_sd=np.sqrt(max((Wt * (TSa ** 2 + (TMa - t1) ** 2)).sum() / Wt.sum(), 0.0)),
                        tc_p_cum_true=(Wt * TCa).sum() / Wt.sum())
    return out, info


def mp_pool(n_proc):
    if n_proc <= 1:
        return None
    import multiprocessing as mp
    return mp.get_context("fork").Pool(n_proc)


def pmap(pool, f, xs, timeout=7200.0):
    """pool.map with a timeout [s]. If a worker dies (e.g. killed for memory), Pool.map waits forever, and if it died
    holding the task-queue lock even pool.terminate() deadlocks. So on timeout kill the workers and exit hard (status 3):
    a cluster job then fails and is held instead of hanging (7 Dec 2026: ~40 Fig. 7 jobs hung for > 1 d)."""
    import multiprocessing as mp
    try:
        return pool.map_async(f, xs).get(timeout)
    except mp.TimeoutError:
        log(f"pmap: no result after {timeout:.0f} s (dead worker?); exiting")
        for w in pool._pool:
            w.kill()
        os._exit(3)


# ---------------------------------------------------------------- marginalization

class DistanceTable:
    """ln g_k(r, rho_min) = ln int_{rho_min}^inf rho^-(4+k) exp(-rho^2/2) I0(r rho) d rho, k = 0, 1, 2, on a
    (r, ln rho_min) grid, cached. g_0 is the distance-marginalized likelihood; g_1, g_2 give E[D], E[D^2]
    (D = D0 sqrt(P) / rho). Interpolated bilinearly inside the kernels; beyond r = R[-1] they add the asymptote
    r^2/2 - (4.5 + k) ln r. ln rho_min reaches ln 400 so that P(D <= D_true) = g_0(r, rho_true) / g_0(r, rho_min)
    is covered for any optimal SNR rho_true.
    """

    R = np.arange(0.0, 400.0001, 0.05)
    LRM = np.linspace(np.log(1e-4), np.log(400.0), 291)

    def __init__(self):
        path = CACHE / "distance_table.npz"
        if path.exists():
            z = np.load(path)
            if "lng1" in z and np.array_equal(z["R"], self.R) and np.array_equal(z["LRM"], self.LRM):
                self.lng, self.lng1, self.lng2 = z["lng"], z["lng1"], z["lng2"]
                return
        lr = np.linspace(np.log(1e-4), np.log(500.0), 6000)
        rho = np.exp(lr)
        out = np.empty((3, len(self.R), len(self.LRM)))
        for a, r in enumerate(self.R):
            l0 = -0.5 * rho ** 2 + r * rho + np.log(i0e(r * rho))
            for k in range(3):
                l = l0 - (3 + k) * lr                                           # d ln rho measure
                m = l.max()
                seg = 0.5 * (np.exp(l[1:] - m) + np.exp(l[:-1] - m)) * np.diff(lr)
                tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])     # int from rho_i to the top
                out[k, a] = m + np.log(np.maximum(np.interp(self.LRM, lr, tail), 1e-300))
        CACHE.mkdir(exist_ok=True)
        np.savez(path, lng=out[0], lng1=out[1], lng2=out[2], R=self.R, LRM=self.LRM)
        self.lng, self.lng1, self.lng2 = out


@njit(parallel=True, fastmath=True, cache=True)
def _marg_kernel(Q, R, X, M11, M22, M12, cs, lwc, psis, lng, dr, lrm0, dlrm, ln_xmin, ln_rmin, r_top):
    """ln sum over (cos i, psi, delta) of the phi- and D-marginalized likelihood, per pixel.

    In closed form in (c, psi), with a = ((1+c)/2)^2, b = ((1-c)/2)^2:
      |S|^2 = a^2 Q + b^2 R + 2ab Re(e^{4i psi} X),   X = B1 conj(B2)
      P     = a^2 M11 + b^2 M22 + 2ab Re(e^{-4i psi} M12)
    ln L = 1.5 ln P + ln g(|S|/sqrt(P), max(ln(sqrt(P) D0/D_MAX), ln RHO_MIN)).
    """
    n, nd = Q.shape
    nr, nl = lng.shape
    out = np.empty(n)
    lpsi = -np.log(len(psis)) - np.log(nd)
    for p in prange(n):
        m = -np.inf
        acc = 0.0
        for ic in range(len(cs)):
            a = ((1 + cs[ic]) / 2) ** 2
            b = ((1 - cs[ic]) / 2) ** 2
            for ip in range(len(psis)):
                e4 = np.exp(4j * psis[ip])
                P = a * a * M11[p] + b * b * M22[p] + 2 * a * b * (np.conj(e4) * M12[p]).real
                sqP = np.sqrt(P)
                lrm = max(np.log(sqP) + ln_xmin, ln_rmin)
                qq = min(max((lrm - lrm0) / dlrm, 0.0), nl - 1.000001)
                j = int(qq)
                s = qq - j
                base = 1.5 * np.log(P) + lwc[ic] + lpsi
                for k in range(nd):
                    S2 = a * a * Q[p, k] + b * b * R[p, k] + 2 * a * b * (e4 * X[p, k]).real
                    r = np.sqrt(max(S2, 0.0)) / sqP
                    pp = min(r / dr, nr - 1.000001)
                    i = int(pp)
                    t = pp - i
                    g = ((1 - t) * (1 - s) * lng[i, j] + t * (1 - s) * lng[i + 1, j]
                         + (1 - t) * s * lng[i, j + 1] + t * s * lng[i + 1, j + 1])
                    if r > r_top:
                        g += 0.5 * (r * r - r_top * r_top) - 4.5 * np.log(r / r_top)
                    v = base + g
                    if v > m:                                  # streaming log-sum-exp
                        acc = acc * np.exp(m - v) + 1.0
                        m = v
                    else:
                        acc += np.exp(v - m)
        out[p] = m + np.log(acc)
    return out


def _ln_rmin():
    return np.log(RHO_MIN) if RHO_MIN > 0 else -np.inf


def _marg(B, M, dtab, n):
    xc, wc = roots_legendre(n)
    psis = np.arange(n) * (0.5 * np.pi / n)
    B1, B2 = B[..., 0], B[..., 1]
    return _marg_kernel(np.abs(B1) ** 2, np.abs(B2) ** 2, B1 * np.conj(B2), M[:, 0, 0].real.copy(),
                        M[:, 1, 1].real.copy(), M[:, 0, 1].copy(), xc, np.log(wc / 2), psis, dtab.lng,
                        dtab.R[1] - dtab.R[0], dtab.LRM[0], dtab.LRM[1] - dtab.LRM[0], np.log(D0 / D_MAX),
                        _ln_rmin(), dtab.R[-1])


R_GAUSS = 10.0                                             # _dist_kernel: analytic distance CDF above this r


@njit(parallel=True, fastmath=True, cache=True)
def _dist_kernel(Q, R, X, M11, M22, M12, cs, lwc, psis, lng0, lng1, lng2, dr, lrm0, dlrm, ln_xmin, ln_rmin, ln_xcut,
                 r_top):
    """Per pixel, ln of the (cos i, psi, delta) sums of: Z (as _marg_kernel), Z E[D/D0], Z E[(D/D0)^2], and
    Z P(D <= D_cut), D_cut = D0 exp(-ln_xcut). Same quadrature as _marg_kernel; out (n, 4)."""
    n, nd = Q.shape
    nr, nl = lng0.shape
    out = np.empty((n, 4))
    lpsi = -np.log(len(psis)) - np.log(nd)
    for p in prange(n):
        m = np.full(4, -np.inf)
        acc = np.zeros(4)
        v = np.empty(4)
        for ic in range(len(cs)):
            a = ((1 + cs[ic]) / 2) ** 2
            b = ((1 - cs[ic]) / 2) ** 2
            for ip in range(len(psis)):
                e4 = np.exp(4j * psis[ip])
                P = a * a * M11[p] + b * b * M22[p] + 2 * a * b * (np.conj(e4) * M12[p]).real
                sqP = np.sqrt(P)
                lrm = max(np.log(sqP) + ln_xmin, ln_rmin)
                lrc = max(lrm, np.log(sqP) + ln_xcut)
                qq = min(max((lrm - lrm0) / dlrm, 0.0), nl - 1.000001)
                j = int(qq)
                s = qq - j
                qc = min(max((lrc - lrm0) / dlrm, 0.0), nl - 1.000001)
                jc = int(qc)
                sc = qc - jc
                base = 1.5 * np.log(P) + lwc[ic] + lpsi
                for k in range(nd):
                    S2 = a * a * Q[p, k] + b * b * R[p, k] + 2 * a * b * (e4 * X[p, k]).real
                    r = np.sqrt(max(S2, 0.0)) / sqP
                    pp = min(r / dr, nr - 1.000001)
                    i = int(pp)
                    t = pp - i
                    w00, w10, w01, w11 = (1 - t) * (1 - s), t * (1 - s), (1 - t) * s, t * s
                    g0 = w00 * lng0[i, j] + w10 * lng0[i + 1, j] + w01 * lng0[i, j + 1] + w11 * lng0[i + 1, j + 1]
                    g1 = w00 * lng1[i, j] + w10 * lng1[i + 1, j] + w01 * lng1[i, j + 1] + w11 * lng1[i + 1, j + 1]
                    g2 = w00 * lng2[i, j] + w10 * lng2[i + 1, j] + w01 * lng2[i, j + 1] + w11 * lng2[i + 1, j + 1]
                    gc = ((1 - t) * (1 - sc) * lng0[i, jc] + t * (1 - sc) * lng0[i + 1, jc]
                          + (1 - t) * sc * lng0[i, jc + 1] + t * sc * lng0[i + 1, jc + 1])
                    if r > r_top:
                        e = 0.5 * (r * r - r_top * r_top)
                        lr = np.log(r / r_top)
                        g0 += e - 4.5 * lr
                        g1 += e - 5.5 * lr
                        g2 += e - 6.5 * lr
                        gc += e - 4.5 * lr
                    if r >= R_GAUSS:
                        # P(rho >= rho_c) / P(rho >= rho_min) from the large-r form of the integrand,
                        # rho^-4.5 exp(-(rho - r)^2 / 2): Gaussian about its mode, error <= 0.003 for r >= 20. The
                        # table's ln rho_min grid (step 0.052) is coarser than the width ~1/r there and biases
                        # this ratio low (-0.06 at r = 40, -0.15 at r >= 80; found 4 Dec 2026).
                        mo = 0.5 * (r + np.sqrt(max(r * r - 18.0, 0.0)))
                        sg = np.sqrt(2.0 / (1.0 + 4.5 / (mo * mo)))
                        fr = math_erfc((np.exp(lrc) - mo) / sg) / math_erfc((np.exp(lrm) - mo) / sg)
                        gc = g0 + np.log(max(min(fr, 1.0), 1e-300))
                    v[0] = base + g0
                    v[1] = base + 0.5 * np.log(P) + g1
                    v[2] = base + np.log(P) + g2
                    v[3] = base + gc
                    for c in range(4):
                        if v[c] > m[c]:
                            acc[c] = acc[c] * np.exp(m[c] - v[c]) + 1.0
                            m[c] = v[c]
                        else:
                            acc[c] += np.exp(v[c] - m[c])
        for c in range(4):
            out[p, c] = m[c] + np.log(acc[c])
    return out


def distance_terms(B, M, dtab, d_cut, n=64):
    """Per pixel: posterior mean and sd of D [m] and P(D <= d_cut), given the pixel. B (n_pix, n_delta, 2)."""
    xc, wc = roots_legendre(n)
    psis = np.arange(n) * (0.5 * np.pi / n)
    B1, B2 = B[..., 0], B[..., 1]
    o = _dist_kernel(np.abs(B1) ** 2, np.abs(B2) ** 2, B1 * np.conj(B2), M[:, 0, 0].real.copy(),
                     M[:, 1, 1].real.copy(), M[:, 0, 1].copy(), xc, np.log(wc / 2), psis, dtab.lng, dtab.lng1,
                     dtab.lng2, dtab.R[1] - dtab.R[0], dtab.LRM[0], dtab.LRM[1] - dtab.LRM[0], np.log(D0 / D_MAX),
                     _ln_rmin(), np.log(D0 / d_cut), dtab.R[-1])
    am = _amp(B, M, d_cut, qmc=True)                        # high SNR: amplitude-space integral (see marginalize)
    use = am[:, 5] > 0
    o[use] = am[use, :4]
    mean = D0 * np.exp(o[:, 1] - o[:, 0])
    var = D0 ** 2 * np.exp(o[:, 2] - o[:, 0]) - mean ** 2
    return mean, np.sqrt(np.maximum(var, 0.0)), np.exp(np.minimum(o[:, 3] - o[:, 0], 0.0))


def distance_map(terms_fn, uniq, prob, dtab, d_true, p_keep=0.999, batch=512):
    """3-D map (BAYESTAR's per-pixel distance layer): posterior mean and sd of D per pixel (NaN outside the
    p_keep credible region), and the sky-marginal distance posterior: mean, sd and P(D <= d_true) (the distance
    P-P statistic). terms_fn(lam, beta) -> (B, M) as in chunk_terms."""
    idx = np.argsort(prob)[::-1]
    keep = np.sort(idx[:np.searchsorted(np.cumsum(prob[idx]), p_keep) + 1])
    mean, sd, cdf = (np.full(len(uniq), np.nan) for _ in range(3))
    lam, beta = uniq_lam_beta(uniq[keep])
    for a in range(0, len(keep), batch):
        sl = slice(a, a + batch)
        B, M = terms_fn(lam[sl], beta[sl])
        mean[keep[sl]], sd[keep[sl]], cdf[keep[sl]] = distance_terms(B, M, dtab, d_true)
    w = prob[keep] / prob[keep].sum()
    m1 = (w * mean[keep]).sum()
    m2 = (w * (sd[keep] ** 2 + mean[keep] ** 2)).sum()
    return dict(dist_mean=mean.astype(np.float32), dist_sd=sd.astype(np.float32), dist_post_mean=m1,
                dist_post_sd=np.sqrt(max(m2 - m1 ** 2, 0.0)), dist_p_cum_true=(w * cdf[keep]).sum())


# ---------------------------------------------------------------- high SNR: integrate in amplitude space
# At SNR >~ 50 the (cos i, psi) posterior is narrower than the quadrature nodes (width ~ 1/SNR vs node spacing ~0.03):
# the quadrature then records how close a node falls to the peak, and ln L jumps by O(100) between neighbouring pixels
# (found: SNR 170-950, last day; truth outside the 90% region in half the maps). There the likelihood is integrated
# over the two complex amplitudes a instead: ln L(a) = Re(a^T B) - a^H M a / 2 is Gaussian in a (4 real dimensions),
#     a_hat = M^-1 conj(B),  ln L(a_hat) = q / 2,  q = conj(B)^H M^-1 conj(B) (= SNR^2 at the peak),
# and the prior (D^2 dD, uniform cos i, psi, phi) has the density in a
#     pi(a) = 24 (D0/D_MAX)^3 / (pi^2 x^7 (1 - c^2)^3),  x = (sqrt|a1| + sqrt|a2|)^2 = D0/D,
#     c = (sqrt|a1| - sqrt|a2|) / (sqrt|a1| + sqrt|a2|) = cos i
# (Jacobian d^4a = x^3 (1-c^2)^3 / 8 dx dc dpsi dphi; (psi, phi) cover a's phases 4 times). Z = sum over delta of
# exp(q/2) (2 pi)^2 / det M E_N[pi(a) 1(support)], the expectation over the Gaussian by 3^4 Gauss-Hermite nodes.
# Same absolute normalization as the quadrature (whose kernel omits the factor 3 (D0/D_MAX)^3), so the two are mixed
# per pixel. Used where SNR_hat >= R_AMP and both |a_hat_j| >= 3 sd (face-on: the quadrature's Gauss-Legendre nodes
# cluster at cos i = +-1 and resolve it).
R_AMP = 40.0


def _gh_nodes():
    x, w = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)]), np.array([1 / 6, 2 / 3, 1 / 6])
    g = np.array(np.meshgrid(x, x, x, x, indexing="ij")).reshape(4, -1).T
    wg = np.array(np.meshgrid(w, w, w, w, indexing="ij")).reshape(4, -1).T.prod(1)
    return np.ascontiguousarray(g), np.log(wg)


@njit(parallel=True, cache=True)                           # no fastmath: empty integrals must stay -inf
def _amp_kernel(B, M, zn, lwn, ln_xmin, rho_min, ln_xcut, ln_pref, exact_cdf):
    """Per pixel: (ln Z, ln Z E[D/D0], ln Z E[(D/D0)^2], ln Z P(D <= D_cut), SNR_hat, usable) on the scale of
    _marg_kernel. B (n, nd, 2) complex, M (n, 2, 2) complex. zn, lwn: standard-normal nodes in 4-d and log weights.
    P(D <= D_cut): exact_cdf -> weighted fraction of nodes with x >= x_cut (for many nodes, e.g. _qmc_nodes);
    else a lognormal in x from the node mean and variance of ln x (biased low by ~0.1 at SNR ~100-150: 4 Dec 2026)."""
    n, nd, _ = B.shape
    out = np.empty((n, 6))
    K = len(lwn)
    for p in prange(n):
        m11, m22, m12 = M[p, 0, 0].real, M[p, 1, 1].real, M[p, 0, 1]
        det = m11 * m22 - (m12 * np.conj(m12)).real
        i11, i22, i12 = m22 / det, m11 / det, -m12 / det          # M^-1 (Hermitian)
        # real 4x4 covariance of (Re a1, Re a2, Im a1, Im a2): inverse of [[Re M, -Im M], [Im M, Re M]]
        #  = [[Re Mi, -Im Mi], [Im Mi, Re Mi]] with Mi = M^-1; Cholesky by hand (4x4)
        C = np.zeros((4, 4))
        C[0, 0], C[1, 1], C[2, 2], C[3, 3] = i11, i22, i11, i22
        C[0, 1] = C[1, 0] = i12.real
        C[2, 3] = C[3, 2] = i12.real
        C[0, 3] = -i12.imag
        C[3, 0] = C[0, 3]
        C[1, 2] = i12.imag
        C[2, 1] = C[1, 2]
        Lc = np.linalg.cholesky(C)
        sd1, sd2 = np.sqrt(2 * i11), np.sqrt(2 * i22)
        m = np.full(4, -np.inf)
        acc = np.zeros(4)
        best_q, best_k = -1.0, 0
        for k in range(nd):
            b1, b2 = np.conj(B[p, k, 0]), np.conj(B[p, k, 1])
            q = (np.conj(b1) * (i11 * b1 + i12 * b2) + np.conj(b2) * (np.conj(i12) * b1 + i22 * b2)).real
            if q > best_q:
                best_q, best_k = q, k
        b1, b2 = np.conj(B[p, best_k, 0]), np.conj(B[p, best_k, 1])
        ah1, ah2 = i11 * b1 + i12 * b2, np.conj(i12) * b1 + i22 * b2
        usable = 1.0 if (np.sqrt(best_q) >= R_AMP and abs(ah1) >= 3 * sd1 and abs(ah2) >= 3 * sd2) else 0.0
        lnorm = 2 * np.log(2 * np.pi) - np.log(det) + ln_pref
        for k in range(nd):
            b1, b2 = np.conj(B[p, k, 0]), np.conj(B[p, k, 1])
            a1, a2 = i11 * b1 + i12 * b2, np.conj(i12) * b1 + i22 * b2
            q = (np.conj(b1) * a1 + np.conj(b2) * a2).real
            if q < best_q - 200.0:
                continue
            # E_N over nodes of pi(a), pi(a)/x, pi(a)/x^2, and the mean/var of ln x (for the distance CDF)
            s0, s1, s2, sl, sl2, sc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            mx = -np.inf
            lpis = np.empty(K)
            lxs = np.empty(K)
            for j in range(K):
                y0 = Lc[0, 0] * zn[j, 0]
                y1 = Lc[1, 0] * zn[j, 0] + Lc[1, 1] * zn[j, 1]
                y2 = Lc[2, 0] * zn[j, 0] + Lc[2, 1] * zn[j, 1] + Lc[2, 2] * zn[j, 2]
                y3 = Lc[3, 0] * zn[j, 0] + Lc[3, 1] * zn[j, 1] + Lc[3, 2] * zn[j, 2] + Lc[3, 3] * zn[j, 3]
                c1 = a1 + (y0 + 1j * y2)
                c2 = a2 + (y1 + 1j * y3)
                r1, r2 = np.sqrt(abs(c1)), np.sqrt(abs(c2))
                lx = 2 * np.log(r1 + r2)
                one_c2 = 4 * r1 * r2 / (r1 + r2) ** 2
                rho2 = (m11 * abs(c1) ** 2 + m22 * abs(c2) ** 2 + 2 * (np.conj(c1) * m12 * c2).real)
                if lx < ln_xmin or rho2 < rho_min * rho_min or one_c2 <= 0.0:
                    lpis[j] = -np.inf
                else:
                    lpis[j] = lwn[j] - 7 * lx - 3 * np.log(one_c2)
                lxs[j] = lx
                if lpis[j] > mx:
                    mx = lpis[j]
            if mx == -np.inf:
                continue
            for j in range(K):
                w = np.exp(lpis[j] - mx)
                s0 += w
                s1 += w * np.exp(-lxs[j])
                s2 += w * np.exp(-2 * lxs[j])
                sl += w * lxs[j]
                sl2 += w * lxs[j] * lxs[j]
                if lxs[j] >= ln_xcut:
                    sc += w
            mu = sl / s0
            var = max(sl2 / s0 - mu * mu, 1e-30)
            if exact_cdf:
                cdf = sc / s0                                               # P(x >= x_cut) = P(D <= D_cut)
            else:
                cdf = 0.5 * math_erfc((ln_xcut - mu) / np.sqrt(2 * var))
            base = 0.5 * q + lnorm + mx + np.log(s0) - np.log(nd)
            v = np.array([base, base + np.log(s1 / s0), base + np.log(s2 / s0), base + np.log(max(cdf, 1e-300))])
            for c in range(4):
                if v[c] > m[c]:
                    acc[c] = acc[c] * np.exp(m[c] - v[c]) + 1.0
                    m[c] = v[c]
                else:
                    acc[c] += np.exp(v[c] - m[c])
        for c in range(4):
            out[p, c] = m[c] + np.log(acc[c]) if acc[c] > 0 else -np.inf
        out[p, 4] = np.sqrt(max(best_q, 0.0))
        out[p, 5] = usable
    return out


_QMC = None


def _qmc_nodes(m=12):
    """2^m scrambled-Sobol standard normals in 4-d (fixed seed), equal weights: the distance layer's nodes."""
    global _QMC
    if _QMC is None or len(_QMC[0]) != 2 ** m:
        from scipy.stats import qmc
        from scipy.special import ndtri
        u = qmc.Sobol(4, scramble=True, seed=20261204).random_base2(m)
        _QMC = (np.ascontiguousarray(ndtri(np.clip(u, 1e-12, 1 - 1e-12))), np.full(2 ** m, -m * np.log(2.0)))
    return _QMC


def _amp(B, M, d_cut=None, qmc=False):
    """_amp_kernel with this module's prior settings; d_cut [m] for the distance CDF (default D_MAX). qmc: 4096 Sobol
    nodes and the exact CDF (distance layer) instead of 3^4 Gauss-Hermite nodes and the lognormal (sky map)."""
    zn, lwn = _qmc_nodes() if qmc else _gh_nodes()
    ln_pref = np.log(24.0) - 2 * np.log(np.pi) - np.log(3.0)       # 24 (D0/D_MAX)^3 / pi^2 over 3 (D0/D_MAX)^3
    return _amp_kernel(np.ascontiguousarray(B), np.ascontiguousarray(M), zn, lwn, np.log(D0 / D_MAX), RHO_MIN,
                       np.log(D0 / (d_cut or D_MAX)), ln_pref, qmc)


def marginalize(B, M, dtab, n_nodes=64, n_coarse=16, margin=25.0):
    """ln L per pixel (n,), marginalized over phi, D, cos i, psi and the delta grid (uniform priors).

    B (n, n_delta, 2), M (n, 2, 2). Up to a pixel-independent constant. Pixels with SNR_hat >= R_AMP (not face-on):
    Gaussian integral over the amplitudes (_amp_kernel). Others: cos i Gauss-Legendre, psi trapezoid over one period
    (pi/2), n_nodes x n_nodes (64 x 64 changes the map by < 1e-4 vs 128 x 128 at SNR 12-33), in two passes:
    n_coarse x n_coarse everywhere, then n_nodes x n_nodes only where ln L > max - margin.
    """
    am = _amp(B, M)
    use = am[:, 5] > 0
    ln = np.empty(len(B))
    ln[use] = am[use, 0]
    lo = np.flatnonzero(~use)
    if len(lo):
        Bl, Ml = np.ascontiguousarray(B[lo]), np.ascontiguousarray(M[lo])
        if not n_coarse or n_coarse >= n_nodes:
            ln[lo] = _marg(Bl, Ml, dtab, n_nodes)
        else:
            lc = _marg(Bl, Ml, dtab, n_coarse)
            top = max(lc.max(), ln[use].max() if use.any() else -np.inf)
            keep = lc > top - margin
            if keep.any():
                lc[keep] = _marg(np.ascontiguousarray(Bl[keep]), Ml[keep], dtab, n_nodes)
            ln[lo] = lc
    return ln


def marginalize_delta(B, M, dtab, n_nodes=32):
    """ln L per pixel and arrival time (n, n_delta): marginalize() on each delta slice (phi, D, cos i, psi
    marginalized; no 1/n_delta). logsumexp over delta - ln n_delta reproduces marginalize() up to quadrature."""
    return np.stack([marginalize(np.ascontiguousarray(B[:, k:k + 1]), M, dtab, n_nodes=n_nodes, n_coarse=0)
                     for k in range(B.shape[1])], axis=1)


def tc_terms(B, M, dtab, ddet, taub, t_ref, t_cut):
    """Per pixel: mean and sd of the SSB merger time t_c = t_ref + delta_det - tau_bar(pixel) [s] and P(t_c <= t_cut),
    given the pixel (uniform prior on the delta_det grid). B (n, n_delta, 2), taub (n,) from Chunks.tau_bar."""
    ln = marginalize_delta(B, M, dtab)
    w = np.exp(ln - ln.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    t = t_ref + ddet[None, :] - taub[:, None]
    m = (w * t).sum(1)
    return m, np.sqrt(np.maximum((w * (t - m[:, None]) ** 2).sum(1), 0.0)), (w * (t <= t_cut)).sum(1)


def tc_map(ch, uniq, prob, dtab, ddet, t_ref, t_true=None, tmpl=None, p_keep=0.999, batch=512):
    """Merger-time posterior of a fixed-template map (the t_c analogue of distance_map): mean, sd and P(t_c <= t_true)
    (the t_c P-P statistic; t_true defaults to t_ref), mixing the per-pixel posteriors over the p_keep region."""
    idx = np.argsort(prob)[::-1]
    keep = np.sort(idx[:np.searchsorted(np.cumsum(prob[idx]), p_keep) + 1])
    lam, beta = uniq_lam_beta(uniq[keep])
    m, sd, c = (np.empty(len(keep)) for _ in range(3))
    for a in range(0, len(keep), batch):
        sl = slice(a, a + batch)
        B, M = chunk_terms(ch, lam[sl], beta[sl], ddet, tmpl=tmpl)
        m[sl], sd[sl], c[sl] = tc_terms(B, M, dtab, ddet, ch.tau_bar(lam[sl], beta[sl]), t_ref,
                                        t_ref if t_true is None else t_true)
    w = prob[keep] / prob[keep].sum()
    m1 = (w * m).sum()
    return dict(tc_post_mean=m1, tc_post_sd=np.sqrt((w * (sd ** 2 + (m - m1) ** 2)).sum()),
                tc_p_cum_true=(w * c).sum())


# ---------------------------------------------------------------- map summaries

def normalize(lnL):
    p = np.exp(lnL - lnL.max())
    return p / p.sum()


def area_stats(p, pix_area_deg2, true_pix):
    """90% credible area, 50% area, and searched area (deg^2) of the true pixel."""
    order = np.argsort(p)[::-1]
    cum = np.cumsum(p[order])
    a90 = (np.searchsorted(cum, 0.9) + 1) * pix_area_deg2
    a50 = (np.searchsorted(cum, 0.5) + 1) * pix_area_deg2
    rank = np.flatnonzero(order == true_pix)[0]
    return dict(a90=a90, a50=a50, searched=(rank + 1) * pix_area_deg2, p_cum_true=cum[rank])


# ---------------------------------------------------------------- adaptive multi-order sky maps (NUNIQ)

SR_TO_DEG2 = (180 / np.pi) ** 2


def uniq_order_ipix(uniq):
    """HEALPix order and NESTED pixel index of NUNIQ indices (uniq = 4 * 4^order + ipix)."""
    order = (np.floor(np.log2(uniq / 4) / 2)).astype(int)
    return order, uniq - 4 * 4 ** order


def uniq_lam_beta(uniq):
    import healpy as hp
    order, ipix = uniq_order_ipix(uniq)
    lam, beta = np.empty(len(uniq)), np.empty(len(uniq))
    for o in np.unique(order):
        m = order == o
        th, lam[m] = hp.pix2ang(2 ** o, ipix[m], nest=True)
        beta[m] = 0.5 * np.pi - th
    return lam, beta


def coarsen_uniq(uniq, lnl, n_pix=64, cl=0.999):
    """Pixel scale for the AMIS cloud: the finest order o at which the cl credible set of the map lnl (on uniq), with
    pixels finer than o merged into their order-o parents, has <= n_pix pixels. Returns (coarse uniq, index of each
    input pixel's coarse pixel)."""
    order, ipix = uniq_order_ipix(uniq)
    p = np.exp(lnl - lnl.max()) * uniq_area(uniq)
    for o in range(order.max(), -1, -1):
        oe = np.minimum(order, o)
        cu, idx = np.unique(4 * 4 ** oe + (ipix >> (2 * (order - oe))), return_inverse=True)
        pc = np.bincount(idx, p)
        srt = np.argsort(pc / uniq_area(cu))[::-1]
        if np.searchsorted(np.cumsum(pc[srt]) / pc.sum(), cl) + 1 <= n_pix:
            break
    return cu, idx


def uniq_area(uniq):
    """Pixel solid angle [sr]."""
    return 4 * np.pi / (12 * 4.0 ** uniq_order_ipix(uniq)[0])


def _refine(lnl_fn, uniq, lnl, max_order, eps, max_iter):
    """Split every pixel holding more than eps of the probability into its 4 NESTED children, up to max_order."""
    for _ in range(max_iter):
        lp = lnl + np.log(uniq_area(uniq))
        p = np.exp(lp - lp.max())
        p /= p.sum()
        split = np.flatnonzero((p > eps) & (uniq_order_ipix(uniq)[0] < max_order))
        if len(split) == 0:
            break
        children = (4 * uniq[split][:, None] + np.arange(4)[None]).ravel()
        keep = np.ones(len(uniq), bool)
        keep[split] = False
        uniq = np.concatenate([uniq[keep], children])
        lnl = np.concatenate([lnl[keep], lnl_fn(*uniq_lam_beta(children))])
    s = np.argsort(uniq)
    uniq, lnl = uniq[s], lnl[s]
    lp = lnl + np.log(uniq_area(uniq))
    p = np.exp(lp - lp.max())
    return uniq, lnl, p / p.sum()


def adaptive_map(lnl_fn, nside0=16, max_order=12, eps=3e-4, max_iter=16):
    """Multi-order sky map by adaptive refinement.

    lnl_fn(lam, beta) -> ln L (same additive constant for every call). Start with all pixels at nside0; then
    repeatedly split (into their 4 NESTED children) every pixel holding more than eps of the probability, up to
    max_order. No pixel then carries more than eps, which bounds the error of credible levels and areas whatever the
    map's size or shape (broad maps have narrow ridges that a size-based rule misses).
    Valid while the posterior is wider than a base pixel (SNR <~ 20-30); above that use sky_map.
    Returns uniq (sorted), ln L at the pixel centres, and the normalized probability per pixel.
    """
    o0 = int(np.log2(nside0))
    uniq = 4 * 4 ** o0 + np.arange(12 * 4 ** o0)
    return _refine(lnl_fn, uniq, lnl_fn(*uniq_lam_beta(uniq)), max_order, eps, max_iter)


def sky_map(terms_fn, dtab, snr, rho_ref=SKY_RHO_REF, p_drop=1e-12, **kw):
    """Sky map annealed in SNR: adaptive_map of the likelihood with B and M divided by T = (snr / rho_ref)^2 (the
    same signal at SNR rho_ref: broad enough for the base grid), then T lowered 4x per stage to 1; each stage
    re-evaluates the pixels holding more than p_drop of the previous stage's probability (the rest are dropped) and
    refines them. At high SNR the posterior is a thin ridge (width << a base pixel) whose base-pixel samples sit far
    down its slopes, so plain refinement follows whichever ridge a pixel centre happens to fall nearest (found: SNR >
    100, last day, truth outside the 90% region in half the maps). snr: the trigger's SNR (optimal SNR for
    injections); for snr <= rho_ref this is adaptive_map. terms_fn(lam, beta) -> (B, M)."""
    T = max((snr / rho_ref) ** 2, 1.0)
    def lnl_fn(t):
        def f(la, be):
            global RHO_MIN
            B, M = terms_fn(la, be)
            r0 = RHO_MIN
            RHO_MIN = r0 / np.sqrt(t)                      # the tempered signal's SNR cut scales with it
            try:
                return marginalize(B / t, M / t, dtab)
            finally:
                RHO_MIN = r0
        return f
    u, lnl, p = adaptive_map(lnl_fn(T), **kw)
    while T > 1.0:
        T = max(T / 4.0, 1.0)
        keep = p > p_drop
        u = u[keep]
        f = lnl_fn(T)
        u, lnl, p = _refine(f, u, f(*uniq_lam_beta(u)), kw.get("max_order", 12), kw.get("eps", 3e-4),
                            kw.get("max_iter", 16))
    return u, lnl, p


def moc_stats(uniq, prob, lam_true, beta_true):
    """90% and 50% areas, searched area (deg^2) and the credible level of the true position, multi-order map."""
    import healpy as hp
    area = uniq_area(uniq)
    idx = np.argsort(prob / area)[::-1]
    cum = np.cumsum(prob[idx])
    acum = np.cumsum(area[idx]) * SR_TO_DEG2
    order, ipix = uniq_order_ipix(uniq)
    hit = np.zeros(len(uniq), bool)
    for o in np.unique(order):
        tp = hp.ang2pix(2 ** o, 0.5 * np.pi - beta_true, lam_true, nest=True)
        hit |= (order == o) & (ipix == tp)
    r = np.flatnonzero(hit[idx])
    if len(r):
        searched, level = acum[r[0]], cum[r[0]]
    else:                                                  # truth in a region sky_map dropped (p < p_drop)
        searched, level = 4 * np.pi * SR_TO_DEG2, 1.0
    return dict(a90=acum[np.searchsorted(cum, 0.9)], a50=acum[np.searchsorted(cum, 0.5)], searched=searched,
                p_cum_true=level, n_pix=len(uniq), max_order=int(order.max()))


def flatten(uniq, prob, nside):
    """Probability per pixel of a single-resolution NESTED map (for plotting and comparisons)."""
    order, ipix = uniq_order_ipix(uniq)
    o = int(np.log2(nside))
    out = np.zeros(12 * nside ** 2)
    for oo in np.unique(order):
        m = order == oo
        if oo <= o:                                        # coarse pixel: spread over its descendants
            k = 4 ** (o - oo)
            np.add.at(out, (ipix[m][:, None] * k + np.arange(k)[None]).ravel(), np.repeat(prob[m] / k, k))
        else:                                              # fine pixel: add into its ancestor
            np.add.at(out, ipix[m] >> (2 * (oo - o)), prob[m])
    return out


def write_fits(path, uniq, prob, **header):
    """Multi-order sky map in the BAYESTAR/LIGO format (UNIQ, PROBDENSITY [sr^-1]); coordinates are ECLIPTIC."""
    from astropy.table import Table
    t = Table([uniq.astype(np.int64), prob / uniq_area(uniq)], names=["UNIQ", "PROBDENSITY"])
    t["PROBDENSITY"].unit = "sr-1"
    t.meta.update(PIXTYPE="HEALPIX", ORDERING="NUNIQ", COORDSYS="E", INDXSCHM="EXPLICIT",
                  MOCORDER=int(uniq_order_ipix(uniq)[0].max()), CREATOR="lisa-mbhb-ew phase1", **header)
    t.write(path, format="fits", overwrite=True)
