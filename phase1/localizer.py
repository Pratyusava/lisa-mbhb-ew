"""Phase 1 localizer: chunked-response sky likelihood (BAYESTAR-style) and the exact-response reference.

Signal model, (2,2) only, A and E (BBHx FD TDI-1 response, equal-arm orbits). For one sky (lam, beta), BBHx's
transfer function is linear in two complex amplitudes (checked to 1e-15):
    T_c(iota, psi, phi) = a1 F1_c + a2 F2_c,  F1 = T(iota=0, psi=phi=0),  F2 = T(iota=pi, psi=phi=0),
    a1 = ((1+cos i)/2)^2 exp(2i(phi-psi)),  a2 = ((1-cos i)/2)^2 exp(2i(phi+psi)).
BBHx's signal is conj(T A exp(i(Psi + phiR))), phiR = 2 pi f tau(t(f)) the LISA-SSB delay phase. Hence
    h_c(f) = sum_j beta_j G_jc(f),  G_jc = conj(F_jc) exp(-i phiR) h0,  h0 = A exp(-i Psi) at D0,
    beta = x exp(-2i phi) u(cos i, psi),  x = D0/D,  u = (((1+c)/2)^2 e^{2i psi}, ((1-c)/2)^2 e^{-2i psi}).
Likelihood with (d|h) = Re sum_j beta_j B_j and (h|h) = beta^H M beta:
    B_j = 4 df sum_{c,f} conj(d_c) G_jc / S_c,   M_ij = 4 df sum_{c,f} conj(G_ic) G_jc / S_c.
Marginalization (per pixel): phi analytic (Bessel I0; phi is a common phase), distance with p(D) ~ D^2 up to D_MAX
by a 2-D table, cos i (Gauss-Legendre) and psi (periodic trapezoid) by quadrature, arrival time on a grid.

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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from bbhx.utils.constants import YRSID_SI
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import A1TDISens, E1TDISens
from numba import njit, prange
from scipy.special import i0e, roots_legendre

DAY = 86400.0
GPC = 3.0856775814913673e25                                # m
D0 = 1.0 * GPC                                             # reference distance of the basis templates
D_MAX = 100.0 * GPC                                        # distance prior p(D) ~ D^2 on (0, D_MAX]
T_DATA = 1.0 * YRSID_SI                                    # data start T_DATA before merger; df = 1 / T_DATA
CACHE = Path(__file__).resolve().parent / "cache"
BATCH = 64                                                 # pixels per BBHx call in the exact reference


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
        h0, tf = self.model.chirp(s, f)
        keep = (tf <= t_end) & (tf >= t_start)
        self.f, self.h0, self.tf, self.df = f[keep], h0[keep], tf[keep], df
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
        self.w_snr = (self.W * np.abs(self.h0) ** 2).sum(0)  # sky-independent SNR^2 density of the chirp

    def snr(self):
        return np.sqrt((self.W * np.abs(self.h) ** 2).sum())

    def tau_bar(self, lam, beta):
        """SNR-weighted LISA-SSB delay (n,) at skies (lam, beta), from the full response."""
        _, phiR = self.model.transfer(self.f, self.tf, np.atleast_1d(lam), np.atleast_1d(beta))
        return (phiR / (2 * np.pi * self.f) * self.w_snr).sum(1) / self.w_snr.sum()


def delta_grid(ev, center=0.0, half_width=None, step=None):
    """Detector-frame arrival-time grid around center (the trigger's arrival time; for injections the true
    tau_bar), step width/3 and half-width 8 width, width = 1-sigma at fixed sky from the chirp's frequency spread."""
    w = ev.w_snr / ev.w_snr.sum()
    sig_f = np.sqrt((w * (ev.f - (w * ev.f).sum()) ** 2).sum())
    width = 1.0 / (2 * np.pi * sig_f * max(ev.snr(), 1.0))  # 1-sigma of delta_det at fixed sky
    step = step or width / 3
    half_width = half_width or 8 * width
    n = int(np.ceil(half_width / step))
    return center + np.arange(-n, n + 1) * step


# ---------------------------------------------------------------- likelihood terms per pixel

def exact_terms(ev, lam, beta, ddet):
    """B (n, n_delta, 2) and M (n, 2, 2) from the full time-dependent response at every bin."""
    n = len(lam)
    B, M = np.empty((n, len(ddet), 2), complex), np.empty((n, 2, 2), complex)
    E = np.exp(-2j * np.pi * ev.f[:, None] * ddet[None, :])   # (L, n_delta)
    w = ev.w_snr / ev.w_snr.sum()
    for a in range(0, n, BATCH):
        sl = slice(a, min(a + BATCH, n))
        F, phiR = ev.model.transfer(ev.f, ev.tf, lam[sl], beta[sl])
        tb = (phiR / (2 * np.pi * ev.f) * w).sum(1)                       # tau_bar per pixel
        G = np.conj(F) * (np.exp(-1j * phiR) * ev.h0)[None, None]          # (2 j, 2 c, nb, L)
        for j in range(2):
            Y = (ev.wd[:, None, :] * G[j]).sum(0) * np.exp(2j * np.pi * ev.f * tb[:, None])
            B[sl, :, j] = Y @ E
        M[sl] = np.einsum("cf,icnf,jcnf->nij", ev.W, np.conj(G), G)
    return B, M


@dataclass
class Chunks:
    """Chunks of one event: bin membership, SNR-weighted reference time t_k and frequency f_k, weights w_k, and the
    sky-independent z-series tables. Chunks with less than min_frac of the chirp's SNR^2 are dropped."""
    ev: Event
    length: float                                          # chunk length [s]; the last chunk ends at t_end
    min_frac: float = 1e-6                                 # drop chunks with less of the chirp's SNR^2

    def __post_init__(self):
        ev = self.ev
        t_end = ev.truth.t_ref - ev.lead
        k = np.floor((t_end - ev.tf) / self.length).astype(int)           # 0 = last chunk
        ks, tot = [], ev.w_snr.sum()
        for kk in np.unique(k):
            m = k == kk
            if ev.w_snr[m].sum() >= self.min_frac * tot:
                ks.append(np.flatnonzero(m))
        self.idx = ks
        w = [ev.w_snr[i] for i in ks]
        self.t_k = np.array([(wi * ev.tf[i]).sum() / wi.sum() for wi, i in zip(w, ks)])
        self.f_k = np.array([(wi * ev.f[i]).sum() / wi.sum() for wi, i in zip(w, ks)])
        self.w_k = np.array([wi.sum() for wi in w]) / tot

    def z_tables(self, x_lo, x_hi, acc=400):
        """Demodulated z_ck on uniform x grids: list of (x0, dx, y (2, nx)) per chunk."""
        ev, out = self.ev, []
        for i, fk in zip(self.idx, self.f_k):
            q = (ev.f[i] / fk) ** 2
            a = ev.wd[:, i] * q * ev.h0[i]                                 # (2, Li)
            bw = max(np.abs(ev.f[i] - fk).max(), 1e-12)
            nx = int(np.clip(np.ceil((x_hi - x_lo) * acc * bw), 2, 20000)) + 1
            x = np.linspace(x_lo, x_hi, nx)
            y = a @ np.exp(-2j * np.pi * (ev.f[i, None] - fk) * x[None, :])  # (2, nx)
            out.append((x_lo, x[1] - x[0], y))
        return out

    def s_ck(self):
        ev = self.ev
        return np.array([[(ev.W[c, i] * (ev.f[i] / fk) ** 4 * np.abs(ev.h0[i]) ** 2).sum() for c in range(2)]
                         for i, fk in zip(self.idx, self.f_k)])          # (K, 2)


def chunk_terms(ch, lam, beta, ddet):
    """B (n, n_delta, 2) and M (n, 2, 2) from the chunked, frozen response."""
    ev, n = ch.ev, len(lam)
    F, phiR = ev.model.transfer(ch.f_k, ch.t_k, lam, beta)                 # (2, 2, n, K), (n, K)
    tau = phiR / (2 * np.pi * ch.f_k)                                      # (n, K)
    tau_bar = (tau * ch.w_k).sum(1) / ch.w_k.sum()
    dx = tau - tau_bar[:, None]
    tabs = ch.z_tables(dx.min() + ddet.min() - 1.0, dx.max() + ddet.max() + 1.0)
    B = np.zeros((n, len(ddet), 2), complex)
    for k, (x0, h, y) in enumerate(tabs):
        x = dx[:, k, None] + ddet[None, :]                                 # (n, n_delta)
        p = (x - x0) / h
        i0 = np.clip(np.floor(p).astype(int), 0, y.shape[1] - 2)
        t = p - i0
        carrier = np.exp(-2j * np.pi * ch.f_k[k] * x)
        for c in range(2):
            z = ((1 - t) * y[c, i0] + t * y[c, i0 + 1]) * carrier
            for j in range(2):
                B[..., j] += np.conj(F[j, c, :, k])[:, None] * z
    s = ch.s_ck()                                                          # (K, 2)
    M = np.einsum("kc,icnk,jcnk->nij", s, F, np.conj(F))
    return B, M


# ---------------------------------------------------------------- marginalization

class DistanceTable:
    """ln g(r, rho_min) = ln int_{rho_min}^inf rho^-4 exp(-rho^2/2) I0(r rho) d rho on a (r, ln rho_min) grid, cached.

    Interpolated bilinearly inside _marg_kernel; beyond r = R[-1] the kernel adds the asymptote r^2/2 - 4.5 ln r.
    """

    R = np.arange(0.0, 400.0001, 0.05)
    LRM = np.linspace(np.log(1e-4), np.log(30.0), 241)

    def __init__(self):
        path = CACHE / "distance_table.npz"
        if path.exists():
            z = np.load(path)
            if "R" in z and np.array_equal(z["R"], self.R) and np.array_equal(z["LRM"], self.LRM):
                self.lng = z["lng"]
                return
        lr = np.linspace(np.log(1e-4), np.log(500.0), 6000)
        rho = np.exp(lr)
        lng = np.empty((len(self.R), len(self.LRM)))
        for a, r in enumerate(self.R):
            l = -3 * lr - 0.5 * rho ** 2 + r * rho + np.log(i0e(r * rho))         # d ln rho measure
            m = l.max()
            seg = 0.5 * (np.exp(l[1:] - m) + np.exp(l[:-1] - m)) * np.diff(lr)
            tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])         # int from rho_i to the top
            lng[a] = m + np.log(np.maximum(np.interp(self.LRM, lr, tail), 1e-300))
        CACHE.mkdir(exist_ok=True)
        np.savez(path, lng=lng, R=self.R, LRM=self.LRM)
        self.lng = lng


@njit(parallel=True, fastmath=True, cache=True)
def _marg_kernel(Q, R, X, M11, M22, M12, cs, lwc, psis, lng, dr, lrm0, dlrm, ln_xmin, r_top):
    """ln sum over (cos i, psi, delta) of the phi- and D-marginalized likelihood, per pixel.

    In closed form in (c, psi), with a = ((1+c)/2)^2, b = ((1-c)/2)^2:
      |S|^2 = a^2 Q + b^2 R + 2ab Re(e^{4i psi} X),   X = B1 conj(B2)
      P     = a^2 M11 + b^2 M22 + 2ab Re(e^{-4i psi} M12)
    ln L = 1.5 ln P + ln g(|S|/sqrt(P), ln(sqrt(P) D0/D_MAX)).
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
                lrm = np.log(sqP) + ln_xmin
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


def marginalize(B, M, dtab, n_cos=64, n_psi=64):
    """ln L per pixel (n,), marginalized over phi, D, cos i, psi and the delta grid (uniform priors).

    B (n, n_delta, 2), M (n, 2, 2). Up to a pixel-independent constant. cos i: Gauss-Legendre; psi: trapezoid
    over one period (pi/2) of the integrand. 64 x 64 nodes change the map by < 1e-4 vs 128 x 128 (SNR 12-33).
    """
    xc, wc = roots_legendre(n_cos)
    psis = np.arange(n_psi) * (0.5 * np.pi / n_psi)
    B1, B2 = B[..., 0], B[..., 1]
    return _marg_kernel(np.abs(B1) ** 2, np.abs(B2) ** 2, B1 * np.conj(B2), M[:, 0, 0].real.copy(),
                        M[:, 1, 1].real.copy(), M[:, 0, 1].copy(), xc, np.log(wc / 2), psis, dtab.lng,
                        dtab.R[1] - dtab.R[0], dtab.LRM[0], dtab.LRM[1] - dtab.LRM[0], np.log(D0 / D_MAX),
                        dtab.R[-1])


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
