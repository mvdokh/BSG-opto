"""Two Complementary Figures on Generating 6-8 Hz Oscillations in Balanced Dale-Law Networks.

Produces two focused publication figures inside results/frequency_mechanisms/:
  1. BSG_parameter_sweeps.{pdf,png} (+ BSG_parameter_sweeps_caption.md):
     Clean 2x3 grid of continuous parameter sweeps (n = 20 seeds/point, constant OU noise
     sigma_V = 0.40) showing peak oscillation frequency against the grey 6-8 Hz target band:
       a: Network size N (100-800)
       b: Connectivity C (0.05-0.60)
       c: Transfer gain (1.0-3.5)
       d: Coupling strength W_rad (0.8-3.5)
       e: Time constant tau_V (50 -> 3 ms): Random W vs. Rotational Dale W
       f: Rotational phase shift psi (0 -> 72 deg): tau_V = 18 ms vs. tau_V = 50 ms

  2. BSG_6_8Hz_oscillators.{pdf,png} (+ BSG_6_8Hz_oscillators_caption.md):
     Dedicated comparison of alternative circuit architectures for generating a 6-8 Hz
     balanced Dale-law oscillator:
       a: 1-s forward-sloping (top-left -> bottom-right) rasters of the 4 100%-reliable routes
       b: Polar E/I phase distributions (sync burst vs. 3-step cycle vs. uniform ring)
       c: Normalized population power spectra (0-14 Hz) with grey 6-8 Hz target band
       d: Seed-by-seed frequency lock across all 8 candidate mechanisms (n = 30 seeds each)
       e: Trade-off map: Target-band reliability (% in 6-8 Hz) vs. Phase entropy H
"""
from __future__ import annotations

import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed

if 'numba' not in sys.modules:
    _nb = types.ModuleType('numba')
    _nb.njit = lambda *a, **k: (a[0] if (len(a) == 1 and callable(a[0])) else (lambda f: f))
    _nb.prange = range
    sys.modules['numba'] = _nb
for _m in ('astropy', 'astropy.stats', 'astropy.stats.circstats'):
    if _m not in sys.modules:
        _mod = types.ModuleType(_m)
        if _m.endswith('circstats'):
            _mod.circcorrcoef = _mod.circmean = _mod.circstd = lambda *a, **k: None
        sys.modules[_m] = _mod

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
_BSG = os.path.join(_REPO, 'BSG')
if _BSG not in sys.path:
    sys.path.insert(0, _BSG)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from spinalsim import generate_W_dale_by_radius
from bsg_opto.licking import generate_W_licking
from bsg_opto.experiments.opto_threshold_figure import configure_publication_style, add_panel_label_xy

DESCRIPTION = 'Generate parameter-sweep and 6-8 Hz oscillator architecture comparison figures.'
RESULTS_DIR = os.path.join(_REPO, 'results')
DEFAULT_OUT = os.path.join(RESULTS_DIR, 'frequency_mechanisms')


def add_args(p):
    p.add_argument('--n-seeds', type=int, default=20, help='Seeds per sweep point (alternatives use 30)')
    p.add_argument('--out-dir', default=DEFAULT_OUT)
    p.add_argument('--plot-only', action='store_true')
    p.add_argument('--recompute', action='store_true')


# =============================================================================
# 1. Weight Generators & Unified Constant-Noise BSG Simulator
# =============================================================================
def generate_W_kphase_dale(
    K: int = 3, N: int = 300, C: float = 0.15, W_bulk: float = 0.58,
    alpha: float = 0.68, psi_deg: float = 40.0, seed: int = 1,
) -> np.ndarray:
    """K-cluster discrete cyclic Dale-law network with exact row-sum balance (W @ 1 = 0)."""
    rng = np.random.default_rng(seed)
    Ne = N // 2
    Ni = N - Ne
    W = np.zeros((N, N), dtype=np.float64)
    w0 = W_bulk / np.sqrt(C * (1.0 - C) * N)
    ne = int(round(C * Ne))
    ni = int(round(C * Ni))
    th_E = (2.0 * np.pi / K) * (np.arange(Ne) % K)
    th_I = (2.0 * np.pi / K) * (np.arange(Ni) % K)
    th = np.concatenate([th_E, th_I])
    psi = np.deg2rad(psi_deg)
    for i in range(N):
        pe = np.clip(1.0 + alpha * np.cos(th[i] - th_E - psi), 0.02, None)
        pe /= pe.sum()
        W[i, rng.choice(Ne, size=ne, replace=False, p=pe)] = w0
        pi = np.clip(1.0 - alpha * np.cos(th[i] - th_I - psi), 0.02, None)
        pi /= pi.sum()
        W[i, Ne + rng.choice(Ni, size=ni, replace=False, p=pi)] = -w0
    return W


def simulate_mechanism_batch(
    W_batch: np.ndarray,
    tau_V: float = 50.0,
    dt: float = 1.0,
    D: float = 20.0,
    gain: float = 1.2,
    t_total_ms: float = 5500.0,
    burn_ms: float = 1500.0,
    tau_E: float | None = None,
    tau_I: float | None = None,
    adapt_beta: float = 0.0,
    tau_a: float = 80.0,
    delay_I_ms: float = 0.0,
    seed_noise: int = 0,
    return_example: bool = False,
) -> dict:
    """Vectorized BSG simulator across a batch of (B, N, N) networks with constant OU noise (sigma_V = 0.40)."""
    B, N, _ = W_batch.shape
    Ne = N // 2
    n_steps = int(round(t_total_ms / dt))
    n_burn = int(round(burn_ms / dt))
    rec_stride = max(1, int(round(2.0 / dt)))  # 500 Hz sampling (2 ms)
    n_rec = (n_steps - n_burn) // rec_stride

    if tau_E is not None and tau_I is not None:
        tau_vec = np.empty((1, N), dtype=np.float32)
        tau_vec[0, :Ne] = tau_E
        tau_vec[0, Ne:] = tau_I
    else:
        tau_vec = np.full((1, N), tau_V, dtype=np.float32)

    dt_f = np.float32(dt)
    inv_tau = dt_f / tau_vec
    noise_scale = (0.40 * np.sqrt(2.0 * tau_vec / dt)).astype(np.float32)

    dI_steps = int(round(delay_I_ms / dt))
    if dI_steps > 0:
        WE_T = np.ascontiguousarray(W_batch[:, :, :Ne].transpose(0, 2, 1), dtype=np.float32)
        WI_T = np.ascontiguousarray(W_batch[:, :, Ne:].transpose(0, 2, 1), dtype=np.float32)
        RI_buf = np.zeros((dI_steps + 1, B, N - Ne), dtype=np.float32)
        bi = 0
    else:
        W_T = np.ascontiguousarray(W_batch.transpose(0, 2, 1), dtype=np.float32)

    V = np.zeros((B, N), dtype=np.float32)
    R = np.zeros((B, N), dtype=np.float32)
    A = np.zeros((B, N), dtype=np.float32)
    rng = np.random.default_rng(20250 + seed_noise)
    gn = np.float32(gain)
    Df = np.float32(D)
    a_dec = np.float32(dt / tau_a) if adapt_beta > 0 else np.float32(0.0)
    bf = np.float32(adapt_beta)

    rec = np.empty((B, N, n_rec), dtype=np.float32)
    rp = 0

    for t in range(n_steps):
        if dI_steps > 0:
            RI_del = RI_buf[(bi - dI_steps) % (dI_steps + 1)]
            I_rec = np.einsum('bn,bnm->bm', R[:, :Ne], WE_T) + np.einsum('bn,bnm->bm', RI_del, WI_T)
        else:
            I_rec = np.einsum('bn,bnm->bm', R, W_T)
        I_tot = I_rec + Df + noise_scale * rng.standard_normal((B, N), dtype=np.float32)
        if adapt_beta > 0:
            I_tot = I_tot - A
        V = V + inv_tau * (-V + I_tot)
        x = V - np.float32(20.0)
        R = np.float32(20.0) + np.where(
            x <= 0.0,
            np.float32(20.0) * np.tanh(gn * x / np.float32(20.0)),
            np.float32(50.0) * np.tanh(gn * x / np.float32(50.0)),
        )
        if adapt_beta > 0:
            A = A + a_dec * (-A + bf * R)
        if dI_steps > 0:
            bi = (bi + 1) % (dI_steps + 1)
            RI_buf[bi] = R[:, Ne:]
        if t >= n_burn and (t - n_burn) % rec_stride == 0 and rp < n_rec:
            rec[:, :, rp] = R
            rp += 1

    osc_sd = rec.std(axis=2).mean(axis=1).astype(np.float64)
    fs = 1000.0 / (rec_stride * dt)
    win = np.hanning(n_rec).astype(np.float32)[None, None, :]
    nfft = n_rec * 4
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    band = (freqs >= 0.15) & (freqs <= 25.0)
    fb = freqs[band]

    rec_c = (rec - rec.mean(axis=2, keepdims=True)) * win
    F = np.fft.rfft(rec_c, n=nfft, axis=2)[:, :, band]
    psd = np.mean(np.abs(F) ** 2, axis=1)
    pk = psd.argmax(axis=1)
    peak_freq = fb[pk].astype(np.float64)

    phase_ent = np.zeros(B, dtype=np.float64)
    for b in range(B):
        k = pk[b]
        z = F[b, :, k]
        amp = np.abs(z)
        ok = amp > (0.10 * amp.max())
        if ok.sum() > 5:
            ang = np.angle(z[ok])
            h, _ = np.histogram(ang, bins=12, range=(-np.pi, np.pi))
            p = h[h > 0] / float(h.sum())
            phase_ent[b] = float(-np.sum(p * np.log(p)) / np.log(12.0))

    out = dict(osc_sd=osc_sd, peak_freq=peak_freq, phase_ent=phase_ent)
    if return_example:
        z0 = F[0, :, pk[0]]
        # Forward-time phase: peak time ~ angle(conj(z0)) so waves slope TOP-LEFT -> BOTTOM-RIGHT (\)
        t_phase = np.mod(np.angle(np.conj(z0)), 2.0 * np.pi)
        ord_e = np.argsort(t_phase[:Ne])
        ord_i = Ne + np.argsort(t_phase[Ne:])
        order = np.concatenate([ord_e, ord_i])
        out['ex_R'] = rec[0, order, :500].astype(np.float32)
        out['ex_Ne'] = Ne
        out['ex_freq'] = float(peak_freq[0])
        out['ex_pent'] = float(phase_ent[0])
        # Save polar phases (re-centered to mean E phase = 0 for clean visual alignment) and 0-15 Hz PSD
        e_mean_ang = np.angle(np.mean(np.exp(1j * t_phase[:Ne])))
        ph_rel = np.mod(t_phase - e_mean_ang, 2.0 * np.pi)
        out['ex_ph_E'] = ph_rel[:Ne].astype(np.float32)
        out['ex_ph_I'] = ph_rel[Ne:].astype(np.float32)
        m15 = fb <= 15.0
        p0 = psd[0, m15]
        out['ex_psd_f'] = fb[m15].astype(np.float32)
        out['ex_psd_p'] = (p0 / max(float(p0.max()), 1e-12)).astype(np.float32)
    return out


# =============================================================================
# 2. Run Sweeps & Example Architecture Details (Cached)
# =============================================================================
def _summarize_sweep(res_list: list[dict]):
    sd = np.stack([r['osc_sd'] for r in res_list], axis=0)
    pf = np.stack([r['peak_freq'] for r in res_list], axis=0)
    pe = np.stack([r['phase_ent'] for r in res_list], axis=0)
    return sd, pf, pe


def _compute_example_details() -> dict:
    """Compute polar phases and normalized PSDs for the 4 100%-reliable 6-8 Hz architectures."""
    t0 = time.time()
    specs = [
        ('asym_tau', generate_W_dale_by_radius(200, 0.10, 0.5, 1.0, 1.0, 1),
         dict(tau_E=12.0, tau_I=55.0, dt=0.5, D=20.0), 730),
        ('cyclic_3', generate_W_kphase_dale(3, 300, 0.15, 0.58, 0.68, 40.0, 1),
         dict(tau_V=18.0, dt=1.0, D=20.0), 750),
        ('steep_50', generate_W_licking(500, 0.20, 0.5, 1.0, 0.55, 0.85, 68.0, 1),
         dict(tau_V=50.0, dt=1.0, D=20.0), 760),
        ('licking',  generate_W_licking(300, 0.15, 0.5, 1.0, 0.58, 0.68, 40.0, 1),
         dict(tau_V=18.0, dt=1.0, D=20.0), 770),
    ]
    extra = {}
    for akey, W1, kw, snoise in specs:
        res = simulate_mechanism_batch(W1[None, :, :], t_total_ms=6000.0, burn_ms=2000.0,
                                       seed_noise=snoise, return_example=True, **kw)
        extra[f'ex_R_{akey}'] = res['ex_R']
        extra[f'ex_Ne_{akey}'] = np.int32(res['ex_Ne'])
        extra[f'ex_freq_{akey}'] = np.float64(res['ex_freq'])
        extra[f'ex_pent_{akey}'] = np.float64(res['ex_pent'])
        extra[f'ex_ph_E_{akey}'] = res['ex_ph_E']
        extra[f'ex_ph_I_{akey}'] = res['ex_ph_I']
        extra[f'ex_psd_f_{akey}'] = res['ex_psd_f']
        extra[f'ex_psd_p_{akey}'] = res['ex_psd_p']
    print(f'[osc] Computed polar phases & PSDs for 4 architectures ({time.time() - t0:.1f}s)', flush=True)
    return extra


def _compute_alpha_tau_psi_cube(n_seeds: int = 12) -> dict:
    """Compute fine-binned 3D (alpha x psi x tau_V) frequency & rhythmicity cube.

    Uses Heun (RK2) integration on the deterministic drift with exact OU noise
    variance per step to eliminate Euler high-frequency destabilization at small
    tau_V (8-14 ms), and batches all 15 tau_V values per (alpha, psi, seed) via
    (N, N) @ (N, n_tau) BLAS GEMM.
    """
    t0 = time.time()
    alpha_vals = np.array([0.00, 0.50, 0.68, 0.90], dtype=np.float64)
    psi_vals   = np.arange(0.0, 75.0, 5.0, dtype=np.float64)          # 15 fine 5-deg bins: 0..70 deg
    tau_vals   = np.array([50, 47, 44, 41, 38, 35, 32, 29, 26, 23, 20, 17, 14, 11, 8], dtype=np.float64)  # 15 fine 3-ms bins
    n_a, n_p, n_t = alpha_vals.size, psi_vals.size, tau_vals.size

    cube_freq = np.full((n_a, n_p, n_t), np.nan, dtype=np.float64)
    cube_rhy  = np.zeros((n_a, n_p, n_t), dtype=np.float64)
    cube_in68 = np.zeros((n_a, n_p, n_t), dtype=np.float64)

    dt = 0.5  # 0.5 ms step with Heun RK2 -> amplitude error < 1e-4 even at tau_V = 8 ms
    n_steps = int(round(4500.0 / dt))   # 4.5 s total
    n_burn  = int(round(1500.0 / dt))   # 1.5 s burn-in -> 3.0 s steady state
    rec_stride = int(round(2.0 / dt))   # 500 Hz sampling (2 ms, Nyquist = 250 Hz)
    n_rec = (n_steps - n_burn) // rec_stride
    win = np.hanning(n_rec).astype(np.float32)[None, None, :]
    nfft = n_rec * 4
    freqs = np.fft.rfftfreq(nfft, d=2e-3)
    band = (freqs >= 0.15) & (freqs <= 60.0)  # well above ~33 Hz max at (alpha=0.90, psi=60, tau=8 ms)
    fb = freqs[band]

    h = (dt / tau_vals).astype(np.float32)[None, :]                                       # (1, n_t)
    half_h = (0.5 * dt / tau_vals).astype(np.float32)[None, :]                            # (1, n_t)
    dW_std = (0.40 * np.sqrt(1.0 - np.exp(-2.0 * dt / tau_vals))).astype(np.float32)[None, :]  # exact OU step SD

    f20 = np.float32(20.0)
    f50 = np.float32(50.0)
    fg  = np.float32(1.2)
    inv20 = np.float32(1.2 / 20.0)
    inv50 = np.float32(1.2 / 50.0)

    def _run_slice_seeds(W_list: list[np.ndarray], seed_base: int):
        """Simulate len(W_list) networks x all n_t tau_V columns simultaneously."""
        N = W_list[0].shape[0]
        sub = np.arange(0, N, max(1, N // 60))  # 60 evenly-spaced phase samples for exact PSD
        sds_all = np.empty((len(W_list), n_t), dtype=np.float64)
        pfs_all = np.empty((len(W_list), n_t), dtype=np.float64)
        for s_i, W in enumerate(W_list):
            Wf = W.astype(np.float32)
            rng = np.random.default_rng(seed_base + s_i)
            V = np.zeros((N, n_t), dtype=np.float32)
            R = np.zeros((N, n_t), dtype=np.float32)
            sR = np.zeros((N, n_t), dtype=np.float64)
            sR2 = np.zeros((N, n_t), dtype=np.float64)
            rec = np.empty((sub.size, n_t, n_rec), dtype=np.float32)
            rp = 0
            for t in range(n_steps):
                dW = dW_std * rng.standard_normal((N, n_t), dtype=np.float32)
                k1 = Wf @ R + f20 - V
                Vp = V + h * k1 + dW
                xp = Vp - f20
                Rp = f20 + np.where(xp <= 0.0, f20 * np.tanh(inv20 * xp), f50 * np.tanh(inv50 * xp))
                k2 = Wf @ Rp + f20 - Vp
                V = V + half_h * (k1 + k2) + dW
                x = V - f20
                R = f20 + np.where(x <= 0.0, f20 * np.tanh(inv20 * x), f50 * np.tanh(inv50 * x))
                if t >= n_burn:
                    sR += R
                    sR2 += R.astype(np.float64) ** 2
                    if (t - n_burn) % rec_stride == 0 and rp < n_rec:
                        rec[:, :, rp] = R[sub]
                        rp += 1
            n_st = float(n_steps - n_burn)
            mR = sR / n_st
            sds_all[s_i] = np.sqrt(np.maximum(sR2 / n_st - mR ** 2, 0.0)).mean(axis=0)
            rc = (rec - rec.mean(axis=2, keepdims=True)) * win
            psd = np.mean(np.abs(np.fft.rfft(rc, n=nfft, axis=2)[:, :, band]) ** 2, axis=0)  # (n_t, n_fb)
            pfs_all[s_i] = fb[psd.argmax(axis=1)]
        return sds_all, pfs_all

    print(f'[cube] Simulating {n_a}x{n_p}x{n_t} (alpha x psi x tau_V) fine grid (Heun RK2, n={n_seeds} seeds)...', flush=True)
    for ai, al in enumerate(alpha_vals):
        if al == 0.0:
            # Purely random Dale W (independent of psi): simulate once with 24 seeds for smooth baseline
            W_rand = [generate_W_dale_by_radius(200, 0.10, 0.5, 1.0, 1.0, s + 1) for s in range(24)]
            sds, pfs = _run_slice_seeds(W_rand, 9000)
            rhy = sds >= 2.0
            in68 = rhy & (pfs >= 6.0) & (pfs <= 8.0)
            f_row = np.array([pfs[rhy[:, c], c].mean() if rhy[:, c].sum() >= 2 else np.nan for c in range(n_t)])
            cube_freq[ai, :, :] = f_row[None, :]
            cube_rhy[ai, :, :]  = rhy.mean(axis=0)[None, :]
            cube_in68[ai, :, :] = in68.mean(axis=0)[None, :]
            print(f'  alpha={al:.2f} (Random W): f(50->8 ms)={f_row[0]:.2f}->{f_row[-1]:.2f} Hz, '
                  f'rhy_min={rhy.mean(axis=0).min():.2f}', flush=True)
            continue

        for pi, pv in enumerate(psi_vals):
            n_s_row = 24 if pv == 0.0 else n_seeds
            W_list = [generate_W_licking(300, 0.15, 0.5, 1.0, 0.58, float(al), float(pv), s + 1)
                      for s in range(n_s_row)]
            sds, pfs = _run_slice_seeds(W_list, 10000 + ai * 1000 + pi * 20)
            rhy = sds >= 2.0
            in68 = rhy & (pfs >= 6.0) & (pfs <= 8.0)
            cube_rhy[ai, pi, :]  = rhy.mean(axis=0)
            cube_in68[ai, pi, :] = in68.mean(axis=0)
            for c in range(n_t):
                if rhy[:, c].sum() >= 2:
                    cube_freq[ai, pi, c] = float(pfs[rhy[:, c], c].mean())
        print(f'  alpha={al:.2f} finished ({time.time() - t0:.1f}s)', flush=True)

    print(f'[cube] Completed 3D (alpha x psi x tau_V) grid in {time.time() - t0:.1f}s', flush=True)
    return dict(
        cube_alpha=alpha_vals,
        cube_psi=psi_vals,
        cube_tau=tau_vals,
        cube_freq=cube_freq,
        cube_rhy=cube_rhy,
        cube_in68=cube_in68,
        cube_version=np.int32(2),
    )


def _sim_3d_voxel_pair(task: tuple) -> tuple:
    """Top-level multiprocessing worker for one (alpha_i, psi_i) row across all 20 tau_V bins."""
    ai, pi, al, pv, tau_vals, n_seeds = task
    n_t = tau_vals.size
    dt = 0.75  # 0.75 ms with Heun RK2 -> |G|-1 < 1.3e-4 even at tau_V = 8 ms
    n_steps = int(round(3750.0 / dt))   # 3.75 s total (5,000 steps)
    n_burn  = int(round(1500.0 / dt))   # 1.50 s burn-in -> 2.25 s steady state
    rec_stride = 4                      # 3.0 ms sampling (333.3 Hz, Nyquist = 166.7 Hz)
    n_rec = (n_steps - n_burn) // rec_stride
    win = np.hanning(n_rec).astype(np.float32)[None, None, :]
    nfft = n_rec * 4
    freqs = np.fft.rfftfreq(nfft, d=dt * rec_stride * 1e-3)
    band = (freqs >= 0.15) & (freqs <= 60.0)
    fb = freqs[band]

    h = (dt / tau_vals).astype(np.float32)[None, :]
    hh = (0.5 * dt / tau_vals).astype(np.float32)[None, :]
    dW_std = (0.40 * np.sqrt(1.0 - np.exp(-2.0 * dt / tau_vals))).astype(np.float32)[None, :]

    f20 = np.float32(20.0)
    f50 = np.float32(50.0)
    i20 = np.float32(1.2 / 20.0)
    i50 = np.float32(1.2 / 50.0)

    N = 300
    sub = np.arange(0, N, 5)  # 60 evenly-spaced phase neurons
    n_s = 16 if pv == 0.0 else n_seeds
    sds = np.empty((n_s, n_t), dtype=np.float64)
    pfs = np.empty((n_s, n_t), dtype=np.float64)
    seed_base = 50000 + ai * 2000 + pi * 50

    for s_i in range(n_s):
        Wf = generate_W_licking(N, 0.15, 0.5, 1.0, 0.58, float(al), float(pv), s_i + 1).astype(np.float32)
        rng = np.random.default_rng(seed_base + s_i)
        V = np.zeros((N, n_t), dtype=np.float32)
        R = np.zeros((N, n_t), dtype=np.float32)
        sR = np.zeros((N, n_t), dtype=np.float64)
        sR2 = np.zeros((N, n_t), dtype=np.float64)
        rec = np.empty((sub.size, n_t, n_rec), dtype=np.float32)
        rp = 0
        for t in range(n_steps):
            dW = dW_std * rng.standard_normal((N, n_t), dtype=np.float32)
            k1 = Wf @ R + f20 - V
            Vp = V + h * k1 + dW
            xp = Vp - f20
            m = xp <= 0.0
            Rp = f20 + np.where(m, f20, f50) * np.tanh(np.where(m, i20, i50) * xp)
            k2 = Wf @ Rp + f20 - Vp
            V = V + hh * (k1 + k2) + dW
            x = V - f20
            m = x <= 0.0
            R = f20 + np.where(m, f20, f50) * np.tanh(np.where(m, i20, i50) * x)
            if t >= n_burn:
                sR += R
                sR2 += R.astype(np.float64) ** 2
                if (t - n_burn) % rec_stride == 0 and rp < n_rec:
                    rec[:, :, rp] = R[sub]
                    rp += 1
        n_st = float(n_steps - n_burn)
        mR = sR / n_st
        sds[s_i] = np.sqrt(np.maximum(sR2 / n_st - mR ** 2, 0.0)).mean(axis=0)
        rc = (rec - rec.mean(axis=2, keepdims=True)) * win
        psd = np.mean(np.abs(np.fft.rfft(rc, n=nfft, axis=2)[:, :, band]) ** 2, axis=0)
        pfs[s_i] = fb[psd.argmax(axis=1)]

    rhy = sds >= 2.0
    in68 = rhy & (pfs >= 6.0) & (pfs <= 8.0)
    rhy_row = rhy.mean(axis=0)
    in68_row = in68.mean(axis=0)
    freq_row = np.full(n_t, np.nan, dtype=np.float64)
    for c in range(n_t):
        if rhy[:, c].sum() >= 2:
            freq_row[c] = float(pfs[rhy[:, c], c].mean())
    return ai, pi, freq_row, rhy_row, in68_row


def _compute_3d_voxel_grid_20x20x20(n_seeds: int = 8) -> dict:
    """Compute true 20x20x20 = 8,000-voxel 3D grid across (alpha, psi, tau_V) in parallel."""
    t0 = time.time()
    alpha_vals = np.linspace(0.00, 0.95, 20, dtype=np.float64)  # 20 bins, step 0.05
    psi_vals   = np.arange(0.0, 80.0, 4.0, dtype=np.float64)    # 20 bins, step 4 deg: 0..76 deg
    tau_vals   = np.linspace(50.0, 8.0, 20, dtype=np.float64)   # 20 bins, 50 -> 8 ms
    n_a, n_p, n_t = alpha_vals.size, psi_vals.size, tau_vals.size

    v3d_freq = np.full((n_a, n_p, n_t), np.nan, dtype=np.float64)
    v3d_rhy  = np.zeros((n_a, n_p, n_t), dtype=np.float64)
    v3d_in68 = np.zeros((n_a, n_p, n_t), dtype=np.float64)

    tasks = [(ai, pi, float(al), float(pv), tau_vals, n_seeds)
             for ai, al in enumerate(alpha_vals)
             for pi, pv in enumerate(psi_vals)]
    n_workers = max(1, min(9, (os.cpu_count() or 4) - 1))
    print(f'[3d] Simulating 20x20x20 = 8,000 voxels (Heun RK2, n={n_seeds} seeds, {n_workers} workers)...', flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_sim_3d_voxel_pair, tk) for tk in tasks]
        for fut in as_completed(futs):
            ai, pi, frow, rrow, irow = fut.result()
            v3d_freq[ai, pi, :] = frow
            v3d_rhy[ai, pi, :]  = rrow
            v3d_in68[ai, pi, :] = irow
            done += 1
            if done % 80 == 0 or done == len(tasks):
                print(f'  [3d] {done}/{len(tasks)} (alpha, psi) rows complete ({time.time() - t0:.1f}s)', flush=True)

    rhy_cnt = int((v3d_rhy >= 0.50).sum())
    t68_cnt = int(((v3d_rhy >= 0.50) & (v3d_freq >= 6.0) & (v3d_freq <= 8.0)).sum())
    print(f'[3d] Completed 20x20x20 grid in {time.time() - t0:.1f}s '
          f'(rhythmic voxels={rhy_cnt}/8000, 6-8 Hz voxels={t68_cnt}/8000)', flush=True)
    return dict(
        v3d_alpha=alpha_vals,
        v3d_psi=psi_vals,
        v3d_tau=tau_vals,
        v3d_freq=v3d_freq,
        v3d_rhy=v3d_rhy,
        v3d_in68=v3d_in68,
        v3d_version=np.int32(1),
    )


def run_all_sweeps(n_seeds: int, cache_path: str) -> dict:
    t0 = time.time()
    seeds_sw = np.arange(1, n_seeds + 1)
    seeds_30 = np.arange(1, 31)
    data: dict = dict(n_seeds_sw=np.int32(n_seeds), n_seeds_alt=np.int32(30))

    # Sweeps a-f
    N_vals = np.array([100, 200, 300, 500, 800], dtype=np.int32)
    res_N = [simulate_mechanism_batch(np.stack([generate_W_dale_by_radius(int(Nv), 0.10, 0.5, 1.0, 1.0, int(s)) for s in seeds_sw]),
                                      tau_V=50.0, dt=1.0, D=20.0, gain=1.2, seed_noise=100 + i)
             for i, Nv in enumerate(N_vals)]
    data['N_vals'] = N_vals
    data['N_sd'], data['N_freq'], data['N_pent'] = _summarize_sweep(res_N)

    C_vals = np.array([0.05, 0.10, 0.15, 0.25, 0.40, 0.60], dtype=np.float64)
    res_C = [simulate_mechanism_batch(np.stack([generate_W_dale_by_radius(200, float(Cv), 0.5, 1.0, 1.0, int(s)) for s in seeds_sw]),
                                      tau_V=50.0, dt=1.0, D=20.0, gain=1.2, seed_noise=200 + i)
             for i, Cv in enumerate(C_vals)]
    data['C_vals'] = C_vals
    data['C_sd'], data['C_freq'], data['C_pent'] = _summarize_sweep(res_C)

    gain_vals = np.array([1.0, 1.2, 1.5, 2.0, 2.5, 3.5], dtype=np.float64)
    W_base_sw = np.stack([generate_W_dale_by_radius(200, 0.10, 0.5, 1.0, 1.0, int(s)) for s in seeds_sw])
    res_G = [simulate_mechanism_batch(W_base_sw, tau_V=50.0, dt=1.0, D=20.0, gain=float(gv), seed_noise=300 + i)
             for i, gv in enumerate(gain_vals)]
    data['gain_vals'] = gain_vals
    data['gain_sd'], data['gain_freq'], data['gain_pent'] = _summarize_sweep(res_G)

    Wrad_vals = np.array([0.8, 1.0, 1.5, 2.0, 2.5, 3.5], dtype=np.float64)
    res_W = [simulate_mechanism_batch(np.stack([generate_W_dale_by_radius(200, 0.10, 0.5, 1.0, float(wv), int(s)) for s in seeds_sw]),
                                      tau_V=50.0, dt=1.0, D=20.0, gain=1.2, seed_noise=400 + i)
             for i, wv in enumerate(Wrad_vals)]
    data['Wrad_vals'] = Wrad_vals
    data['Wrad_sd'], data['Wrad_freq'], data['Wrad_pent'] = _summarize_sweep(res_W)

    tau_rand_vals = np.array([50.0, 30.0, 18.0, 12.0, 8.0, 5.0, 4.0, 3.0], dtype=np.float64)
    res_tr = [simulate_mechanism_batch(W_base_sw, tau_V=float(tv), dt=(0.25 if tv <= 8.0 else 1.0),
                                       D=20.0, gain=1.2, t_total_ms=6000.0, burn_ms=2000.0, seed_noise=500 + i)
              for i, tv in enumerate(tau_rand_vals)]
    data['tau_rand_vals'] = tau_rand_vals
    data['tau_rand_sd'], data['tau_rand_freq'], data['tau_rand_pent'] = _summarize_sweep(res_tr)

    tau_rot_vals = np.array([50.0, 35.0, 25.0, 18.0, 14.0, 11.0], dtype=np.float64)
    W_rot_sw = np.stack([generate_W_licking(300, 0.15, 0.5, 1.0, 0.58, 0.68, 40.0, int(s)) for s in seeds_sw])
    res_trot = [simulate_mechanism_batch(W_rot_sw, tau_V=float(tv), dt=1.0, D=20.0, gain=1.2, seed_noise=550 + i)
                for i, tv in enumerate(tau_rot_vals)]
    data['tau_rot_vals'] = tau_rot_vals
    data['tau_rot_sd'], data['tau_rot_freq'], data['tau_rot_pent'] = _summarize_sweep(res_trot)

    psi_18_vals = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 48.0, 55.0], dtype=np.float64)
    res_p18 = [simulate_mechanism_batch(np.stack([generate_W_licking(300, 0.15, 0.5, 1.0, 0.58, 0.68, float(pv), int(s)) for s in seeds_sw]),
                                        tau_V=18.0, dt=1.0, D=20.0, gain=1.2, seed_noise=600 + i)
               for i, pv in enumerate(psi_18_vals)]
    data['psi_18_vals'] = psi_18_vals
    data['psi_18_sd'], data['psi_18_freq'], data['psi_18_pent'] = _summarize_sweep(res_p18)

    psi_50_vals = np.array([0.0, 15.0, 30.0, 45.0, 58.0, 65.0, 68.0, 72.0], dtype=np.float64)
    res_p50 = [simulate_mechanism_batch(np.stack([generate_W_licking(500, 0.20, 0.5, 1.0, 0.55, 0.85, float(pv), int(s)) for s in seeds_sw]),
                                        tau_V=50.0, dt=1.0, D=20.0, gain=1.2, seed_noise=650 + i)
               for i, pv in enumerate(psi_50_vals)]
    data['psi_50_vals'] = psi_50_vals
    data['psi_50_sd'], data['psi_50_freq'], data['psi_50_pent'] = _summarize_sweep(res_p50)

    # 8 candidate mechanisms (n = 30 seeds each)
    W_orig30 = np.stack([generate_W_dale_by_radius(200, 0.10, 0.5, 1.0, 1.0, int(s)) for s in seeds_30])
    alt_specs = [
        ('fast_18',  'Rand. $W$, $\\tau_V=18$', W_orig30, dict(tau_V=18.0, dt=1.0, D=20.0)),
        ('fast_4',   'Ultra-fast $\\tau_V=4$',  W_orig30, dict(tau_V=4.0, dt=0.25, D=20.0)),
        ('adapt',    'Rate adaptation',         W_orig30, dict(tau_V=18.0, dt=1.0, D=35.0, adapt_beta=0.4, tau_a=80.0)),
        ('asym_tau', 'Asym. $\\tau_E/\\tau_I$', W_orig30, dict(tau_E=12.0, tau_I=55.0, dt=0.5, D=20.0)),
        ('delay_I',  'Delayed inhib.',          W_orig30, dict(tau_V=18.0, dt=1.0, D=20.0, delay_I_ms=35.0)),
        ('cyclic_3', '3-cluster cyclic',
         np.stack([generate_W_kphase_dale(3, 300, 0.15, 0.58, 0.68, 40.0, int(s)) for s in seeds_30]),
         dict(tau_V=18.0, dt=1.0, D=20.0)),
        ('steep_50', 'Steep rot. ($\\tau_V=50$)',
         np.stack([generate_W_licking(500, 0.20, 0.5, 1.0, 0.55, 0.85, 68.0, int(s)) for s in seeds_30]),
         dict(tau_V=50.0, dt=1.0, D=20.0)),
        ('licking',  'Licking BSG',
         np.stack([generate_W_licking(300, 0.15, 0.5, 1.0, 0.58, 0.68, 40.0, int(s)) for s in seeds_30]),
         dict(tau_V=18.0, dt=1.0, D=20.0)),
    ]
    alt_sd = np.empty((len(alt_specs), 30))
    alt_freq = np.empty((len(alt_specs), 30))
    alt_pent = np.empty((len(alt_specs), 30))
    for i, (akey, albl, Wb, kw) in enumerate(alt_specs):
        res = simulate_mechanism_batch(Wb, t_total_ms=6000.0, burn_ms=2000.0, seed_noise=700 + i * 10, **kw)
        alt_sd[i] = res['osc_sd']
        alt_freq[i] = res['peak_freq']
        alt_pent[i] = res['phase_ent']
    data['alt_keys'] = np.array([s[0] for s in alt_specs])
    data['alt_labels'] = np.array([s[1] for s in alt_specs])
    data['alt_sd'] = alt_sd
    data['alt_freq'] = alt_freq
    data['alt_pent'] = alt_pent

    data.update(_compute_example_details())
    np.savez_compressed(cache_path, **data)
    print(f'[sweeps] Saved cache {cache_path} ({time.time() - t0:.1f}s)', flush=True)
    return data


# =============================================================================
# 3. Figure 1: Clean 2x3 Parameter Sweeps (BSG_parameter_sweeps.{pdf,png})
# =============================================================================
def _plot_sweep_curve(ax, x_vals, sd_mat, freq_mat, color, label=None, ls='-', marker='o',
                      ms=3.0, lw=1.40, show_open_zero=False):
    xs, mus, sds, zero_xs = [], [], [], []
    for k in range(len(x_vals)):
        rhy = sd_mat[k] >= 2.0
        if rhy.sum() >= 2:
            xs.append(x_vals[k])
            mus.append(float(freq_mat[k, rhy].mean()))
            sds.append(float(freq_mat[k, rhy].std()))
        elif show_open_zero:
            zero_xs.append(x_vals[k])
    xs, mus, sds = np.array(xs), np.array(mus), np.array(sds)
    if xs.size:
        ax.fill_between(xs, np.maximum(mus - sds, 0.0), mus + sds, color=color, alpha=0.18, lw=0, zorder=2)
        ax.plot(xs, mus, color=color, ls=ls, lw=lw, marker=marker, ms=ms,
                markeredgecolor='white', markeredgewidth=0.45, label=label, zorder=4)
    if zero_xs:
        ax.scatter(zero_xs, np.zeros(len(zero_xs)), s=18, facecolors='white',
                   edgecolors=color, lw=0.95, zorder=5)


def build_sweeps_figure(data: dict, out_dir: str):
    configure_publication_style()

    COL_RAND = '#4A5568'
    COL_BAND = '#7A828C'

    fig = plt.figure(figsize=(7.20, 5.95))

    fig.text(0.50, 0.985,
             'Joint requirements of timescale ($\\tau_V$), phase shift ($\\psi$), and wiring bias ($\\alpha$) for 6–8 Hz',
             ha='center', va='top', fontsize=7.4, fontweight='bold', color='#111111')
    fig.text(0.50, 0.957,
             'Baseline random BSG: $N=200$, $C=0.10$, $\\mathrm{gain}=1.2$, $W_{\\mathrm{rad}}=1.0$, $\\tau_V=50$ ms, $D=20$ (mean ± SD of rhythmic seeds, $\\sigma_V=0.40$)',
             ha='center', va='top', fontsize=4.85, color='#555555')

    # Row 1 (y in [0.668, 0.888]): 4 equal-width single-parameter sweeps (a-d, all flat < 1 Hz)
    r1_y, r1_h = 0.668, 0.218
    r1_w, r1_gap, r1_x0 = 0.198, 0.036, 0.068
    ax_N = fig.add_axes([r1_x0 + 0 * (r1_w + r1_gap), r1_y, r1_w, r1_h])
    ax_C = fig.add_axes([r1_x0 + 1 * (r1_w + r1_gap), r1_y, r1_w, r1_h])
    ax_G = fig.add_axes([r1_x0 + 2 * (r1_w + r1_gap), r1_y, r1_w, r1_h])
    ax_W = fig.add_axes([r1_x0 + 3 * (r1_w + r1_gap), r1_y, r1_w, r1_h])

    # Row 2 (y in [0.028, 0.578]): Two complementary true 20x20x20 3D voxel plots (e, f) + well-separated colorbars
    ax_3d_all = fig.add_axes([-0.010, 0.028, 0.395, 0.550], projection='3d')
    ax_cb_all = fig.add_axes([0.436, 0.122, 0.011, 0.348])
    ax_3d_68  = fig.add_axes([0.488, 0.028, 0.395, 0.550], projection='3d')
    ax_cb_68  = fig.add_axes([0.932, 0.122, 0.011, 0.348])

    def _shade_target(ax, label_x=None, ha='right'):
        ax.axhspan(6.0, 8.0, color=COL_BAND, alpha=0.14, lw=0, zorder=0)
        ax.axhline(6.0, color=COL_BAND, ls='--', lw=0.60, alpha=0.80, zorder=1)
        ax.axhline(8.0, color=COL_BAND, ls='--', lw=0.60, alpha=0.80, zorder=1)
        if label_x is not None:
            ax.text(label_x, 7.0, 'Target', ha=ha, va='center',
                    fontsize=4.6, fontweight='bold', color='#50565E')

    # Panels a-d: Single-parameter sweeps on random BSG (all < 1 Hz)
    flat_cfg = [
        (ax_N, data['N_vals'],    data['N_sd'],    data['N_freq'],    'Neurons $N$',                  'Network size',      [100, 300, 500, 800], (50, 850), 200),
        (ax_C, data['C_vals'],    data['C_sd'],    data['C_freq'],    'Conn. prob. $C$',              'Connectivity',      [0.1, 0.25, 0.4, 0.6], (0.01, 0.64), 0.10),
        (ax_G, data['gain_vals'], data['gain_sd'], data['gain_freq'], 'Transfer gain',                'Transfer gain',     [1.0, 1.5, 2.5, 3.5], (0.85, 3.68), 1.2),
        (ax_W, data['Wrad_vals'], data['Wrad_sd'], data['Wrad_freq'], 'Coupling $W_{\\mathrm{rad}}$', 'Coupling strength', [1.0, 2.0, 3.0], (0.65, 3.68), 1.0),
    ]
    for idx, (ax, xv, sdm, fm, xl, ttl, xt, xlim, base_x) in enumerate(flat_cfg):
        _shade_target(ax, label_x=xlim[1] - 0.04 * (xlim[1] - xlim[0]) if idx == 0 else None)
        ax.axvline(base_x, color='#D0D5DD', ls=':', lw=0.75, zorder=1)
        _plot_sweep_curve(ax, xv, sdm, fm, COL_RAND, ms=2.7, lw=1.35)
        ax.set_xlim(*xlim); ax.set_ylim(0.0, 9.5)
        ax.set_xticks(xt); ax.set_yticks([0, 2, 4, 6, 8])
        ax.set_xlabel(xl, labelpad=2.0)
        if idx == 0:
            ax.set_ylabel('Peak frequency (Hz)', labelpad=2.0)
        else:
            ax.set_yticklabels([])
        ax.set_title(ttl, fontsize=6.0, pad=4.0)
        ax.text(0.50, 0.28, 'all $< 1$ Hz\n(0% in target)', transform=ax.transAxes,
                ha='center', va='center', fontsize=4.4, color='#666C75', style='italic')

    # =========================================================================
    # Panels e & f: True 20x20x20 3D Voxel Sweeps over (tau_V, alpha, psi)
    # =========================================================================
    al_v   = data['v3d_alpha']   # (20,) 0.00 -> 0.95
    psi_v  = data['v3d_psi']     # (20,) 0 -> 76 deg
    tau_v  = data['v3d_tau']     # (20,) 50 -> 8 ms
    # Reorder (alpha, psi, tau) -> (X=tau, Y=alpha, Z=psi) so high alpha rises in back (zero occlusion)
    freq_xyz = np.transpose(data['v3d_freq'], (2, 0, 1))
    rhy_xyz  = np.transpose(data['v3d_rhy'],  (2, 0, 1))
    in68_xyz = np.transpose(data['v3d_in68'], (2, 0, 1))

    filled_all = (rhy_xyz >= 0.50) & np.isfinite(freq_xyz)
    filled_68  = filled_all & (freq_xyz >= 6.0) & (freq_xyz <= 8.0)

    # Coordinate mapping between physical values and unit-voxel index space [0, 20]
    def _x_tau(t): return 0.5 + (tau_v[0] - t) / (tau_v[0] - tau_v[-1]) * 19.0
    def _y_al(a):  return 0.5 + (a - al_v[0]) / (al_v[-1] - al_v[0]) * 19.0
    def _z_psi(p): return 0.5 + (p - psi_v[0]) / (psi_v[-1] - psi_v[0]) * 19.0

    lx, ly, lz = _x_tau(18.0), _y_al(0.68), _z_psi(40.0)

    def _style_3d_cube(ax):
        ax.set_xlim(-0.5, 20.8); ax.set_ylim(-0.5, 20.8); ax.set_zlim(-0.5, 20.8)
        ax.set_box_aspect((1.0, 1.0, 1.0))
        ax.view_init(elev=23, azim=-56)
        ax.set_xticks([_x_tau(50.0), _x_tau(35.0), _x_tau(18.0), _x_tau(8.0)])
        ax.set_xticklabels(['50', '35', '18', '8'], fontsize=4.7)
        ax.set_yticks([_y_al(0.0), _y_al(0.30), _y_al(0.60), _y_al(0.95)])
        ax.set_yticklabels(['0.0', '0.3', '0.6', '0.95'], fontsize=4.7)
        ax.set_zticks([_z_psi(0.0), _z_psi(20.0), _z_psi(40.0), _z_psi(60.0)])
        ax.set_zticklabels(['0°', '20°', '40°', '60°'], fontsize=4.7)
        ax.set_xlabel('$\\tau_V$ (ms, slow $\\rightarrow$ fast)', fontsize=5.15, labelpad=0.2)
        ax.set_ylabel('Wiring bias $\\alpha$', fontsize=5.15, labelpad=0.2)
        ax.set_zlabel('Phase shift $\\psi$ (°)', fontsize=5.15, labelpad=0.8)
        ax.tick_params(axis='x', pad=-1.5, length=1.6, width=0.5)
        ax.tick_params(axis='y', pad=-1.5, length=1.6, width=0.5)
        ax.tick_params(axis='z', pad=0.4, length=1.6, width=0.5)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor((0.965, 0.970, 0.980, 1.0))
            pane.set_edgecolor((0.76, 0.79, 0.84, 0.85))
            pane.set_linewidth(0.55)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis._axinfo['grid']['color'] = (0.84, 0.86, 0.90, 0.65)
            axis._axinfo['grid']['linewidth'] = 0.4
            axis._axinfo['axisline']['linewidth'] = 0.55
            axis._axinfo['axisline']['color'] = (0.35, 0.38, 0.42, 0.9)

    from mpl_toolkits.mplot3d import proj3d
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    # --- Panel e: Full 20x20x20 Rhythmic Volume Colored by Peak Frequency (0-14 Hz) ---
    cmap_f = plt.get_cmap('magma')
    norm_f = matplotlib.colors.Normalize(vmin=0.0, vmax=14.0)
    fc_all = np.zeros((20, 20, 20, 4), dtype=np.float64)
    ec_all = np.zeros((20, 20, 20, 4), dtype=np.float64)
    f_safe = np.nan_to_num(freq_xyz, nan=0.0)
    fc_all[filled_all] = cmap_f(norm_f(np.clip(f_safe[filled_all], 0.0, 14.0)))
    fc_all[filled_all, 3] = 0.96
    ec_all[filled_all] = (0.10, 0.10, 0.12, 0.22)
    ec_all[filled_68]  = (1.00, 1.00, 1.00, 0.94)  # crisp white wireframe on 6-8 Hz band

    ax_3d_all.voxels(filled_all, facecolors=fc_all, edgecolors=ec_all, linewidth=0.32, shade=True)
    # Mark Licking BSG operating point cleanly with vertical pin rising above the volume
    ax_3d_all.plot([lx, lx], [ly, ly], [lz, 19.6], color='#111111', ls='--', lw=0.75, zorder=20)
    ax_3d_all.scatter([lx], [ly], [19.6], marker='*', s=76, fc='#FFE082', ec='#111111', lw=0.55, depthshade=False, zorder=25)
    ax_3d_all.text(10.0, 3.6, 0.8, 'Subthreshold\n($\\alpha < 0.45$, 0% rhythmic)',
                   fontsize=4.2, color='#5A626D', style='italic', ha='center', va='bottom', zorder=10)
    _style_3d_cube(ax_3d_all)

    sm_f = plt.cm.ScalarMappable(cmap=cmap_f, norm=norm_f)
    sm_f.set_array([])
    cb_f = fig.colorbar(sm_f, cax=ax_cb_all)
    cb_f.set_label('Peak frequency (Hz)', fontsize=5.2, labelpad=2.0)
    cb_f.set_ticks([0, 2, 4, 6, 8, 10, 12, 14])
    cb_f.ax.tick_params(labelsize=4.7, length=1.6, width=0.5)
    cb_f.outline.set_linewidth(0.5)
    cb_f.ax.axhline(6.0, color='white', ls='-', lw=1.0)
    cb_f.ax.axhline(8.0, color='white', ls='-', lw=1.0)

    # --- Panel f: Isolated 6-8 Hz Target Voxel Manifold Colored by Reliability (% in 6-8 Hz) ---
    # Place each orthogonal wall shadow flush on its back pane (Z=-0.5, Y=20.8, X=-0.5) as a
    # separate Poly3DCollection forced strictly behind all 3D voxels via set_sort_zpos(-500).
    proj_xy = filled_68.any(axis=2)  # (X, Y) floor shadow on Z = -0.5
    proj_xz = filled_68.any(axis=1)  # (X, Z) back wall shadow on Y = 20.8
    proj_yz = filled_68.any(axis=0)  # (Y, Z) left wall shadow on X = -0.5
    p_floor = [[(xi, yi, -0.49), (xi + 1, yi, -0.49), (xi + 1, yi + 1, -0.49), (xi, yi + 1, -0.49)]
               for xi in range(20) for yi in range(20) if proj_xy[xi, yi]]
    p_back  = [[(xi, 20.79, zi), (xi + 1, 20.79, zi), (xi + 1, 20.79, zi + 1), (xi, 20.79, zi + 1)]
               for xi in range(20) for zi in range(20) if proj_xz[xi, zi]]
    p_left  = [[(-0.49, yi, zi), (-0.49, yi + 1, zi), (-0.49, yi + 1, zi + 1), (-0.49, yi, zi + 1)]
               for yi in range(20) for zi in range(20) if proj_yz[yi, zi]]
    for polys in (p_floor, p_back, p_left):
        if polys:
            coll = Poly3DCollection(polys, facecolors=(0.74, 0.78, 0.84, 0.55), edgecolors='none')
            coll.set_sort_zpos(-500.0)
            ax_3d_68.add_collection3d(coll)

    cmap_r = plt.get_cmap('viridis')
    norm_r = matplotlib.colors.Normalize(vmin=0.0, vmax=100.0)
    fc_68 = np.zeros((20, 20, 20, 4), dtype=np.float64)
    ec_68 = np.zeros((20, 20, 20, 4), dtype=np.float64)
    fc_68[filled_68] = cmap_r(norm_r(in68_xyz[filled_68] * 100.0))
    fc_68[filled_68, 3] = 0.96
    ec_68[filled_68] = (0.12, 0.14, 0.16, 0.35)

    ax_3d_68.voxels(filled_68, facecolors=fc_68, edgecolors=ec_68, linewidth=0.30, shade=True)
    # Dashed orthogonal drop-lines from Licking BSG strictly to all 3 back panes
    ax_3d_68.plot([lx, lx], [ly, ly], [-0.5, lz], color='#D64045', ls='--', lw=0.70, zorder=18)
    ax_3d_68.plot([lx, lx], [ly, 20.8], [lz, lz], color='#D64045', ls='--', lw=0.70, zorder=18)
    ax_3d_68.plot([-0.5, lx], [ly, ly], [lz, lz], color='#D64045', ls='--', lw=0.70, zorder=18)
    ax_3d_68.plot([lx, lx], [ly, ly], [lz, 19.6], color='#111111', ls='-', lw=0.75, zorder=22)
    ax_3d_68.scatter([lx], [ly], [19.6], marker='*', s=76, fc='#FFE082', ec='#111111', lw=0.55, depthshade=False, zorder=25)
    n_t68 = int(filled_68.sum())
    ax_3d_68.text(10.0, 3.8, 0.8, f'{n_t68}/8,000 voxels\n({100.0 * n_t68 / 8000.0:.1f}% of 3D space)',
                  fontsize=4.25, color='#4A525D', style='italic', ha='center', va='bottom', zorder=10)
    _style_3d_cube(ax_3d_68)

    # Render crisp 2D-projected callouts in open sky above the 3D cubes (100% unoccluded)
    fig.canvas.draw()
    for ax3, lbl, col_t, dx_pt, dy_pt in [
        (ax_3d_all, 'Licking BSG\n(18 ms, $\\alpha$=0.68, 40°)', '#1A1A1A', -46, 22),
        (ax_3d_68,  'Licking BSG\n(100% in 6–8 Hz)',          '#8C1D22', -44, 20),
    ]:
        x2, y2, _ = proj3d.proj_transform(lx, ly, 19.6, ax3.get_proj())
        ax3.annotate(lbl, xy=(x2, y2), xycoords='data',
                     xytext=(dx_pt, dy_pt), textcoords='offset points',
                     fontsize=4.4, fontweight='bold', color=col_t, ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.18', fc='white', alpha=0.92, ec='#CBD2D9', lw=0.45),
                     arrowprops=dict(arrowstyle='->', lw=0.65, color='#333333', shrinkB=4.5), zorder=50)

    sm_r = plt.cm.ScalarMappable(cmap=cmap_r, norm=norm_r)
    sm_r.set_array([])
    cb_r = fig.colorbar(sm_r, cax=ax_cb_68)
    cb_r.set_label('Networks in 6–8 Hz (%)', fontsize=5.2, labelpad=2.0)
    cb_r.set_ticks([0, 25, 50, 75, 100])
    cb_r.ax.tick_params(labelsize=4.7, length=1.6, width=0.5)
    cb_r.outline.set_linewidth(0.5)

    # Clean figure-level titles tightly aligned above the two 3D cubes
    fig.text(0.205, 0.586, '3D oscillatory volume (20×20×20 voxels)\nwhite edges = 6–8 Hz band',
             ha='center', va='top', fontsize=5.8, fontweight='bold', color='#1A1A1A')
    fig.text(0.702, 0.586, 'Isolated 6–8 Hz target manifold\nwith orthogonal wall projections',
             ha='center', va='top', fontsize=5.8, fontweight='bold', color='#1A1A1A')

    # Panel letters a-f
    add_panel_label_xy(fig, 0.014, 0.912, 'a')
    add_panel_label_xy(fig, 0.278, 0.912, 'b')
    add_panel_label_xy(fig, 0.512, 0.912, 'c')
    add_panel_label_xy(fig, 0.746, 0.912, 'd')
    add_panel_label_xy(fig, 0.014, 0.588, 'e')
    add_panel_label_xy(fig, 0.492, 0.588, 'f')

    pdf_path = os.path.join(out_dir, 'BSG_parameter_sweeps.pdf')
    png_path = os.path.join(out_dir, 'BSG_parameter_sweeps.png')
    fig.savefig(pdf_path, dpi=600)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    print(f'[plot] Saved {pdf_path} and {png_path}', flush=True)


# =============================================================================
# 4. Figure 2: Dedicated 6-8 Hz Oscillator Architectures (BSG_6_8Hz_oscillators.{pdf,png})
# =============================================================================
def build_oscillators_figure(data: dict, out_dir: str):
    configure_publication_style()

    COL_RAND = '#4A5568'
    COL_LICK = '#D64045'
    COL_ROT2 = '#E07A5F'
    COL_SYNC = '#3B6EA5'
    COL_E    = '#D95F43'
    COL_I    = '#3B6EA5'
    COL_BAND = '#7A828C'

    fig = plt.figure(figsize=(7.20, 8.95))

    fig.text(0.50, 0.982,
             'Alternative circuit architectures for generating a 6–8 Hz balanced Dale-law oscillator',
             ha='center', va='top', fontsize=7.5, fontweight='bold', color='#111111')
    fig.text(0.50, 0.961,
             'Comparing all 100%-reliable 6–8 Hz designs (a–c) and all eight candidate mechanisms across $n = 30$ random seeds (d, e; $D = 20$, $\\sigma_V = 0.40$)',
             ha='center', va='top', fontsize=4.9, color='#555555')

    # 4-column alignment for Rows 1-3 (a: rasters, b: polar phase distributions, c: normalized PSDs)
    c_w = 0.174
    c_gap = 0.042
    c_x0 = 0.068
    c_xs = [c_x0 + i * (c_w + c_gap) for i in range(4)]

    # Row 1 (a): 1-s forward-sloping rasters
    r1_y, r1_h = 0.720, 0.190
    ax_rs = [fig.add_axes([x, r1_y, c_w, r1_h]) for x in c_xs]
    ax_cb = fig.add_axes([c_xs[-1] + c_w + 0.014, r1_y, 0.011, r1_h])

    # Row 2 (b): Polar E/I phase distributions (rose histograms)
    r2_y, r2_h = 0.518, 0.145
    ax_pol = [fig.add_axes([x + 0.010, r2_y, c_w - 0.020, r2_h], projection='polar') for x in c_xs]

    # Row 3 (c): Normalized PSDs (0-14 Hz) with grey 6-8 Hz target band
    r3_y, r3_h = 0.354, 0.112
    ax_psd = [fig.add_axes([x, r3_y, c_w, r3_h]) for x in c_xs]

    # Row 4 (d, e): Ensemble frequency distributions across 8 candidates + 2D trade-off scatter
    r4_y, r4_h = 0.068, 0.214
    ax_dist = fig.add_axes([0.072, r4_y, 0.510, r4_h])
    ax_trd  = fig.add_axes([0.665, r4_y, 0.295, r4_h])

    arch_specs = [
        ('asym_tau', 'Asymmetric $\\tau_E/\\tau_I$ ($12/55$ ms)\nRandom $W$ — global sync', COL_SYNC),
        ('cyclic_3', '3-cluster cyclic $W$ ($\\tau_V=18$ ms)\nExact $W\\mathbf{1}=0$ — 3 discrete steps', COL_ROT2),
        ('steep_50', 'Steep rot. $W$ ($\\psi=68^\\circ, \\tau_V=50$ ms)\nContinuous wave ($N=500, \\alpha=0.85$)', COL_ROT2),
        ('licking',  'Licking BSG ($\\psi=40^\\circ, \\tau_V=18$ ms)\nContinuous wave ($N=300, \\alpha=0.68$)', COL_LICK),
    ]

    # =========================================================================
    # Row 1 (a): 1-s Phase-Sorted Rasters (Top-Left -> Bottom-Right \)
    # =========================================================================
    im_ref = None
    for idx, (akey, ttl, ecol) in enumerate(arch_specs):
        ax = ax_rs[idx]
        R_ex = data[f'ex_R_{akey}']
        Ne_ex = int(data[f'ex_Ne_{akey}'])
        N_ex = R_ex.shape[0]
        f_ex = float(data[f'ex_freq_{akey}'])
        pe_ex = float(data[f'ex_pent_{akey}'])

        im_ref = ax.imshow(R_ex, aspect='auto', vmin=0, vmax=50, cmap='viridis',
                           interpolation='none', extent=[0.0, 1.0, N_ex, 0])
        ax.axhline(Ne_ex, color='white', lw=0.75, alpha=0.92)
        ax.text(0.03, 0.06 * N_ex, 'E', color='white', fontsize=5.2, fontweight='bold', va='top')
        ax.text(0.03, Ne_ex + 0.06 * N_ex, 'I', color='white', fontsize=5.2, fontweight='bold', va='top')
        ax.set_xlim(0.0, 1.0); ax.set_ylim(N_ex, 0)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0, Ne_ex, N_ex])
        ax.tick_params(axis='y', labelsize=4.6, pad=1.8)
        ax.set_xlabel('Time (s)', labelpad=1.8)
        if idx == 0:
            ax.set_ylabel('Neuron (phase-sorted)', labelpad=2.0)
        ax.set_title(ttl, fontsize=4.95, pad=4.5, color='#1A1A1A')
        ax.text(0.97, 0.94 * N_ex, f'{f_ex:.1f} Hz', ha='right', va='bottom',
                fontsize=4.6, fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.14', facecolor='#111111', alpha=0.62, edgecolor='none'))
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.55)
        ax.spines['top'].set_color(ecol); ax.spines['top'].set_linewidth(1.4)

    cb = fig.colorbar(im_ref, cax=ax_cb)
    cb.set_label('Firing rate (sp/s)', fontsize=5.5, labelpad=2.0)
    cb.set_ticks([0, 25, 50])
    cb.ax.tick_params(labelsize=5.0, length=1.8, width=0.5)
    cb.outline.set_linewidth(0.5)

    # =========================================================================
    # Row 2 (b): Polar E & I Oscillation Phase Distributions (Rose Histograms)
    # =========================================================================
    n_bins = 18
    edges = np.linspace(0.0, 2.0 * np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width_b = 2.0 * np.pi / n_bins
    for idx, (akey, _, ecol) in enumerate(arch_specs):
        ax = ax_pol[idx]
        ph_E = data[f'ex_ph_E_{akey}']
        ph_I = data[f'ex_ph_I_{akey}']
        pe_ex = float(data[f'ex_pent_{akey}'])
        hE, _ = np.histogram(ph_E, bins=edges)
        hI, _ = np.histogram(ph_I, bins=edges)
        hE = hE / max(float(hE.max()), 1.0)
        hI = hI / max(float(hI.max()), 1.0)
        ax.bar(centers, hE, width=width_b * 0.88, color=COL_E, alpha=0.62, edgecolor='none', label='E cells' if idx == 3 else None, zorder=3)
        ax.bar(centers, hI, width=width_b * 0.56, color=COL_I, alpha=0.65, edgecolor='none', label='I cells' if idx == 3 else None, zorder=4)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 1.15)
        ax.set_yticks([])
        ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
        ax.set_xticklabels(['0°', '90°', '180°', '270°'], fontsize=4.3, color='#555555')
        ax.tick_params(axis='x', pad=-2.5)
        ax.grid(color='#E2E6EC', lw=0.5)
        ax.spines['polar'].set_color('#B8C0CC')
        ax.spines['polar'].set_linewidth(0.6)
        ax.text(0.50, -0.17, f'Phase entropy $H = {pe_ex:.2f}$', transform=ax.transAxes,
                ha='center', va='top', fontsize=4.8, fontweight='bold',
                color='#1A1A1A' if pe_ex > 0.7 else COL_SYNC)
        if idx == 3:
            ax.legend(loc='center left', bbox_to_anchor=(1.12, 0.50), frameon=False,
                      fontsize=4.9, handlelength=0.95, handletextpad=0.35, labelspacing=0.30)

    # =========================================================================
    # Row 3 (c): Normalized Population Power Spectra (0-14 Hz)
    # =========================================================================
    for idx, (akey, _, ecol) in enumerate(arch_specs):
        ax = ax_psd[idx]
        fr = data[f'ex_psd_f_{akey}']
        pp = data[f'ex_psd_p_{akey}']
        ax.axvspan(6.0, 8.0, color=COL_BAND, alpha=0.15, lw=0, zorder=0)
        ax.axvline(6.0, color=COL_BAND, ls='--', lw=0.55, alpha=0.75, zorder=1)
        ax.axvline(8.0, color=COL_BAND, ls='--', lw=0.55, alpha=0.75, zorder=1)
        ax.plot(fr, pp, color=ecol, lw=1.35, zorder=3)
        ax.fill_between(fr, 0.0, pp, color=ecol, alpha=0.15, lw=0, zorder=2)
        ax.set_xlim(0.0, 14.0); ax.set_ylim(-0.02, 1.24)
        ax.set_xticks([0, 4, 8, 12]); ax.set_yticks([0, 0.5, 1.0])
        ax.set_xlabel('Frequency (Hz)', labelpad=1.8)
        if idx == 0:
            ax.set_ylabel('Norm. PSD', labelpad=2.0)
            ax.text(7.0, 1.19, 'Target', ha='center', va='top', fontsize=4.4, fontweight='bold', color='#50565E')
        else:
            ax.set_yticklabels([])

    # =========================================================================
    # Row 4 Left (d): Seed-by-Seed Frequency Lock Across All 8 Candidate Mechanisms (n = 30)
    # =========================================================================
    alt_keys = list(data['alt_keys'])
    alt_sd = data['alt_sd']
    alt_freq = data['alt_freq']
    alt_pent = data['alt_pent']

    order_d = ['fast_18', 'adapt', 'fast_4', 'delay_I', 'asym_tau', 'cyclic_3', 'steep_50', 'licking']
    name_d = {
        'fast_18':  'Rand. $W$\n($\\tau_V=18$)',
        'adapt':    'Rate\nadapt.',
        'fast_4':   'Ultra-fast\n($\\tau_V=4$)',
        'delay_I':  'Delayed\ninhib.',
        'asym_tau': 'Asym.\n$\\tau_E/\\tau_I$',
        'cyclic_3': '3-cluster\ncyclic',
        'steep_50': 'Steep rot.\n($\\tau_V=50$)',
        'licking':  'Licking\nBSG',
    }
    col_d = {
        'fast_18': COL_RAND, 'adapt': '#6B8EAD', 'fast_4': '#6B8EAD',
        'delay_I': COL_SYNC, 'asym_tau': COL_SYNC,
        'cyclic_3': COL_ROT2, 'steep_50': COL_ROT2, 'licking': COL_LICK,
    }

    ax_dist.axhspan(6.0, 8.0, color=COL_BAND, alpha=0.14, lw=0, zorder=0)
    ax_dist.axhline(6.0, color=COL_BAND, ls='--', lw=0.65, alpha=0.80, zorder=1)
    ax_dist.axhline(8.0, color=COL_BAND, ls='--', lw=0.65, alpha=0.80, zorder=1)
    ax_dist.text(0.02, 7.0, 'Target', ha='left', va='center', fontsize=4.6, fontweight='bold', color='#50565E')

    rng_j = np.random.default_rng(42)
    for xi, akey in enumerate(order_d):
        i = alt_keys.index(akey)
        rhy = alt_sd[i] >= 2.0
        in68 = rhy & (alt_freq[i] >= 6.0) & (alt_freq[i] <= 8.0)
        pf_r = alt_freq[i, rhy]
        col = col_d[akey]
        if pf_r.size:
            jit = rng_j.uniform(-0.20, 0.20, pf_r.size)
            ax_dist.scatter(xi + jit, pf_r, s=6.5, color=col, alpha=0.42, edgecolors='none', zorder=3)
            mu, sd = float(pf_r.mean()), float(pf_r.std())
            ax_dist.errorbar(xi, mu, yerr=sd, fmt='o', color='#111111', mfc=col, mec='#111111',
                             ms=3.6, mew=0.65, elinewidth=1.0, capsize=2.0, capthick=0.85, zorder=5)
        ax_dist.text(xi, 13.05, f'{int(in68.sum())}/30', ha='center', va='bottom', fontsize=4.65,
                     fontweight='bold' if in68.sum() == 30 else 'normal',
                     color=col if in68.sum() > 0 else '#666666')

    ax_dist.set_xlim(-0.6, len(order_d) - 0.4); ax_dist.set_ylim(0.0, 14.4)
    ax_dist.set_xticks(range(len(order_d)))
    ax_dist.set_xticklabels([name_d[k] for k in order_d], fontsize=4.7)
    ax_dist.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax_dist.set_ylabel('Peak oscillation frequency (Hz)', labelpad=2.2)
    ax_dist.set_title('Frequency lock across all candidate routes (top: fraction in 6–8 Hz, $n = 30$)', fontsize=5.9, pad=4.5)

    # =========================================================================
    # Row 4 Right (e): 2D Trade-Off Map (% in 6-8 Hz vs Phase Entropy H)
    # =========================================================================
    ax_trd.axvspan(80, 108, ymin=0.76, ymax=1.0, color=COL_BAND, alpha=0.14, lw=0, zorder=0)
    ax_trd.axhline(0.75, color='#D6DBE2', ls=':', lw=0.7, zorder=1)
    ax_trd.axvline(80.0, color='#D6DBE2', ls=':', lw=0.7, zorder=1)

    trd_style = {
        'fast_18':  (COL_RAND, 's',  'Rand. $W$, $\\tau_V=18$',        (6, -34),  'left'),
        'fast_4':   ('#6B8EAD', 'D', 'Ultra-fast $\\tau_V=4$ ms',      (8, 7),    'left'),
        'adapt':    ('#6B8EAD', 'P', 'Rate adaptation',                (18, -14), 'left'),
        'asym_tau': (COL_SYNC, 'v',  'Asym. $\\tau_E/\\tau_I$ (sync)', (-8, 3),   'right'),
        'delay_I':  (COL_SYNC, '^',  'Delayed inhib. (sync)',          (-8, 5),   'right'),
        'cyclic_3': (COL_ROT2, 'p',  '3-cluster cyclic',               (-8, -8),  'right'),
        'steep_50': (COL_ROT2, '^',  'Steep rot. $W$ ($\\tau_V=50$)',  (-8, 8),   'right'),
        'licking':  (COL_LICK, 'o',  'Licking BSG',                    (-10, -4), 'right'),
    }
    for i, akey in enumerate(alt_keys):
        rhy = alt_sd[i] >= 2.0
        in68 = rhy & (alt_freq[i] >= 6.0) & (alt_freq[i] <= 8.0)
        x_pct = 100.0 * float(in68.mean())
        y_ent = float(alt_pent[i, rhy].mean()) if rhy.any() else 0.0
        col, mk, txt, (dx, dy), ha = trd_style[akey]
        sz = 44 if akey == 'licking' else 28
        ec = '#111111' if akey == 'licking' else 'white'
        lw = 0.85 if akey == 'licking' else 0.5
        ax_trd.scatter([x_pct], [y_ent], s=sz, color=col, marker=mk, edgecolors=ec, lw=lw,
                       zorder=6 if akey == 'licking' else 5)
        ax_trd.annotate(txt, xy=(x_pct, y_ent), xytext=(dx, dy), textcoords='offset points',
                        ha=ha, va='center', fontsize=4.5,
                        fontweight='bold' if akey == 'licking' else 'normal',
                        color='#8C1D22' if akey == 'licking' else '#222222',
                        arrowprops=dict(arrowstyle='-', lw=0.45, color='#999999', shrinkA=0, shrinkB=2.5)
                        if abs(dx) > 6 or abs(dy) > 8 else None)

    ax_trd.set_xlim(-6, 108); ax_trd.set_ylim(-0.08, 1.12)
    ax_trd.set_xticks([0, 25, 50, 75, 100]); ax_trd.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_trd.set_xlabel('Networks in 6–8 Hz (%)', labelpad=2.2)
    ax_trd.set_ylabel('Phase entropy $H$ (0=sync, 1=ring)', labelpad=2.0)
    ax_trd.set_title('Reliability vs. sequence structure', fontsize=6.0, pad=4.5)

    # Panel letters a-e
    add_panel_label_xy(fig, 0.014, 0.935, 'a')
    add_panel_label_xy(fig, 0.014, 0.664, 'b')
    add_panel_label_xy(fig, 0.014, 0.474, 'c')
    add_panel_label_xy(fig, 0.014, 0.296, 'd')
    add_panel_label_xy(fig, 0.610, 0.296, 'e')

    pdf_path = os.path.join(out_dir, 'BSG_6_8Hz_oscillators.pdf')
    png_path = os.path.join(out_dir, 'BSG_6_8Hz_oscillators.png')
    fig.savefig(pdf_path, dpi=600)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    print(f'[plot] Saved {pdf_path} and {png_path}', flush=True)


# =============================================================================
# 5. Stats & Separate Captions (.md) for Both Figures
# =============================================================================
def save_stats_and_captions(data: dict, out_dir: str):
    lines = ['=== Parameter Sweeps & Alternative 6-8 Hz BSG Oscillators ===']

    def _fmt_sweep(title, vals, sd, freq):
        lines.append(f'\n{title} (n={sd.shape[1]} seeds/point):')
        for k, v in enumerate(vals):
            rhy = sd[k] >= 2.0
            in68 = rhy & (freq[k] >= 6.0) & (freq[k] <= 8.0)
            if rhy.any():
                lines.append(f'  {v:6g} | rhy={rhy.sum():2d}/{sd.shape[1]} | in6-8={in68.sum():2d}/{sd.shape[1]} | '
                             f'f={freq[k, rhy].mean():5.2f}+/-{freq[k, rhy].std():4.2f} Hz | SD={sd[k, rhy].mean():5.1f} sp/s')
            else:
                lines.append(f'  {v:6g} | rhy= 0/{sd.shape[1]} | in6-8= 0/{sd.shape[1]} | static fixed point')

    _fmt_sweep('a. Network size N (random W, tau_V=50 ms)', data['N_vals'], data['N_sd'], data['N_freq'])
    _fmt_sweep('b. Connectivity C (random W, tau_V=50 ms)', data['C_vals'], data['C_sd'], data['C_freq'])
    _fmt_sweep('c. Transfer gain (random W, tau_V=50 ms)', data['gain_vals'], data['gain_sd'], data['gain_freq'])
    _fmt_sweep('d. Coupling W_rad (random W, tau_V=50 ms)', data['Wrad_vals'], data['Wrad_sd'], data['Wrad_freq'])
    _fmt_sweep('e1. Time constant tau_V (random W)', data['tau_rand_vals'], data['tau_rand_sd'], data['tau_rand_freq'])
    _fmt_sweep('e2. Time constant tau_V (rotational Dale W, psi=40 deg)', data['tau_rot_vals'], data['tau_rot_sd'], data['tau_rot_freq'])
    _fmt_sweep('f1. Phase shift psi (tau_V=18 ms, N=300, alpha=0.68)', data['psi_18_vals'], data['psi_18_sd'], data['psi_18_freq'])
    _fmt_sweep('f2. Phase shift psi (tau_V=50 ms, N=500, alpha=0.85)', data['psi_50_vals'], data['psi_50_sd'], data['psi_50_freq'])

    lines.append('\nCandidate 6-8 Hz mechanisms (n=30 seeds):')
    alt_stats = {}
    for i, akey in enumerate(data['alt_keys']):
        rhy = data['alt_sd'][i] >= 2.0
        in68 = rhy & (data['alt_freq'][i] >= 6.0) & (data['alt_freq'][i] <= 8.0)
        fmu = float(data['alt_freq'][i, rhy].mean()) if rhy.any() else float('nan')
        fsd = float(data['alt_freq'][i, rhy].std()) if rhy.any() else float('nan')
        hmu = float(data['alt_pent'][i, rhy].mean()) if rhy.any() else 0.0
        alt_stats[str(akey)] = (int(rhy.sum()), int(in68.sum()), fmu, fsd, hmu)
        lines.append(f'  {str(akey):12s} | rhy={rhy.sum():2d}/30 | in6-8={in68.sum():2d}/30 | '
                     f'f={fmu:5.2f}+/-{fsd:4.2f} Hz | H={hmu:.2f}')

    txt = '\n'.join(lines)
    print(txt, flush=True)
    with open(os.path.join(out_dir, 'frequency_mechanisms_stats.txt'), 'w') as fh:
        fh.write(txt + '\n')

    s = alt_stats
    n_rhy_3d = int((data['v3d_rhy'] >= 0.50).sum())
    n_t68_3d = int(((data['v3d_rhy'] >= 0.50) & (data['v3d_freq'] >= 6.0) & (data['v3d_freq'] <= 8.0)).sum())
    sw_cap = f"""**Systematic parameter sweeps demonstrating the joint requirements of timescale ($\\tau_V$), rotational phase shift ($\\psi$), and wiring bias ($\\alpha$) to reach 6–8 Hz.**

**a–d**, Continuous single-parameter sweeps on the baseline random BSG ($N = 200$, $C = 0.10$, transfer gain $1.2$, nominal spectral radius $W_{{\\mathrm{{rad}}}} = 1.0$, $\\tau_V = 50$ ms, $D = 20$, constant OU voltage noise $\\sigma_V = 0.40$; mean $\\pm$ s.d. of rhythmic seeds, $n = {int(data['n_seeds_sw'])}$ per point; vertical dotted lines mark baseline defaults; grey shaded band marks the 6–8 Hz target range). Sweeping network size $N = 100\\text{{–}}800$ (**a**), connection probability $C = 0.05\\text{{–}}0.60$ (**b**), transfer gain $1.0\\text{{–}}3.5$ (**c**), or coupling strength $W_{{\\mathrm{{rad}}}} = 0.8\\text{{–}}3.5$ (**d**) individually leaves oscillation frequency below 1 Hz (0% inside 6–8 Hz).

**e**, Full $20 \\times 20 \\times 20$ (8,000-voxel) three-dimensional parameter sweep across membrane time constant $\\tau_V$ ($50 \\rightarrow 8$ ms, 20 uniform bins), wiring bias $\\alpha$ ($0.00 \\rightarrow 0.95$ in 0.05 bins), and rotational phase shift $\\psi$ ($0^\\circ \\rightarrow 76^\\circ$ in $4^\\circ$ bins; $N = 300, C = 0.15, W_{{\\mathrm{{bulk}}}} = 0.58$, Heun RK2 integration at $\\Delta t = 0.75$ ms, $n = 8$ seeds/voxel, $n = 16$ at $\\psi = 0^\\circ$). Occupied voxels denote rhythmic regimes ($\\ge 50\\%$ rhythmic, {n_rhy_3d:,}/8,000 voxels) colored by peak oscillation frequency (0–14 Hz); voxels inside the 6–8 Hz target band are outlined in white. Below $\\alpha \\approx 0.45$ the entire foreground is subthreshold (0% rhythmic); above threshold the oscillatory volume climbs along the curved Hopf boundary $\\mathrm{{Re}}\\,\\lambda_1 \\propto \\alpha\\cos\\psi$, showing how stronger wiring bias progressively unlocks higher phase shifts $\\psi$.

**f**, Isolated 6–8 Hz target voxel manifold ({n_t68_3d}/8,000 voxels, {100.0 * n_t68_3d / 8000.0:.1f}% of the 3D space) extracted from the same $20 \\times 20 \\times 20$ volume and colored by target-band reliability (% of networks landing inside 6–8 Hz), with grey orthogonal projections onto the three back coordinate planes. Reaching 6–8 Hz requires a coordinated 3D trade-off along this curved diagonal sheet: faster $\\tau_V$, non-zero rotational shift $\\psi$, and sufficient wiring bias $\\alpha$, with the Licking BSG ($\\tau_V = 18$ ms, $\\alpha = 0.68$, $\\psi = 40^\\circ$; gold star and dashed coordinate drop-lines) positioned cleanly on the 100%-reliable core spine.
"""
    with open(os.path.join(out_dir, 'BSG_parameter_sweeps_caption.md'), 'w') as fh:
        fh.write(sw_cap)

    osc_cap = f"""**Comparison of alternative circuit architectures for generating a 6–8 Hz balanced Dale-law oscillator.**

**a**, Representative 1 s steady-state phase-sorted E and I firing-rate rasters (sp/s; ordered by increasing activation time so traveling waves propagate top-left to bottom-right) for the four circuit architectures achieving 30/30 networks inside 6–8 Hz at $D = 20$: asymmetric E/I time constants ($\\tau_E = 12$ ms, $\\tau_I = 55$ ms, purely random $W$), discrete 3-cluster cyclic $W$ ($\\tau_V = 18$ ms, exact $W\\mathbf{{1}} = 0$), steep rotational $W$ at original slow $\\tau_V = 50$ ms ($\\psi = 68^\\circ, N = 500, C = 0.20, W_{{\\mathrm{{bulk}}}} = 0.55, \\alpha = 0.85$), and the Licking BSG ($\\psi = 40^\\circ, N = 300, C = 0.15, W_{{\\mathrm{{bulk}}}} = 0.58, \\alpha = 0.68, \\tau_V = 18$ ms).

**b**, Polar histograms of neuronal oscillation phases at the peak frequency for E (orange) and I (blue) populations (centered on mean E phase $= 0^\\circ$), with normalized 12-bin phase entropy $H \\in [0, 1]$ reported below each rose plot. Asymmetric $\\tau_E/\\tau_I$ collapses all E and I neurons into narrow synchronous phase spikes ($H = {float(data['ex_pent_asym_tau']):.2f}$); 3-cluster cyclic wiring concentrates phases into three discrete $120^\\circ$-spaced lobes ($H = {float(data['ex_pent_cyclic_3']):.2f}$); both steep rotational $W$ and the Licking BSG tile all $360^\\circ$ uniformly ($H = {float(data['ex_pent_steep_50']):.2f}$ and ${float(data['ex_pent_licking']):.2f}$).

**c**, Normalized population power spectral density (0–14 Hz) for the four architectures in **a**, each exhibiting a sharp narrowband spectral peak inside the grey shaded 6–8 Hz target band.

**d**, Peak oscillation frequency across $n = 30$ random seeds (translucent dots with mean $\\pm$ s.d. overlaid; fraction of all 30 seeds landing inside 6–8 Hz annotated at top) across all eight tested mechanisms. Random $W$ at $\\tau_V = 18$ ms ({s['fast_18'][2]:.2f} $\\pm$ {s['fast_18'][3]:.2f} Hz, 0/30), rate adaptation ($\\beta = 0.4, \\tau_a = 80$ ms at $D = 35$; {s['adapt'][2]:.2f} $\\pm$ {s['adapt'][3]:.2f} Hz, {s['adapt'][1]}/30), and ultra-fast $\\tau_V = 4$ ms ({s['fast_4'][2]:.2f} $\\pm$ {s['fast_4'][3]:.2f} Hz, {s['fast_4'][1]}/30) fail to lock reliably inside 6–8 Hz, whereas delayed inhibition ($d_I = 35$ ms, {s['delay_I'][2]:.2f} $\\pm$ {s['delay_I'][3]:.2f} Hz), asymmetric $\\tau_E/\\tau_I$ ({s['asym_tau'][2]:.2f} $\\pm$ {s['asym_tau'][3]:.2f} Hz), 3-cluster cyclic $W$ ({s['cyclic_3'][2]:.2f} $\\pm$ {s['cyclic_3'][3]:.2f} Hz), steep rotational $W$ ({s['steep_50'][2]:.2f} $\\pm$ {s['steep_50'][3]:.2f} Hz), and the Licking BSG ({s['licking'][2]:.2f} $\\pm$ {s['licking'][3]:.2f} Hz) all lock 30/30 seeds inside 6–8 Hz.

**e**, Trade-off between target-band reliability (% of networks inside 6–8 Hz) and sequence structure (phase entropy $H$). Purely random-$W$ routes that lock 100% into 6–8 Hz (asymmetric $\\tau_E/\\tau_I$ and delayed inhibition) sacrifice sequence generation ($H = {s['asym_tau'][4]:.2f}$ and ${s['delay_I'][4]:.2f}$), whereas rotational $W$ architectures occupy the upper-right quadrant (100% target reliability and high phase diversity), with the Licking BSG achieving continuous rotational waves using physiological $\\tau_V = 18$ ms and modest wiring bias ($\\alpha = 0.68$).
"""
    with open(os.path.join(out_dir, 'BSG_6_8Hz_oscillators_caption.md'), 'w') as fh:
        fh.write(osc_cap)


def run(n_seeds: int = 20, out_dir: str = DEFAULT_OUT,
        plot_only: bool = False, recompute: bool = False, **_):
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, 'sweeps_cache.npz')
    if plot_only or (os.path.exists(cache_path) and not recompute):
        print(f'[load] Loading cached sweeps from {cache_path}', flush=True)
        npz = np.load(cache_path, allow_pickle=False)
        data = {k: npz[k] for k in npz.files}
        updated = False
        if 'ex_ph_E_licking' not in data:
            data.update(_compute_example_details())
            updated = True
        if 'cube_freq' not in data or int(data.get('cube_version', 0)) < 2:
            data.update(_compute_alpha_tau_psi_cube(n_seeds=12))
            updated = True
        if 'v3d_freq' not in data or int(data.get('v3d_version', 0)) < 1:
            data.update(_compute_3d_voxel_grid_20x20x20(n_seeds=8))
            updated = True
        if updated:
            np.savez_compressed(cache_path, **data)
    else:
        data = run_all_sweeps(n_seeds, cache_path)
        data.update(_compute_alpha_tau_psi_cube(n_seeds=12))
        data.update(_compute_3d_voxel_grid_20x20x20(n_seeds=8))
        np.savez_compressed(cache_path, **data)
    save_stats_and_captions(data, out_dir)
    build_sweeps_figure(data, out_dir)
    build_oscillators_figure(data, out_dir)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=DESCRIPTION)
    add_args(p)
    run(**vars(p.parse_args()))
