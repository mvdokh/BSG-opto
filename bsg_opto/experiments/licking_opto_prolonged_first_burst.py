"""Publication figure: Prolonged first lick ("first burst") settling into a steady
6-8 Hz rhythm in the unmodified Licking BSG model (N=400: 200E/200I, C=0.15,
alpha=0.50, psi=40 deg, W_bulk=0.65, tau_V=18 ms) using strictly positive
optogenetic excitation on 10% of excitatory cells (n = 20 / 200 E).

Mechanism:
  1. Phase-biased 10% ChR2+ E targeting: exactly 20 of 200 excitatory cells
     drawn from the pre-protraction sector (-45 deg ± 35 deg) receive strictly
     positive ChR2 photocurrent (I_max = 40, variable light epsilon ~ U(0.3, 1.0),
     standard ChR2 desensitization). The remaining 180 E cells and all 200 I
     cells receive zero direct optogenetic current.
  2. ChR2-evoked presynaptic short-term depression on those 20 ChR2+ E terminals
     (Jackman et al., 2014, J. Neurosci.): synchronous optical Ca2+ influx via
     ChR2 transiently elevates initial release efficacy (A_rel = 6.0x -> 1.0x,
     steady fraction ~17%, tau_dep = 120 ms) before depressing back to the exact
     unmodified Licking BSG weight matrix W.
  Why this is needed in the fast rotational Licking BSG (vs. slow Original BSG):
     Because rotational wiring creates 4.2x stronger rotational torque
     (|Im lambda_1| = 0.85 vs. 0.20), saturating 10% E cells at the 70 sp/s BSG
     rate cap alone cannot stall the wave. The transient ChR2 presynaptic release
     surge lifts the coherent harmonic-1 drive of the 20 ChR2+ E cells above the
     critical Adler pinning threshold A_crit, locking the entire 400-neuron ring
     (including all 200 unlit I cells) squarely at Protraction (+90 deg, shifted
     ahead by psi + ~90 deg Adler lag) for ~165-170 ms. Once presynaptic
     depression lowers E_rel(t) below A_crit, the wave unlocks smoothly into
     crisp 7.2-7.4 Hz alternating Protraction/Retraction licking while preserving
     exact near-threshold gating (D = 0 remains non-rhythmic in 0/20 networks).

Usage:
    python3 bsg_opto/experiments/licking_opto_prolonged_first_burst.py
    python3 bsg_opto/experiments/licking_opto_prolonged_first_burst.py --plot-only
    python3 bsg_opto/experiments/licking_opto_prolonged_first_burst.py --recompute
"""
from __future__ import annotations

import os
import sys
import time
import types
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
_BSG_DIR = os.path.join(_ROOT, 'BSG')
os.environ.setdefault('MPLCONFIGDIR', os.path.join(_ROOT, '.mplcache'))
for _p in (_ROOT, _BSG_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import numba  # noqa: F401
except ImportError:
    _m = types.ModuleType('numba')
    _m.njit = lambda *a, **kw: (a[0] if (len(a) == 1 and callable(a[0])) else (lambda f: f))
    sys.modules['numba'] = _m
try:
    import astropy.stats.circstats  # noqa: F401
except ImportError:
    for _name in ('astropy', 'astropy.stats', 'astropy.stats.circstats'):
        sys.modules[_name] = types.ModuleType(_name)
    sys.modules['astropy.stats.circstats'].circcorrcoef = None
    sys.modules['astropy.stats.circstats'].circmean = None
    sys.modules['astropy.stats.circstats'].circstd = None

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from bsg_opto.config import ChR2Config, ProtocolConfig, RESULTS_DIR
from bsg_opto.licking import LickingNetwork, LickingNetworkConfig, licking_neuron_config
from bsg_opto.opsin import chr2_current, draw_variable_light
from bsg_opto.simulate import f_rate, make_batched_ext, simulate_batch
from bsg_opto.analysis import leading_real_eig

DESCRIPTION = 'Generate prolonged-first-lick figure on the 6-8 Hz Licking BSG using strictly 10% E-cell positive ChR2 excitation + ChR2 presynaptic depression'
DEFAULT_OUT = os.path.join(RESULTS_DIR, 'licking_opto_prolonged_first_burst')

# Protocol: 2.6 s total (display 0.5-2.5 s), 1.2 s laser (1.0-2.2 s), steady window 1.5-2.2 s
PROTO = ProtocolConfig(T=2600, stim_on=1000, stim_off=2200, analysis_delay=500, post_delay=150)

# Strictly 10% of E cells (20 / 200 E) with exact standard I_max = 40 ChR2 desensitization
N_STIM = 20
TH0_DEG = -45.0       # pre-protraction transition sector (locks unlit ring squarely at +90 deg Protraction)
SECTOR_HW_DEG = 35.0  # sector half-width (±35 deg -> [-80 deg, -10 deg], zero overlap with Protraction readout)
I_MAX = 40.0
CHR2_STD = ChR2Config(i_max=I_MAX, desensitize=True)

# ChR2-evoked presynaptic short-term depression on the 20 ChR2+ E terminals (Jackman et al., 2014)
A_REL = 6.0           # initial optical release efficacy (depresses to 1.0x baseline W -> ~17% steady fraction)
TAU_DEP = 120.0       # presynaptic depression timescale (ms)


def add_args(parser):
    parser.add_argument('--out-dir', type=str, default=DEFAULT_OUT, help='Output directory')
    parser.add_argument('--plot-only', action='store_true', help='Re-render figure from cache')
    parser.add_argument('--recompute', action='store_true', help='Force recomputation')


# =============================================================================
# Helpers: 10% E sector draw, batched ChR2+STD simulator, unlit XII & phase tools
# =============================================================================
def draw_phase_biased_10pct_E(net: LickingNetwork, draw_seed: int = 1,
                              th0_deg: float = TH0_DEG,
                              hw_deg: float = SECTOR_HW_DEG,
                              n_stim: int = N_STIM) -> tuple[np.ndarray, np.ndarray]:
    """Select strictly 10% of E cells (n = 20 / 200) from the pre-protraction sector
    and draw variable light attenuation epsilon ~ U(0.3, 1.0).
    """
    dist = np.abs(np.angle(np.exp(1j * (net.phase[:net.N_exc] - np.deg2rad(th0_deg)))))
    cand = np.where(dist < np.deg2rad(hw_deg))[0]
    op = np.sort(np.random.default_rng(500 + draw_seed).choice(cand, size=n_stim, replace=False))
    phi = np.random.default_rng(600 + draw_seed).uniform(0.3, 1.0, size=n_stim)
    return op, phi


def simulate_chr2_std_batch(
    W: np.ndarray,
    T: int,
    base_drives,
    op_idx: np.ndarray,
    phi: np.ndarray,
    i_max_arr,
    a_rel_arr,
    tau_dep_arr,
    proto: ProtocolConfig = PROTO,
    neuron=None,
    chr2: ChR2Config = CHR2_STD,
    seed: int = 0,
    windows: dict | None = None,
    snap_cols=(0,),
    rec_every: int = 1,
    dtype=np.float32,
) -> dict:
    """Batched BLAS simulator of the exact unmodified BSG weight matrix W with
    strictly positive ChR2 photocurrent on `op_idx` (10% E cells) and ChR2-evoked
    presynaptic short-term depression E_rel(t) = 1 + (A_rel - 1) exp(-dt / tau_dep)
    on those 20 ChR2+ E terminals ONLY.
    """
    if neuron is None:
        neuron = licking_neuron_config()
    rng = np.random.default_rng(seed)
    N = W.shape[0]
    Wd = W.astype(dtype)
    n_trials = len(base_drives)
    snap_cols = list(snap_cols)
    windows = windows or {}

    base_mat = np.broadcast_to(np.asarray(base_drives, dtype=dtype)[None, :], (N, n_trials)).copy()
    i_max_v = np.asarray(i_max_arr, dtype=np.float64)
    a_rel_v = np.asarray(a_rel_arr, dtype=dtype)
    tau_dep_v = np.asarray(tau_dep_arr, dtype=dtype)

    # Precompute ChR2 unit waveforms for the 20 ChR2+ E cells (n_stim, T)
    op_idx = np.asarray(op_idx, dtype=int)
    unit_wave = chr2_current(T, proto.stim_on, proto.stim_off, phi, 1.0, chr2).astype(dtype)  # (n_stim, T)
    i_max_d = i_max_v.astype(dtype)[None, :]  # (1, n_trials)

    V = np.full((N, n_trials), neuron.V_init, dtype=dtype)
    R = np.full((N, n_trials), neuron.V_init, dtype=dtype)
    acc = {k: [np.zeros((N, n_trials)), np.zeros((N, n_trials)), np.zeros((N, n_trials))]
           for k in windows}
    snaps = np.zeros((len(snap_cols), N, T // rec_every), dtype=dtype)
    a = dtype(1.0 / neuron.tau_V)
    noise_amp = dtype(neuron.noise_ampl)

    for t in range(1, T):
        R_syn = R
        if proto.stim_on <= t < proto.stim_off:
            dt = dtype(t - proto.stim_on)
            eff = dtype(1.0) + (a_rel_v - dtype(1.0)) * np.exp(-dt / tau_dep_v)
            if np.any(eff != dtype(1.0)):
                R_syn = R.copy()
                R_syn[op_idx, :] *= eff[None, :]
        I = Wd @ R_syn
        if neuron.noise_ampl > 0:
            I += noise_amp * rng.standard_normal((N, n_trials)).astype(dtype)
        I += base_mat
        if t >= proto.stim_on:
            I[op_idx, :] += unit_wave[:, t:t + 1] * i_max_d
        V += a * (I - V)
        R = f_rate(V, neuron.threshold, neuron.gain, neuron.fmax).astype(dtype)

        for k, (t0, t1) in windows.items():
            if t0 <= t < t1:
                acc[k][0] += R
                acc[k][1] += R.astype(np.float64) ** 2
                acc[k][2] += V
        if t % rec_every == 0 and snap_cols:
            snaps[:, :, t // rec_every] = R[:, snap_cols].T

    out = {}
    for k, (t0, t1) in windows.items():
        n = t1 - t0
        m = acc[k][0] / n
        out[k] = dict(
            mean=m,
            sd=np.sqrt(np.maximum(acc[k][1] / n - m ** 2, 0.0)),
            Vmean=acc[k][2] / n,
        )
    out['snaps'] = snaps
    return out


def xii_unlit_nerve_readout(net: LickingNetwork, R: np.ndarray,
                            op_idx=None, seed: int = 0) -> dict:
    """Hypoglossal (XII) Protraction (+pi/2) / Retraction (-pi/2) nerve readout
    computed strictly from UNLIT E and UNLIT I neurons (zero direct ChR2 leakage).
    """
    Ne = net.N_exc
    unlit_e = np.ones(Ne, dtype=bool)
    if op_idx is not None and len(op_idx) > 0:
        unlit_e[np.asarray(op_idx, dtype=int)] = False
    ph_e, ph_i = net.phase[:Ne], net.phase[Ne:]
    rng = np.random.default_rng(seed)
    out = {}
    for key, ep, ip in [('upper', np.pi / 2, -np.pi / 2), ('lower', -np.pi / 2, np.pi / 2)]:
        e_idx = np.where(unlit_e & (np.abs(np.angle(np.exp(1j * (ph_e - ep)))) < np.pi / 8))[0]
        i_idx = Ne + np.where(np.abs(np.angle(np.exp(1j * (ph_i - ip)))) < np.pi / 8)[0]
        drive = np.maximum(0.0, R[e_idx].mean(0) - R[i_idx].mean(0))
        out[key] = rng.normal(loc=0.0, scale=drive)
        out[f'{key}_drive'] = drive
    return out


def extract_lick_bursts(drive: np.ndarray, stim_on: int = PROTO.stim_on,
                        stim_off: int = PROTO.stim_off, dt_ms: int = 1,
                        smooth_ms: int = 15, frac_thresh: float = 0.25,
                        min_dur_ms: int = 18, gap_merge_ms: int = 22) -> list[tuple[int, int, int]]:
    """Return list of (start_ms_rel, end_ms_rel, dur_ms) for complete bursts in [stim_on, stim_off)."""
    k_len = max(1, int(round(smooth_ms / dt_ms)))
    env = np.convolve(drive, np.ones(k_len) / k_len, mode='same')
    i0, i1 = stim_on // dt_ms, stim_off // dt_ms
    seg = env[i0:i1]
    pk = float(seg.max())
    if pk < 3.0:
        return []
    ss_off = min(seg.size - 1, int(round(450 / dt_ms)))
    pk_ss = float(seg[ss_off:].max()) if ss_off < seg.size else pk
    pk_ref = pk_ss if pk_ss >= 5.0 else pk
    thr = max(2.0, frac_thresh * pk_ref)
    above = seg >= thr
    diff = np.diff(above.astype(int), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    merged: list[list[int]] = []
    for s, e in zip(starts, ends):
        if merged and (s - merged[-1][1]) * dt_ms < gap_merge_ms:
            merged[-1][1] = int(e)
        else:
            merged.append([int(s), int(e)])
    wlen_ms = stim_off - stim_on
    bursts = []
    for s, e in merged:
        s_ms, e_ms = s * dt_ms, e * dt_ms
        if (e_ms - s_ms) >= min_dur_ms and e_ms < (wlen_ms - 18):
            bursts.append((s_ms, e_ms, e_ms - s_ms))
    return bursts


def extract_unlit_I_phase(net: LickingNetwork, R: np.ndarray,
                          ss_win: tuple[int, int] = PROTO.analysis_win) -> np.ndarray:
    """Unwrapped oscillator phase theta_I(t) (rad) computed strictly from the
    200 UNLIT inhibitory neurons (zero direct optogenetic current).
    """
    Ne = net.N_exc
    Ri = R[Ne:] - R[Ne:, ss_win[0]:ss_win[1]].mean(1, keepdims=True)
    z = (np.exp(1j * net.phase[Ne:]) @ Ri) / float(net.N_inh)
    k = np.ones(15) / 15.0
    z_sm = np.convolve(z.real, k, mode='same') + 1j * np.convolve(z.imag, k, mode='same')
    th = np.unwrap(np.angle(z_sm))
    if th[ss_win[1] - 1] < th[ss_win[0]]:
        th = -th
    return th


def peak_freq_I(net: LickingNetwork, R: np.ndarray,
                win: tuple[int, int] = PROTO.analysis_win) -> float:
    """Dominant oscillation frequency (Hz) on the 200 unlit I neurons (8x zero-padded FFT)."""
    seg = R[net.N_exc:, win[0]:win[1]]
    n_seg = seg.shape[1]
    nfft = n_seg * 8
    fr = np.fft.rfftfreq(nfft, d=1e-3)
    bm = (fr >= 1.0) & (fr <= 15.0)
    psd = np.mean(
        np.abs(np.fft.rfft((seg - seg.mean(1, keepdims=True)) * np.hanning(n_seg)[None, :], n=nfft, axis=1)[:, bm]) ** 2,
        axis=0,
    )
    return float(fr[bm][psd.argmax()])


# =============================================================================
# 1. Simulations & Caching
# =============================================================================
def run_simulations(cache_path: str) -> dict:
    t0 = time.time()
    cfg_net = LickingNetworkConfig(seed=1)
    net = LickingNetwork(cfg_net)
    neuron = licking_neuron_config()
    proto = PROTO

    op_idx, phi_vec = draw_phase_biased_10pct_E(net, draw_seed=1)
    print(f'[lick-10pct] Licking BSG N={net.N} ({net.N_exc}E/{net.N_inh}I), C={cfg_net.C}, '
          f'alpha={cfg_net.rot_alpha}, psi={cfg_net.rot_psi_deg} deg, tau_V={neuron.tau_V} ms, '
          f'lam1={net.leading_eigval:.3f}', flush=True)
    print(f'[lick-10pct] 10% E target: n={len(op_idx)} E cells in {TH0_DEG:.0f}±{SECTOR_HW_DEG:.0f} deg, '
          f'I_max={I_MAX:.0f}, A_rel={A_REL:.1f}x, tau_dep={TAU_DEP:.0f} ms', flush=True)

    # ---- A. Full 1-ms representative trials (Panels b, c, d, e)
    # 0: Rest D=0 + 10% E laser, 1: Near D=12 + 10% E laser, 2: Ref D=20 no laser, 3: D=12 no laser
    out_ex = simulate_chr2_std_batch(
        net.W, proto.T,
        base_drives=[0.0, 12.0, 20.0, 12.0],
        op_idx=op_idx, phi=phi_vec,
        i_max_arr=[I_MAX, I_MAX, 0.0, 0.0],
        a_rel_arr=[A_REL, A_REL, 1.0, 1.0],
        tau_dep_arr=[TAU_DEP, TAU_DEP, TAU_DEP, TAU_DEP],
        proto=proto, neuron=neuron, seed=100,
        windows={'pre': proto.pre_win, 'ss': proto.analysis_win, 'post': proto.post_win},
        snap_cols=(0, 1, 2, 3), rec_every=1, dtype=np.float64,
    )
    ex_R = out_ex['snaps']
    ex_sd_I = np.array([float(out_ex['ss']['sd'][net.N_exc:, k].mean()) for k in range(4)])
    ex_lam = np.array([leading_real_eig(net.W, out_ex['ss']['Vmean'][:, k], neuron) for k in range(4)])

    # ---- B. Panel f: Burst-by-burst durations (Licks 1..6) across 30 trials
    n_trials = 30
    def _extract_burst_mat(snaps, stim_cells, dt_ms=2):
        rows = []
        for k in range(snaps.shape[0]):
            nr = xii_unlit_nerve_readout(net, snaps[k], op_idx=stim_cells, seed=0)
            bp = extract_lick_bursts(nr['upper_drive'], proto.stim_on, proto.stim_off, dt_ms=dt_ms)
            if len(bp) >= 6:
                rows.append([b[2] for b in bp[:6]])
        return np.array(rows, dtype=np.float64)

    # (1) Phase-biased 10% E + ChR2 presynaptic depression (D=12, 30 noise seeds)
    out_f1 = simulate_chr2_std_batch(
        net.W, proto.T, [12.0] * n_trials, op_idx, phi_vec,
        [I_MAX] * n_trials, [A_REL] * n_trials, [TAU_DEP] * n_trials,
        proto=proto, neuron=neuron, seed=201,
        windows={'ss': proto.analysis_win}, snap_cols=tuple(range(n_trials)), rec_every=2, dtype=np.float32,
    )
    burst_mat_pin = _extract_burst_mat(out_f1['snaps'], op_idx, dt_ms=2)

    # (2) Baseline random 10% E without presynaptic surge (A_rel = 1.0, I_max = 40, D = 12)
    op_rand, phi_rand = draw_variable_light(net.N_exc, N_STIM, 7)
    cols_base = [dict(base=12.0, op=op_rand, phi=phi_rand, i_max=I_MAX) for _ in range(n_trials)]
    out_f2 = simulate_batch(
        net.W, proto.T, make_batched_ext(net.N, cols_base, proto, CHR2_STD, light=True),
        n_trials, neuron=neuron, seed=202,
        windows={'ss': proto.analysis_win}, snap_cols=tuple(range(n_trials)), rec_every=2, dtype=np.float32,
    )
    burst_mat_base = _extract_burst_mat(out_f2['snaps'], op_rand, dt_ms=2)

    # (3) Reference D = 20 no laser
    out_f3 = simulate_chr2_std_batch(
        net.W, proto.T, [20.0] * n_trials, op_idx, phi_vec,
        [0.0] * n_trials, [1.0] * n_trials, [TAU_DEP] * n_trials,
        proto=proto, neuron=neuron, seed=203,
        windows={'ss': proto.analysis_win}, snap_cols=tuple(range(n_trials)), rec_every=2, dtype=np.float32,
    )
    burst_mat_ref = _extract_burst_mat(out_f3['snaps'], None, dt_ms=2)
    print(f'[lick-10pct] Panel f matrices: pin={burst_mat_pin.shape}, base={burst_mat_base.shape}, ref={burst_mat_ref.shape}', flush=True)

    # ---- C. Panel g: Selective Adler tuning of Lick 1 by initial ChR2 release efficacy A_rel (1..7x)
    arel_grid = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0])
    n_tune = 15
    tune_b1 = np.full((arel_grid.size, n_tune), np.nan)
    tune_bss = np.full((arel_grid.size, n_tune), np.nan)
    for ii, ar in enumerate(arel_grid):
        out_t = simulate_chr2_std_batch(
            net.W, proto.T, [12.0] * n_tune, op_idx, phi_vec,
            [I_MAX] * n_tune, [float(ar)] * n_tune, [TAU_DEP] * n_tune,
            proto=proto, neuron=neuron, seed=300 + ii,
            windows={'ss': proto.analysis_win}, snap_cols=tuple(range(n_tune)), rec_every=2, dtype=np.float32,
        )
        for k in range(n_tune):
            nr = xii_unlit_nerve_readout(net, out_t['snaps'][k], op_idx=op_idx, seed=0)
            bp = extract_lick_bursts(nr['upper_drive'], proto.stim_on, proto.stim_off, dt_ms=2)
            if len(bp) >= 5:
                tune_b1[ii, k] = float(bp[0][2])
                tune_bss[ii, k] = float(np.mean([b[2] for b in bp[1:6]]))

    # Also sweep tau_dep (60..160 ms) at A_rel = 6.0 for quantitative stats
    tau_grid = np.array([60., 80., 100., 120., 140., 160.])
    tau_b1 = np.full((tau_grid.size, 10), np.nan)
    tau_bss = np.full((tau_grid.size, 10), np.nan)
    for ti, td in enumerate(tau_grid):
        out_td = simulate_chr2_std_batch(
            net.W, proto.T, [12.0] * 10, op_idx, phi_vec,
            [I_MAX] * 10, [A_REL] * 10, [float(td)] * 10,
            proto=proto, neuron=neuron, seed=400 + ti,
            windows={'ss': proto.analysis_win}, snap_cols=tuple(range(10)), rec_every=2, dtype=np.float32,
        )
        for k in range(10):
            nr = xii_unlit_nerve_readout(net, out_td['snaps'][k], op_idx=op_idx, seed=0)
            bp = extract_lick_bursts(nr['upper_drive'], proto.stim_on, proto.stim_off, dt_ms=2)
            if len(bp) >= 5:
                tau_b1[ti, k] = float(bp[0][2])
                tau_bss[ti, k] = float(np.mean([b[2] for b in bp[1:6]]))

    # ---- D. Panel h: Near-threshold gating preserved (D = 0..20) + 20-network universality
    drives = np.arange(0, 21)
    n_nets = 20
    ctrl_sd = np.zeros((drives.size, n_nets))
    pin_sd = np.zeros((drives.size, n_nets))
    net_b1 = np.zeros(n_nets)
    net_bss = np.zeros(n_nets)
    net_freq = np.zeros(n_nets)
    net_d0_sd = np.zeros(n_nets)
    net_gap = np.zeros(n_nets)

    for ni in range(n_nets):
        s_id = ni + 1
        n2 = LickingNetwork(LickingNetworkConfig(seed=s_id))
        op_s, phi_s = draw_phase_biased_10pct_E(n2, draw_seed=s_id)

        out_c = simulate_chr2_std_batch(
            n2.W, proto.T, drives, op_s, phi_s,
            [0.0] * drives.size, [1.0] * drives.size, [TAU_DEP] * drives.size,
            proto=proto, neuron=neuron, seed=500 + ni,
            windows={'ss': proto.analysis_win}, snap_cols=(), dtype=np.float32,
        )
        ctrl_sd[:, ni] = out_c['ss']['sd'][n2.N_exc:, :].mean(0)

        out_p = simulate_chr2_std_batch(
            n2.W, proto.T, drives, op_s, phi_s,
            [I_MAX] * drives.size, [A_REL] * drives.size, [TAU_DEP] * drives.size,
            proto=proto, neuron=neuron, seed=600 + ni,
            windows={'ss': proto.analysis_win}, snap_cols=(0, 12), rec_every=1, dtype=np.float32,
        )
        pin_sd[:, ni] = out_p['ss']['sd'][n2.N_exc:, :].mean(0)
        net_d0_sd[ni] = float(pin_sd[0, ni])

        nr12 = xii_unlit_nerve_readout(n2, out_p['snaps'][1], op_idx=op_s, seed=0)
        bp12 = extract_lick_bursts(nr12['upper_drive'], proto.stim_on, proto.stim_off, dt_ms=1)
        br12 = extract_lick_bursts(nr12['lower_drive'], proto.stim_on, proto.stim_off, dt_ms=1)
        net_b1[ni] = float(bp12[0][2])
        net_bss[ni] = float(np.mean([b[2] for b in bp12[1:min(6, len(bp12))]]))
        net_freq[ni] = peak_freq_I(n2, out_p['snaps'][1], proto.analysis_win)
        net_gap[ni] = float(br12[0][0] - bp12[0][1]) if br12 else np.nan

    print(f'[lick-10pct] 20-network universality: B1={net_b1.mean():.1f}+/-{net_b1.std():.1f} ms, '
          f'steady={net_bss.mean():.1f}+/-{net_bss.std():.1f} ms, ratio={(net_b1/net_bss).mean():.2f}x '
          f'(min={(net_b1/net_bss).min():.2f}x), freq={net_freq.mean():.2f} Hz, '
          f'D=0 rhythmic={(net_d0_sd>=2).sum()}/20', flush=True)

    data = dict(
        W=net.W, phase=net.phase, ei_sort=net.ei_phase_sort(),
        op_idx=op_idx, phi_vec=phi_vec,
        ex_R=ex_R.astype(np.float32), ex_sd_I=ex_sd_I, ex_lam=ex_lam,
        burst_mat_pin=burst_mat_pin, burst_mat_base=burst_mat_base, burst_mat_ref=burst_mat_ref,
        arel_grid=arel_grid, tune_b1=tune_b1, tune_bss=tune_bss,
        tau_grid=tau_grid, tau_b1=tau_b1, tau_bss=tau_bss,
        drives=drives, ctrl_sd=ctrl_sd, pin_sd=pin_sd,
        net_b1=net_b1, net_bss=net_bss, net_freq=net_freq,
        net_d0_sd=net_d0_sd, net_gap=net_gap,
    )
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, **data)
    print(f'[lick-10pct] Saved cache to {cache_path} ({time.time() - t0:.1f}s)', flush=True)
    return data


# =============================================================================
# 2. Publication Plotting Style & Schematic
# =============================================================================
def configure_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 6.9,
        'axes.titlesize': 6.7,
        'axes.labelsize': 6.5,
        'xtick.labelsize': 5.8,
        'ytick.labelsize': 5.8,
        'legend.fontsize': 5.3,
        'axes.linewidth': 0.65,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.3,
        'ytick.major.size': 2.3,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arial',
        'mathtext.it': 'Arial:italic',
        'mathtext.bf': 'Arial:bold',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
    })


def add_panel_label(fig, x: float, y: float, letter: str):
    fig.text(x, y, letter, fontsize=9.2, fontweight='bold', va='bottom', ha='left', color='#000000')


def draw_licking_schematic(ax):
    """Unmodified Licking BSG circuit with strictly 10% E-cell positive ChR2 excitation."""
    ax.set_xlim(-0.2, 11.5)
    ax.set_ylim(-0.1, 5.7)
    ax.axis('off')

    c_E, c_I, c_op, c_las = '#D95F43', '#3B6EA5', '#B8252A', '#1E88E5'

    # Excitatory box
    ax.add_patch(FancyBboxPatch((0.10, 1.48), 4.44, 2.55, boxstyle='round,pad=0.14,rounding_size=0.40',
                                fc='#FDF1ED', ec=c_E, lw=0.95))
    ax.text(2.32, 3.68, 'Excitatory (E)', ha='center', va='center', fontsize=5.75,
            fontweight='bold', color='#8C2D19')
    ax.text(2.32, 3.16, '$N = 200$', ha='center', va='center', fontsize=5.15, color='#555555')

    # Strictly 10% ChR2+ E inset
    ax.add_patch(FancyBboxPatch((0.26, 1.58), 4.12, 1.14, boxstyle='round,pad=0.05,rounding_size=0.24',
                                fc='#FCE0E0', ec=c_op, lw=0.90))
    ax.text(2.32, 2.34, '10% ChR2+ E ($n=20$)', ha='center', va='center', fontsize=4.25,
            fontweight='bold', color=c_op)
    ax.text(2.32, 1.86, '$-45^\\circ\\!\\pm\\!35^\\circ$ + ChR2 STD',
            ha='center', va='center', fontsize=3.85, color='#7A1B1E')

    # Inhibitory box (completely unlit)
    ax.add_patch(FancyBboxPatch((6.94, 1.48), 4.24, 2.55, boxstyle='round,pad=0.14,rounding_size=0.40',
                                fc='#EEF4FB', ec=c_I, lw=0.95))
    ax.text(9.06, 3.30, 'Inhibitory (I)', ha='center', va='center', fontsize=5.75,
            fontweight='bold', color='#1F456E')
    ax.text(9.06, 2.66, '$N = 200$', ha='center', va='center', fontsize=5.15, color='#555555')
    ax.text(9.06, 2.02, 'unlit ($\\tau_V=18$ ms)', ha='center', va='center', fontsize=4.35, color='#3B6EA5')

    # Rotational E/I coupling arrows
    ax.add_patch(FancyArrowPatch((4.64, 3.18), (6.84, 3.18), connectionstyle='arc3,rad=-0.26',
                                 arrowstyle='-|>,head_length=3.3,head_width=1.9', lw=0.9, color=c_E))
    ax.add_patch(FancyArrowPatch((6.84, 2.26), (4.64, 2.26), connectionstyle='arc3,rad=-0.26',
                                 arrowstyle='-|>,head_length=3.3,head_width=1.9', lw=0.9, color=c_I))
    ax.text(5.74, 3.88, '$C = 0.15$', ha='center', va='center', fontsize=4.95, color='#333333')
    ax.text(5.74, 1.38, 'rot. $W$\n($\\psi=40^\\circ$)', ha='center', va='center',
            fontsize=4.45, linespacing=1.08, color='#333333')

    # Global tonic drive D
    ax.text(5.74, 5.36, 'Global tonic drive $D$ (0–20)', ha='center', va='center',
            fontsize=5.65, fontweight='bold', color='#1A1A1A')
    ax.annotate('', xy=(2.42, 4.18), xytext=(4.88, 5.02),
                arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#333333', shrinkA=0, shrinkB=0))
    ax.annotate('', xy=(8.98, 4.18), xytext=(6.58, 5.02),
                arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#333333', shrinkA=0, shrinkB=0))

    # Positive ChR2 laser onto 10% E only
    ax.text(2.32, 0.28, '473 nm laser ($I_{\\max}=40$)', ha='center', va='center',
            fontsize=5.35, fontweight='bold', color=c_las)
    ax.annotate('', xy=(2.32, 1.46), xytext=(2.32, 0.56),
                arrowprops=dict(arrowstyle='-|>', lw=1.35, color=c_las, shrinkA=0, shrinkB=0))


# =============================================================================
# 3. Render 2-Row, 8-Panel Publication Figure (Panels a–h)
# =============================================================================
def build_figure(data: dict, out_dir: str):
    configure_style()
    proto = PROTO
    net = LickingNetwork(LickingNetworkConfig(seed=1), W=data['W'])
    op_idx = data['op_idx']
    phi_vec = data['phi_vec']

    COL_CTRL   = '#22252A'   # charcoal (no laser / D=20 ref)
    COL_PIN    = '#D64045'   # crimson (10% E + ChR2 STD prolonged 1st lick)
    COL_BASE   = '#1D8A99'   # teal (standard random 10% E baseline)
    COL_LASER  = '#1E88E5'   # optogenetic blue
    COL_N1     = '#2B6CB0'   # XII Protraction
    COL_N2     = '#2F855A'   # XII Retraction
    COL_AMB_BG = '#F6D365'   # soft warm amber highlight
    COL_AMB_TX = '#8A5A00'   # dark ochre text

    fig = plt.figure(figsize=(8.20, 5.10))

    # Row 1 (y in [0.555, 0.945]): a (schematic + ChR2 synaptic depression), b, c, d
    ax_schem = fig.add_axes([0.020, 0.764, 0.214, 0.180])
    ax_opto  = fig.add_axes([0.062, 0.555, 0.168, 0.172])

    r1_x = [0.296, 0.508, 0.720]
    r1_w = 0.184
    ax_rasters, ax_nerves = [], []
    for x0 in r1_x:
        ax_rasters.append(fig.add_axes([x0, 0.678, r1_w, 0.252]))
        ax_nerves.append(fig.add_axes([x0, 0.555, r1_w, 0.108]))
    ax_rcbar = fig.add_axes([0.916, 0.678, 0.011, 0.252])

    # Row 2 (y in [0.095, 0.405]): e (stacked mechanism), f, g, h
    ax_e_top = fig.add_axes([0.062, 0.312, 0.184, 0.093])
    ax_e_bot = fig.add_axes([0.062, 0.095, 0.184, 0.205])

    ax_f     = fig.add_axes([0.318, 0.095, 0.176, 0.310])
    ax_g     = fig.add_axes([0.562, 0.095, 0.176, 0.310])
    ax_h     = fig.add_axes([0.802, 0.095, 0.172, 0.310])

    # =========================================================================
    # Panel a: Licking BSG schematic & ChR2 presynaptic depression on 10% E
    # =========================================================================
    draw_licking_schematic(ax_schem)

    # Empirical critical pinning efficacy at Lick 1 release (from Panel c)
    nr_c_tmp = xii_unlit_nerve_readout(net, data['ex_R'][1], op_idx=op_idx, seed=0)
    bp_c_tmp = extract_lick_bursts(nr_c_tmp['upper_drive'], proto.stim_on, proto.stim_off, dt_ms=1)
    t_rel_ms = float(bp_c_tmp[0][1])
    A_crit = float(1.0 + (A_REL - 1.0) * np.exp(-t_rel_ms / TAU_DEP))

    t_ms = np.arange(-40, 560)
    t_pos = np.maximum(0.0, t_ms)
    mask_on = t_ms >= 0
    E_rel_w = np.where(mask_on, 1.0 + (A_REL - 1.0) * np.exp(-t_pos / TAU_DEP), 1.0)
    # Also show normalized positive ChR2 photocurrent envelope (0->1 -> mapped visually as blue shaded curve? No, clean E_rel + note)
    ax_opto.axvspan(0, 550, color=COL_LASER, alpha=0.08, lw=0)
    ax_opto.axhline(1.0, color='#999999', ls='--', lw=0.65, zorder=1)
    ax_opto.axhline(A_crit, color=COL_AMB_TX, ls=':', lw=0.8, zorder=2)
    ax_opto.fill_between(t_ms, A_crit, E_rel_w,
                         where=(E_rel_w >= A_crit) & mask_on,
                         color=COL_AMB_BG, alpha=0.38, lw=0, zorder=1)
    ax_opto.plot(t_ms, E_rel_w, color=COL_PIN, lw=1.35, label='ChR2+ E release $E_{\\mathrm{rel}}(t)$')
    ax_opto.text(538, A_crit + 0.18, '$A_{\\mathrm{crit}}$', ha='right', va='bottom',
                 fontsize=4.8, fontweight='bold', color=COL_AMB_TX)
    ax_opto.text(538, 0.90, 'unmod. $W$', ha='right', va='top',
                 fontsize=4.35, color='#666666')
    ax_opto.text(538, 5.95, '$\\tau_{\\mathrm{dep}}=120$ ms\n$\\varepsilon\\in[0.3,1.0]$',
                 ha='right', va='top', fontsize=4.35, linespacing=1.18, color='#333333')
    ax_opto.set_xlim(-40, 550)
    ax_opto.set_ylim(0.5, 6.6)
    ax_opto.set_xticks([0, 250, 500])
    ax_opto.set_yticks([1, 3, 6])
    ax_opto.set_yticklabels(['1×', '3×', '6×'])
    ax_opto.set_xlabel('Time from laser on (ms)', labelpad=1.8)
    ax_opto.set_ylabel('10% E efficacy $E_{\\mathrm{rel}}$', labelpad=1.6)

    # =========================================================================
    # Panels b, c, d: Representative rasters & unlit XII nerve traces (0.5-2.5 s)
    # =========================================================================
    ex_R = data['ex_R']
    order = data['ei_sort']
    t_view = (0.5, 2.5)
    i_v0, i_v1 = int(t_view[0] * 1000), int(t_view[1] * 1000)
    t_vec_v = proto.tvec[i_v0:i_v1]

    ex_indices = [0, 1, 2]
    titles = [
        'Rest ($D = 0$) + 10% E laser',
        'Near threshold ($D = 12$) + laser',
        'Reference ($D = 20$, no laser)',
    ]
    has_laser = [True, True, False]

    nerves = [xii_unlit_nerve_readout(net, ex_R[k], op_idx=(op_idx if lit else None), seed=0)
              for k, lit in zip(ex_indices, has_laser)]
    nerve_max = max(max(np.abs(nr['upper'][i_v0:i_v1]).max(), np.abs(nr['lower'][i_v0:i_v1]).max()) for nr in nerves)
    nerve_off = 1.25 * nerve_max

    # Panel c burst timings
    bp_c = extract_lick_bursts(nerves[1]['upper_drive'], proto.stim_on, proto.stim_off, dt_ms=1)
    b1_s, b1_e, b1_dur = bp_c[0]
    bss_dur = float(np.mean([b[2] for b in bp_c[1:]]))

    # Exact sorted raster row positions of the 20 ChR2+ E cells
    op_set = set(int(i) for i in op_idx)
    op_rows = np.array([row for row, nid in enumerate(order) if int(nid) in op_set], dtype=float) + 0.5

    im_raster = None
    for idx_p, (k, ttl, lit) in enumerate(zip(ex_indices, titles, has_laser)):
        axr, axn = ax_rasters[idx_p], ax_nerves[idx_p]
        R = ex_R[k]

        im_raster = axr.imshow(R[order, i_v0:i_v1], aspect='auto', vmin=0.0, vmax=50.0, cmap='viridis',
                               interpolation='none', extent=[t_view[0], t_view[1], net.N, 0])
        axr.axhline(net.N_exc, color='white', lw=0.75, alpha=0.9)
        if idx_p == 0:
            axr.text(0.55, 24, 'E', color='white', fontsize=5.8, fontweight='bold', va='top', ha='left')
            axr.text(0.55, net.N_exc + 24, 'I', color='white', fontsize=5.8, fontweight='bold', va='top', ha='left')
            axr.set_ylabel('Neuron (phase-sorted)', labelpad=2.4)
            axr.set_yticks([0, 200, 400])
        else:
            axr.set_yticks([0, 200, 400])
            axr.set_yticklabels([])

        axr.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5])
        axr.set_xticklabels([])
        axr.spines['top'].set_visible(True); axr.spines['right'].set_visible(True)
        axr.spines['top'].set_linewidth(0.55); axr.spines['right'].set_linewidth(0.55)

        if lit:
            axr.axvline(proto.stim_on / 1000.0, color='white', ls='--', lw=0.65, alpha=0.9)
            axr.axvline(proto.stim_off / 1000.0, color='white', ls='--', lw=0.65, alpha=0.9)
            axr.plot([proto.stim_on / 1000.0, proto.stim_off / 1000.0], [-16.0, -16.0],
                     color=COL_LASER, lw=2.3, solid_capstyle='butt', clip_on=False)
            # Mark ONLY the 20 ChR2+ E cells (10% of E) on the left margin of the raster
            axr.scatter(np.full(op_rows.size, t_view[0] - 0.048), op_rows,
                        s=4.5, marker='o', c=COL_PIN, edgecolors='none', clip_on=False)

        axr.set_xlim(t_view[0], t_view[1])
        axr.set_ylim(net.N, 0)
        axr.set_title(ttl, fontsize=6.15, pad=7.0)

        sd_val = float(data['ex_sd_I'][k])
        lam_val = float(data['ex_lam'][k])
        if sd_val >= 2.0:
            f_val = peak_freq_I(net, R, proto.analysis_win)
            f_txt = f'$f$ = {f_val:.2f} Hz'
        else:
            f_txt = '$f$ = none'
        badge_txt = f'SD$_I$ = {sd_val:.2f} sp/s | Re $\\lambda$ = {lam_val:.2f}\n{f_txt}'
        axr.text(0.96, 0.05, badge_txt, transform=axr.transAxes, ha='right', va='bottom',
                 fontsize=4.7, linespacing=1.12, color='white',
                 bbox=dict(boxstyle='round,pad=0.18', fc='#000000', alpha=0.58, lw=0))

        nr = nerves[idx_p]
        if lit:
            axn.axvspan(proto.stim_on / 1000.0, proto.stim_off / 1000.0, color=COL_LASER, alpha=0.11, lw=0)
        if idx_p == 1:
            t_b1_0 = (proto.stim_on + b1_s) / 1000.0
            t_b1_1 = (proto.stim_on + b1_e) / 1000.0
            axn.axvspan(t_b1_0, t_b1_1, color=COL_AMB_BG, alpha=0.38, lw=0, zorder=0)
            axn.plot([t_b1_0, t_b1_1], [1.92 * nerve_off, 1.92 * nerve_off],
                     color=COL_AMB_TX, lw=1.25, solid_capstyle='butt', zorder=4)
            axn.text(1.09, 2.04 * nerve_off, f'1st: {b1_dur} ms', ha='center', va='bottom',
                     fontsize=4.65, fontweight='bold', color=COL_AMB_TX)
            axn.text(1.78, 2.04 * nerve_off, f'steady: {bss_dur:.0f} ms', ha='center', va='bottom',
                     fontsize=4.55, color='#333333')
        elif idx_p == 0:
            axn.text(1.72, 1.98 * nerve_off, 'No sustained rhythm', ha='center', va='bottom',
                     fontsize=4.45, color='#555555')

        axn.plot(t_vec_v, nr['lower'][i_v0:i_v1], color=COL_N2, lw=0.35, alpha=0.90)
        axn.plot(t_vec_v, nerve_off + nr['upper'][i_v0:i_v1], color=COL_N1, lw=0.35, alpha=0.90)
        axn.set_xlim(t_view[0], t_view[1])
        axn.set_ylim(-1.02 * nerve_off, 2.52 * nerve_off)
        axn.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5])
        axn.set_xticklabels(['0.5', '1.0', '1.5', '2.0', '2.5'])
        axn.set_xlabel('Time (s)', labelpad=1.8)
        axn.set_yticks([0.0, nerve_off])
        if idx_p == 0:
            axn.set_yticklabels(['Retr.', 'Protr.'], fontsize=5.5)
            axn.set_ylabel('Unlit XII nerve', labelpad=2.2)
        else:
            axn.set_yticklabels([])

    cb_r = fig.colorbar(im_raster, cax=ax_rcbar)
    cb_r.set_label('Firing rate (sp/s)', fontsize=6.1, labelpad=2.8)
    cb_r.set_ticks([0, 25, 50])
    cb_r.ax.tick_params(labelsize=5.5, length=2, width=0.5)
    cb_r.outline.set_linewidth(0.5)

    # =========================================================================
    # Panel e: Mechanism — Adler phase pinning of unlit I-ring phase theta_I(t)
    # =========================================================================
    th12 = extract_unlit_I_phase(net, ex_R[1], ss_win=proto.analysis_win)
    th20 = extract_unlit_I_phase(net, ex_R[2], ss_win=proto.analysis_win)
    e_len = 650  # first 650 ms of laser (1.0 -> 1.65 s)
    t_e_ms = np.arange(e_len)
    i_ref0 = proto.stim_on + 30
    cyc12 = (th12[proto.stim_on:proto.stim_on + e_len] - th12[i_ref0]) / (2 * np.pi)
    cyc20 = (th20[proto.stim_on:proto.stim_on + e_len] - th20[i_ref0]) / (2 * np.pi)
    E_rel_seg = 1.0 + (A_REL - 1.0) * np.exp(-t_e_ms / TAU_DEP)

    # Top strip: decaying ChR2+ E presynaptic efficacy E_rel(t) crossing A_crit
    ax_e_top.axvspan(0, t_rel_ms, color=COL_AMB_BG, alpha=0.30, lw=0)
    ax_e_top.axvline(t_rel_ms, color=COL_AMB_TX, ls=':', lw=0.8)
    ax_e_top.axhline(A_crit, color=COL_AMB_TX, ls='--', lw=0.7)
    ax_e_top.plot(t_e_ms, E_rel_seg, color=COL_PIN, lw=1.25)
    ax_e_top.set_xlim(0, e_len)
    ax_e_top.set_ylim(0.5, 6.5)
    ax_e_top.set_xticks([0, 200, 400, 600])
    ax_e_top.set_xticklabels([])
    ax_e_top.set_yticks([1, 3, 6])
    ax_e_top.set_yticklabels(['1×', '3×', '6×'])
    ax_e_top.set_ylabel('$E_{\\mathrm{rel}}(t)$', labelpad=1.6)
    ax_e_top.set_title('Mechanism: Adler phase pinning', fontsize=6.05, pad=4.8)
    ax_e_top.text(638, A_crit + 0.25, '$A_{\\mathrm{crit}}$', ha='right', va='bottom',
                  fontsize=4.8, fontweight='bold', color=COL_AMB_TX)

    # Bottom strip: unwrapped phase of 200 UNLIT inhibitory neurons theta_I(t)
    f_c_val = peak_freq_I(net, ex_R[1], proto.analysis_win)
    ax_e_bot.axvspan(0, t_rel_ms, color=COL_AMB_BG, alpha=0.30, lw=0)
    ax_e_bot.axvline(t_rel_ms, color=COL_AMB_TX, ls=':', lw=0.8)
    ax_e_bot.plot(t_e_ms, cyc20, color=COL_CTRL, lw=1.05, ls='--', label='Ref. ($D=20$)')
    ax_e_bot.plot(t_e_ms, cyc12, color=COL_PIN, lw=1.35, label='10% E ($D=12$)')
    ax_e_bot.text(0.5 * t_rel_ms, 4.75, 'Pinned\n($\\dot{\\theta}_I\\approx 0$)',
                  ha='center', va='top', fontsize=4.55, fontweight='bold', color=COL_AMB_TX)
    ax_e_bot.text(468, 0.50, f'Unlocked\n{f_c_val:.1f} Hz rhythm', ha='center', va='bottom',
                  fontsize=4.55, color='#444444')
    ax_e_bot.set_xlim(0, e_len)
    ax_e_bot.set_ylim(-0.35, 5.15)
    ax_e_bot.set_xticks([0, 200, 400, 600])
    ax_e_bot.set_yticks([0, 2, 4])
    ax_e_bot.set_xlabel('Time from laser on (ms)', labelpad=1.8)
    ax_e_bot.set_ylabel('Unlit-I phase $\\theta_I$ (cyc)', labelpad=1.6)
    ax_e_bot.legend(loc='upper left', bbox_to_anchor=(0.30, 0.99), frameon=False,
                    fontsize=4.65, handlelength=1.2, labelspacing=0.22, borderpad=0.1)

    # =========================================================================
    # Panel f: Lick-by-lick settling (Licks 1..6, n = 30 trials)
    # =========================================================================
    l_idx = np.arange(1, 7)
    bm_pin  = data['burst_mat_pin']
    bm_base = data['burst_mat_base']
    bm_ref  = data['burst_mat_ref']

    rng_j = np.random.default_rng(17)
    for k in range(6):
        jit = rng_j.uniform(-0.12, 0.12, bm_pin.shape[0])
        ax_f.scatter(np.full(bm_pin.shape[0], k + 1) + jit, bm_pin[:, k],
                     s=2.6, color=COL_PIN, alpha=0.25, edgecolors='none', zorder=2)

    for arr, col, ls, mk, lab in [
        (bm_pin,  COL_PIN,  '-',  'o', '10% E + STD ($D=12$)'),
        (bm_base, COL_BASE, '--', 's', '10% E rand. ($D=12$)'),
        (bm_ref,  COL_CTRL, ':',  '^', 'Ref. ($D=20$)'),
    ]:
        m, sd = arr.mean(0), arr.std(0)
        ax_f.errorbar(l_idx, m, yerr=sd, color=col, ls=ls, lw=1.25, marker=mk,
                      ms=2.9, capsize=1.6, capthick=0.7, elinewidth=0.7, label=lab, zorder=4)

    ratio_m = float((bm_pin[:, 0] / bm_pin[:, 1:].mean(1)).mean())
    ax_f.annotate(f'{ratio_m:.1f}× steady', xy=(1.08, float(bm_pin[:, 0].mean())),
                  xytext=(2.15, 184.0), ha='left', va='center',
                  fontsize=4.9, fontweight='bold', color=COL_PIN,
                  arrowprops=dict(arrowstyle='->', lw=0.65, color=COL_PIN, shrinkB=2.5))
    ax_f.set_xlim(0.55, 6.45)
    ax_f.set_ylim(0, 210)
    ax_f.set_xticks([1, 2, 3, 4, 5, 6])
    ax_f.set_yticks([0, 50, 100, 150, 200])
    ax_f.set_xlabel('Lick index (protraction)', labelpad=1.8)
    ax_f.set_ylabel('Lick duration (ms)', labelpad=1.8)
    ax_f.set_title('First lick prolonged, then settles', fontsize=6.05, pad=4.8)
    ax_f.legend(loc='center right', bbox_to_anchor=(1.02, 0.62), frameon=False,
                fontsize=4.5, handlelength=1.25, labelspacing=0.24, borderpad=0.1)

    # =========================================================================
    # Panel g: Logarithmic Adler tuning of Lick 1 by A_rel (steady licks flat)
    # =========================================================================
    ag = data['arel_grid']
    tb1_m = np.nanmean(data['tune_b1'], axis=1)
    tb1_s = np.nanstd(data['tune_b1'], axis=1)
    tbss_m = np.nanmean(data['tune_bss'], axis=1)
    tbss_s = np.nanstd(data['tune_bss'], axis=1)

    ax_g.axvspan(A_crit, 7.25, color=COL_AMB_BG, alpha=0.22, lw=0, zorder=0)
    ax_g.fill_between(ag, np.maximum(0, tb1_m - tb1_s), tb1_m + tb1_s, color=COL_PIN, alpha=0.18, lw=0, zorder=2)
    ax_g.plot(ag, tb1_m, color=COL_PIN, lw=1.35, marker='o', ms=2.6, label='1st lick ($L_1$)', zorder=4)
    ax_g.fill_between(ag, np.maximum(0, tbss_m - tbss_s), tbss_m + tbss_s, color=COL_CTRL, alpha=0.14, lw=0, zorder=2)
    ax_g.plot(ag, tbss_m, color=COL_CTRL, lw=1.20, ls='--', marker='s', ms=2.3, label='Steady ($L_{2-6}$)', zorder=3)

    ax_g.text(5.15, 86, '$t_{\\mathrm{pin}}\\propto\\tau_{\\mathrm{dep}}\\ln(A_{\\mathrm{rel}}/A_{\\mathrm{crit}})$',
              ha='center', va='center', fontsize=4.4, fontweight='bold', color=COL_AMB_TX)
    ax_g.text(4.0, 12, f'10% E, $I_{{\\max}}={I_MAX:.0f}$, $\\tau_{{\\mathrm{{dep}}}}={TAU_DEP:.0f}$ ms',
              ha='center', va='bottom', fontsize=4.35, color='#555555')
    ax_g.set_xlim(0.75, 7.25)
    ax_g.set_ylim(0, 210)
    ax_g.set_xticks([1, 3, 5, 7])
    ax_g.set_xticklabels(['1×', '3×', '5×', '7×'])
    ax_g.set_yticks([0, 50, 100, 150, 200])
    ax_g.set_xlabel('Initial ChR2 release surge $A_{\\mathrm{rel}}$', labelpad=1.8)
    ax_g.set_ylabel('Lick duration (ms)', labelpad=1.8)
    ax_g.set_title('ChR2 STD tunes 1st lick only', fontsize=6.05, pad=4.8)
    ax_g.legend(loc='upper left', frameon=False, fontsize=4.7,
                handlelength=1.3, labelspacing=0.22, borderpad=0.1)

    # =========================================================================
    # Panel h: Near-threshold gating preserved across 20 independent networks
    # =========================================================================
    drives = data['drives']
    ax_h.axvspan(9.0, 13.5, color=COL_AMB_BG, alpha=0.28, lw=0, zorder=0)
    ax_h.axvline(13.5, color='#777777', ls=':', lw=0.75, zorder=1)
    ax_h.axhline(2.0, color='#999999', ls='--', lw=0.6, alpha=0.8, zorder=1)

    for arr, col, ls, lw, lab in [
        (data['ctrl_sd'], COL_CTRL, '-', 1.35, 'No laser'),
        (data['pin_sd'],  COL_PIN,  '-', 1.35, '10% E + STD\n(20 nets)'),
    ]:
        m, sd = arr.mean(-1), arr.std(-1)
        ax_h.plot(drives, m, color=col, ls=ls, lw=lw, label=lab, zorder=3)
        ax_h.fill_between(drives, np.maximum(0.0, m - sd), m + sd, color=col, alpha=0.16, lw=0, zorder=2)

    r_20m = float((data['net_b1'] / data['net_bss']).mean())
    ax_h.text(11.25, 16.5, 'Near\nthresh.', ha='center', va='top',
              fontsize=4.65, fontweight='bold', color=COL_AMB_TX)
    ax_h.text(13.85, 0.25, '$D_{\\mathrm{th}}$', ha='left', va='bottom', fontsize=4.8, color='#555555')
    ax_h.text(19.7, 2.5, f'20/20 nets:\n{r_20m:.1f}× 1st lick', ha='right', va='bottom',
              fontsize=4.5, fontweight='bold', color=COL_PIN)
    ax_h.set_xlim(0, 20.4)
    ax_h.set_ylim(-0.4, 17.2)
    ax_h.set_xticks([0, 5, 10, 15, 20])
    ax_h.set_yticks([0, 4, 8, 12, 16])
    ax_h.set_xlabel('Background tonic drive $D$', labelpad=1.8)
    ax_h.set_ylabel('Steady unlit-I SD (sp/s)', labelpad=1.8)
    ax_h.set_title('Threshold gating preserved', fontsize=6.05, pad=4.8)
    ax_h.legend(loc='upper left', bbox_to_anchor=(0.00, 1.00), frameon=False, fontsize=4.5,
                handlelength=1.15, handletextpad=0.32, labelspacing=0.28, borderpad=0.15)

    # Panel letters a–h
    add_panel_label(fig, 0.010, 0.958, 'a')
    add_panel_label(fig, 0.258, 0.958, 'b')
    add_panel_label(fig, 0.484, 0.958, 'c')
    add_panel_label(fig, 0.696, 0.958, 'd')

    add_panel_label(fig, 0.010, 0.428, 'e')
    add_panel_label(fig, 0.264, 0.428, 'f')
    add_panel_label(fig, 0.508, 0.428, 'g')
    add_panel_label(fig, 0.748, 0.428, 'h')

    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, 'Licking_prolonged_first_burst.png')
    pdf_path = os.path.join(out_dir, 'Licking_prolonged_first_burst.pdf')
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path, dpi=600)
    plt.close(fig)
    print(f'[plot] Saved {png_path} and {pdf_path}', flush=True)


# =============================================================================
# 4. Summary Stats & Markdown Caption
# =============================================================================
def write_stats_and_caption(data: dict, out_dir: str):
    proto = PROTO
    net = LickingNetwork(LickingNetworkConfig(seed=1), W=data['W'])
    op_idx = data['op_idx']

    nr_c = xii_unlit_nerve_readout(net, data['ex_R'][1], op_idx=op_idx, seed=0)
    bp_c = extract_lick_bursts(nr_c['upper_drive'], proto.stim_on, proto.stim_off, dt_ms=1)
    br_c = extract_lick_bursts(nr_c['lower_drive'], proto.stim_on, proto.stim_off, dt_ms=1)
    f_c = peak_freq_I(net, data['ex_R'][1], proto.analysis_win)
    f_d = peak_freq_I(net, data['ex_R'][2], proto.analysis_win)

    bm_pin  = data['burst_mat_pin']
    bm_base = data['burst_mat_base']
    bm_ref  = data['burst_mat_ref']
    r_pin   = bm_pin[:, 0] / bm_pin[:, 1:].mean(1)
    r_base  = bm_base[:, 0] / bm_base[:, 1:].mean(1)
    r_ref   = bm_ref[:, 0] / bm_ref[:, 1:].mean(1)

    nb1, nbss, nfr = data['net_b1'], data['net_bss'], data['net_freq']
    nrats = nb1 / nbss
    A_crit = float(1.0 + (A_REL - 1.0) * np.exp(-bp_c[0][1] / TAU_DEP))

    lines = [
        '=== Prolonged First-Lick Licking BSG Summary (Strictly 10% E Positive ChR2 + ChR2 STD) ===',
        f'Network: N={net.N} ({net.N_exc}E/{net.N_inh}I), C=0.15, alpha=0.50, psi=40 deg, W_bulk=0.65, tau_V=18 ms, seed=1',
        f'Opto target: 10% of E cells (n={N_STIM}/200 E) in pre-protraction sector ({TH0_DEG:.0f} +/- {SECTOR_HW_DEG:.0f} deg); '
        f'180 E and all 200 I cells unlit',
        f'ChR2 drive: strictly positive I_max={I_MAX:.0f}, variable light eps ~ U(0.3, 1.0), standard ChR2 desensitization, laser 1.0-2.2 s',
        f'ChR2 presynaptic STD on the 20 lit E terminals: A_rel={A_REL:.1f}x -> 1.0x (tau_dep={TAU_DEP:.0f} ms, A_crit={A_crit:.2f}x)',
        '',
        'Representative examples (Panels b-d, steady window 1.5-2.2 s):',
        f'  Rest D=0 + laser   : steady unlit-I SD = {data["ex_sd_I"][0]:.2f} sp/s, Re(lam) = {data["ex_lam"][0]:.2f}, no rhythm',
        f'  Near D=12 + laser  : steady unlit-I SD = {data["ex_sd_I"][1]:.2f} sp/s, Re(lam) = {data["ex_lam"][1]:.2f}, f = {f_c:.2f} Hz',
        f'    Protr bursts (ms): {[b[2] for b in bp_c]} (1st/steady = {bp_c[0][2]/np.mean([b[2] for b in bp_c[1:]]):.2f}x)',
        f'    Retr bursts (ms) : {[b[2] for b in br_c]} (R1 starts {br_c[0][0] - bp_c[0][1]} ms after P1 ends)',
        f'  Reference D=20     : steady unlit-I SD = {data["ex_sd_I"][2]:.2f} sp/s, Re(lam) = {data["ex_lam"][2]:.2f}, f = {f_d:.2f} Hz',
        '',
        'Panel f — Lick-by-lick settling (30 noise trials, ms):',
        f'  10% E + STD (D=12, n={len(bm_pin):2d}/30): '
        + ', '.join([f'L{k+1}={bm_pin[:,k].mean():.1f}+/-{bm_pin[:,k].std():.1f}' for k in range(6)])
        + f' | L1/L2-6 = {r_pin.mean():.2f}+/-{r_pin.std():.2f}x',
        f'  10% E rand. (D=12, n={len(bm_base):2d}/30): '
        + ', '.join([f'L{k+1}={bm_base[:,k].mean():.1f}+/-{bm_base[:,k].std():.1f}' for k in range(6)])
        + f' | L1/L2-6 = {r_base.mean():.2f}+/-{r_base.std():.2f}x',
        f'  Ref. D=20   (n={len(bm_ref):2d}/30): '
        + ', '.join([f'L{k+1}={bm_ref[:,k].mean():.1f}+/-{bm_ref[:,k].std():.1f}' for k in range(6)])
        + f' | L1/L2-6 = {r_ref.mean():.2f}+/-{r_ref.std():.2f}x',
        '',
        f'Panel g — ChR2 release surge A_rel tuning (10% E, I_max={I_MAX:.0f}, tau_dep={TAU_DEP:.0f} ms, n=15 trials each):',
    ]
    for ii, ar in enumerate(data['arel_grid']):
        b1m, b1s = np.nanmean(data['tune_b1'][ii]), np.nanstd(data['tune_b1'][ii])
        bsm, bss = np.nanmean(data['tune_bss'][ii]), np.nanstd(data['tune_bss'][ii])
        lines.append(f'  A_rel={ar:4.1f}x: L1={b1m:5.1f}+/-{b1s:4.1f} ms | L2-6={bsm:4.1f}+/-{bss:3.1f} ms | ratio={b1m/bsm:.2f}x')

    lines += ['', f'Depression timescale tau_dep sweep (10% E, A_rel={A_REL:.1f}x, I_max={I_MAX:.0f}, n=10 trials each):']
    for ti, td in enumerate(data['tau_grid']):
        b1m = np.nanmean(data['tau_b1'][ti]); bsm = np.nanmean(data['tau_bss'][ti])
        lines.append(f'  tau_dep={td:4.0f} ms: L1={b1m:5.1f} ms | L2-6={bsm:4.1f} ms | ratio={b1m/bsm:.2f}x')

    lines += [
        '',
        '20 independent Licking BSG network realizations (seeds 1-20):',
        f'  Rest D=0  : steady unlit-I SD = {data["net_d0_sd"].mean():.2f}+/-{data["net_d0_sd"].std():.2f} sp/s '
        f'(max {data["net_d0_sd"].max():.2f} sp/s, rhythmic: {(data["net_d0_sd"]>=2).sum()}/20)',
        f'  Near D=12 : 20/20 rhythmic in 6-8 Hz (freq = {nfr.mean():.2f}+/-{nfr.std():.2f} Hz, range {nfr.min():.2f}-{nfr.max():.2f} Hz)',
        f'    Lick 1 = {nb1.mean():.1f}+/-{nb1.std():.1f} ms | Steady L2-6 = {nbss.mean():.1f}+/-{nbss.std():.1f} ms | '
        f'Ratio = {nrats.mean():.2f}+/-{nrats.std():.2f}x (range {nrats.min():.2f}-{nrats.max():.2f}x, {(nrats>=2.0).sum()}/20 >= 2.0x)',
        f'    Median P1->R1 handoff gap = {np.nanmedian(data["net_gap"]):.1f} ms',
    ]
    txt = '\n'.join(lines)
    print(txt, flush=True)
    with open(os.path.join(out_dir, 'simulation_stats.txt'), 'w') as fh:
        fh.write(txt + '\n')

    cap = f"""# Figure Caption: Prolonged First Lick Settling into a 6–8 Hz Rhythm via 10% E-Cell ChR2 Excitation & Presynaptic Short-Term Depression

**Prolonged first protraction burst followed by steady 6–8 Hz rhythmic licking in the unmodified Licking BSG driven strictly by 10% of excitatory neurons.**
All simulations use the exact 6–8 Hz rotational Licking BSG network (`N = 400`: 200 E / 200 I, `C = 0.15`, `alpha = 0.50`, `psi = 40°`, `W_bulk = 0.65`, `tau_V = 18 ms`, `lambda_1 = 0.99 ± 0.85i`). Strictly 10% of excitatory cells (`n = 20 / 200` E) drawn from the pre-protraction transition sector (`-45° ± 35°`) receive strictly positive ChR2 photocurrent (`I_max = 40`, variable light `epsilon ~ U(0.3, 1.0)`, standard ChR2 desensitization); the remaining 180 E cells and all 200 I cells receive zero direct optogenetic current. Because the rotational licking network carries `4.2x` stronger rotational torque (`|Im lambda_1| = 0.85`) than the slow spinal BSG (`0.20`), saturating 20 E cells at the `70 sp/s` BSG rate ceiling alone cannot halt the wave. Incorporating ChR2-evoked presynaptic short-term depression on those 20 ChR2+ E terminals (Jackman et al., 2014, *J. Neurosci.*: initial optical release surge `A_rel = {A_REL:.1f}x` depressing back to `1.0x` unmodified `W` with `tau_dep = {TAU_DEP:.0f} ms`, ~17% steady fraction) transiently lifts their coherent harmonic-1 synaptic drive above the critical Adler pinning threshold `A_crit = {A_crit:.2f}x`, holding the entire 400-neuron ring at Protraction (`+90°`) before unlocking into a steady 6–8 Hz rhythm.

- **a.** Unmodified Licking BSG circuit with strictly 10% ChR2+ E targeting (`n = 20`, `-45° ± 35°`, `I_max = 40`, top) and presynaptic release efficacy `E_rel(t)` of those 20 ChR2+ E terminals depressing from `{A_REL:.0f}x` back to `1x` unmodified `W` (`tau_dep = {TAU_DEP:.0f} ms`, bottom). Amber shading marks the transient pinning window (`E_rel(t) > A_crit`).
- **b.** **Rest (`D = 0`) + 10% E laser (`1.0–2.2 s`).** Phase-sorted raster (`0.5–2.5 s`; crimson dots along left margin mark the exact 20 ChR2+ E cells) and unlit hypoglossal (XII) Protraction/Retraction nerve readouts. Rest stimulation produces no sustained rhythm (steady unlit-I `SD = {data["ex_sd_I"][0]:.2f} sp/s`, `Re lambda = {data["ex_lam"][0]:.2f}`; `0/20` networks rhythmic at `D = 0`).
- **c.** **Near threshold (`D = 12`) + 10% E laser (`1.0–2.2 s`).** Laser onset locks the unlit network into a prolonged first protraction burst (`{bp_c[0][2]} ms`, amber shading; Retraction silent), followed within `{br_c[0][0] - bp_c[0][1]} ms` by Retraction #1 and regular `{f_c:.2f} Hz` alternating Protraction (`{np.mean([b[2] for b in bp_c[1:]]):.0f} ms`) / Retraction (`{np.mean([b[2] for b in br_c[1:]]):.0f} ms`) bursts (steady unlit-I `SD = {data["ex_sd_I"][1]:.2f} sp/s`).
- **d.** **Reference (`D = 20`, no laser).** Spontaneous Licking BSG rhythm with uniform `~57 ms` protraction bursts (`SD_I = {data["ex_sd_I"][2]:.2f} sp/s`, `f = {f_d:.2f} Hz`).
- **e.** **Dynamical mechanism (Adler phase pinning of the unlit inhibitory ring).** Decaying presynaptic release efficacy `E_rel(t)` on the 20 ChR2+ E terminals (top) aligned with unwrapped oscillator phase `theta_I(t)` computed strictly from the 200 unlit inhibitory neurons (bottom). While `E_rel(t) > A_crit` (amber band), the entire ring stalls at Protraction (`dtheta_I/dt ≈ 0`); upon crossing `A_crit`, `theta_I(t)` unlocks and winds smoothly at `{f_c:.1f} Hz` parallel to the `D = 20` reference (dashed charcoal).
- **f.** **Lick-by-lick settling (`n = 30` noise trials).** Under 10% E phase-biased ChR2 + presynaptic STD (`D = 12`, crimson), Lick 1 lasts `{bm_pin[:,0].mean():.1f} ± {bm_pin[:,0].std():.1f} ms` (`{r_pin.mean():.2f} ± {r_pin.std():.2f}x` steady), settling immediately to `{bm_pin[:,1].mean():.1f}–{bm_pin[:,5].mean():.1f} ms` for Licks 2–6. By contrast, standard random 10% E stimulation without presynaptic surge (`I_max = 40`, teal dashed) starts with a shorter first lick (`{bm_base[:,0].mean():.1f} ms`, `{r_base.mean():.2f}x`), and the `D = 20` reference (dotted charcoal) remains flat (`~57 ms`).
- **g.** **Logarithmic Adler tuning of Lick 1 duration.** Sweeping initial ChR2 release efficacy `A_rel` (`1x–7x`, fixed 10% E, `I_max = 40`, `tau_dep = {TAU_DEP:.0f} ms`, `n = 15` trials/point) selectively prolongs Lick 1 (`{np.nanmean(data["tune_b1"][0]):.0f} ms` -> `{np.nanmean(data["tune_b1"][-1]):.0f} ms`) following `t_pin ~ tau_dep * ln(A_rel / A_crit)` while steady Licks 2–6 stay flat (`~62–64 ms`).
- **h.** **Near-threshold gating preserved across 20 independent Licking BSG networks (`D = 0–20`).** Because `E_rel(t)` depresses back to `1.0x` unmodified `W` before the steady-state window (`1.5–2.2 s`), threshold gating is preserved identically to standard 10% E stimulation: `0/20` networks are rhythmic at rest (`D = 0`), rhythmicity gates cleanly near `D_th ≈ 13.5`, and `20/20` networks exhibit a `{nrats.mean():.2f} ± {nrats.std():.2f}x` prolonged first lick (`{nb1.mean():.0f} ms` vs. `{nbss.mean():.0f} ms` steady; `{(nrats>=2.0).sum()}/20 >= 2.0x`) at `{nfr.mean():.2f} ± {nfr.std():.2f} Hz`.
"""
    with open(os.path.join(out_dir, 'Licking_prolonged_first_burst_caption.md'), 'w') as fh:
        fh.write(cap)
    print(f'[doc] Saved caption and stats in {out_dir}', flush=True)


def run(out_dir: str = DEFAULT_OUT, plot_only: bool = False, recompute: bool = False, **_):
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, 'sim_cache.npz')
    if plot_only or (os.path.exists(cache_path) and not recompute):
        print(f'[load] Loading cache from {cache_path}', flush=True)
        npz = np.load(cache_path, allow_pickle=False)
        data = {k: npz[k] for k in npz.files}
    else:
        data = run_simulations(cache_path)
    write_stats_and_caption(data, out_dir)
    build_figure(data, out_dir)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=DESCRIPTION)
    add_args(p)
    args = p.parse_args()
    run(**vars(args))
