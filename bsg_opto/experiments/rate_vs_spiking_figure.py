"""Explanatory publication figure comparing a spiking neuron model (LIF)
against the continuous firing-rate model used in the Balanced Sequence
Generator (BSG; Lindén et al., 2022).

Outputs:
    results/rate_vs_spiking/Rate_vs_spiking_BSG.{png,pdf}
    results/rate_vs_spiking/Rate_vs_spiking_BSG_caption.md

Usage:
    python3 bsg_opto/experiments/rate_vs_spiking_figure.py
"""
from __future__ import annotations

import os
import sys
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
from matplotlib.patches import FancyBboxPatch

from bsg_opto.config import NetworkConfig, NeuronConfig, RESULTS_DIR
from bsg_opto.network import BalancedNetwork
from bsg_opto.simulate import f_rate
from bsg_opto.analysis import transfer_slope
from bsg_opto.experiments.opto_threshold_figure import add_panel_label_xy, configure_publication_style

DEFAULT_OUT = os.path.join(RESULTS_DIR, 'rate_vs_spiking')


def _simulate_bsg_full(seed_net: int = 1, D: float = 20.0, T: int = 6000, seed_noise: int = 5):
    """Run the exact BSG rate dynamics (Lindén et al., 2022) and return V(t), R(t), I_rec(t)."""
    net = BalancedNetwork(NetworkConfig(seed=seed_net))
    neuron = NeuronConfig()  # tau_V=50 ms, noise=4.0, threshold=20, gain=1.2, fmax=50
    rng = np.random.default_rng(seed_noise)
    N = net.N
    W = net.W
    V = np.zeros((N, T), dtype=np.float64)
    R = np.zeros((N, T), dtype=np.float64)
    I_rec = np.zeros((N, T), dtype=np.float64)
    a = 1.0 / neuron.tau_V
    for t in range(1, T):
        ir = W @ R[:, t - 1]
        I_rec[:, t] = ir
        itot = ir + D + neuron.noise_ampl * rng.standard_normal(N)
        V[:, t] = V[:, t - 1] + a * (-V[:, t - 1] + itot)
        R[:, t] = f_rate(V[:, t], neuron.threshold, neuron.gain, neuron.fmax)
    return net, neuron, V, R, I_rec


def _simulate_matching_lif(target_rate_hz: np.ndarray, dt_ms: float = 0.2, seed: int = 17):
    """Simulate a single noisy LIF neuron driven by a smooth oscillatory current matching
    a BSG neuron's rhythmic firing-rate modulation (~0.67 Hz, 2-45 sp/s), so the visual
    comparison between discrete LIF spikes and continuous BSG rates is directly comparable.
    """
    n_ms = target_rate_hz.size
    steps_per_ms = int(round(1.0 / dt_ms))
    n_steps = n_ms * steps_per_ms
    t_s = np.arange(n_steps) * (dt_ms * 1e-3)

    # Upsample smooth rate modulation to drive LIF input current
    r_up = np.interp(np.linspace(0, n_ms - 1, n_steps), np.arange(n_ms), target_rate_hz)
    r_norm = np.clip((r_up - r_up.min()) / max(r_up.max() - r_up.min(), 1e-6), 0.0, 1.0)

    # Standard LIF parameters (mV, ms)
    tau_m = 20.0
    V_L = -70.0
    V_th = -50.0
    V_reset = -68.0
    V_spike = 15.0
    t_ref_steps = int(round(2.5 / dt_ms))

    rng = np.random.default_rng(seed)
    V = np.empty(n_steps, dtype=np.float64)
    V[0] = V_L
    spikes = []
    ref = 0
    # Smooth oscillatory drive + noisy background synaptic fluctuations
    I_drive = 14.5 + 12.5 * (r_norm ** 0.95)
    sigma_v = 3.2

    for k in range(1, n_steps):
        if ref > 0:
            V[k] = V_reset
            ref -= 1
            continue
        dv = (dt_ms / tau_m) * (-(V[k - 1] - V_L) + I_drive[k]) + sigma_v * np.sqrt(dt_ms / tau_m) * rng.standard_normal()
        v_next = V[k - 1] + dv
        if v_next >= V_th:
            V[k] = V_spike
            spikes.append(t_s[k])
            ref = t_ref_steps
        else:
            V[k] = v_next

    spikes = np.asarray(spikes, dtype=np.float64)
    # Gaussian-smoothed instantaneous firing rate from spike train (sigma = 80 ms)
    t_rate = np.arange(n_ms) * 1e-3
    sigma_s = 0.085
    if spikes.size:
        diffs = (t_rate[:, None] - spikes[None, :]) / sigma_s
        rate_smooth = np.sum(np.exp(-0.5 * diffs ** 2), axis=1) / (np.sqrt(2.0 * np.pi) * sigma_s)
    else:
        rate_smooth = np.zeros_like(t_rate)

    return t_s, V, spikes, t_rate, rate_smooth, V_th, V_reset


def build_figure(out_dir: str = DEFAULT_OUT):
    configure_publication_style()
    os.makedirs(out_dir, exist_ok=True)

    net, neuron, V_bsg, R_bsg, I_rec = _simulate_bsg_full(seed_net=1, D=20.0, T=6000, seed_noise=5)

    # Pick a clean strongly oscillating excitatory neuron from BSG (3.0 s steady-state window: 2.0-5.0 s)
    t0, t1 = 2000, 5000
    sd_e = R_bsg[:net.N_exc, t0:t1].std(axis=1)
    # Choose an E cell with high modulation and clean trough near 0-5 sp/s
    cands = np.argsort(sd_e)[::-1]
    ex_i = int(cands[2])
    r_ex = R_bsg[ex_i, t0:t1]
    v_ex = V_bsg[ex_i, t0:t1]
    t_bsg = np.arange(t1 - t0) * 1e-3

    # Matching LIF spiking neuron driven by the same rhythmic modulation envelope
    t_lif, v_lif, spk_lif, t_lif_r, r_lif_smooth, v_th_lif, v_rst_lif = _simulate_matching_lif(r_ex, dt_ms=0.2, seed=19)

    # Pick 3 strongly oscillating BSG neurons spaced ~120 deg apart in phase for Panel d
    target_phases = [-np.pi / 2, 0.0, np.pi / 2]
    wave_ids = []
    for tp in target_phases:
        ang_dist = np.abs(np.angle(np.exp(1j * (net.phase[:net.N_exc] - tp))))
        score = sd_e - 8.0 * ang_dist
        wave_ids.append(int(np.argmax(score)))

    # Colors
    COL_SPIKE = '#2B6CB0'    # steel blue (spiking LIF)
    COL_RATE  = '#D64045'    # crimson (BSG rate model)
    COL_GAIN  = '#1D8A99'    # teal (local slope f'(V))
    COL_DARK  = '#1F242B'
    COL_MUTED = '#66707D'
    COL_W1    = '#D95F43'    # phase -90 deg
    COL_W2    = '#1D8A99'    # phase   0 deg
    COL_W3    = '#6A4C93'    # phase +90 deg

    fig = plt.figure(figsize=(7.20, 6.45))

    # =========================================================================
    # Layout across 3 clean visual bands:
    #   Row 1 (y in [0.606, 0.935]): Panel a (Spiking LIF) | Panel b (BSG Rate)
    #   Row 2 (y in [0.278, 0.515]): Panel c (BSG f(V) & f'(V)) | Panel d (BSG wave coupling)
    #   Row 3 (y in [0.020, 0.212]): Panel e (Structured side-by-side comparison table)
    # =========================================================================
    # Panel a: Spiking LIF (equation banner + voltage with spikes + spike train/smoothed rate)
    ax_a_eq  = fig.add_axes([0.062, 0.853, 0.422, 0.080])
    ax_a_v   = fig.add_axes([0.072, 0.720, 0.402, 0.124])
    ax_a_spk = fig.add_axes([0.072, 0.614, 0.402, 0.094])

    # Panel b: BSG Rate model (equation banner + continuous drive V(t) + continuous rate R(t))
    ax_b_eq  = fig.add_axes([0.548, 0.853, 0.428, 0.080])
    ax_b_v   = fig.add_axes([0.558, 0.720, 0.408, 0.124])
    ax_b_r   = fig.add_axes([0.558, 0.614, 0.408, 0.094])

    # Row 2: Panel c (BSG transfer function + gain) and Panel d (BSG continuous wave propagation)
    ax_c = fig.add_axes([0.072, 0.296, 0.378, 0.218])
    ax_d = fig.add_axes([0.558, 0.296, 0.408, 0.218])

    # Row 3: Panel e (Clean comparison table card)
    ax_e = fig.add_axes([0.036, 0.022, 0.930, 0.194])

    # =========================================================================
    # Panel a: Spiking Neuron Model (Leaky Integrate-and-Fire, LIF)
    # =========================================================================
    ax_a_eq.set_xlim(-0.02, 1.02); ax_a_eq.set_ylim(-0.04, 1.04); ax_a_eq.axis('off')
    ax_a_eq.text(0.50, 0.66,
                 r'$\tau_m \frac{dV_i}{dt} = -(V_i - V_L) + R_m \sum_j w_{ij} \sum_k \delta(t - t_j^k) + I_{\mathrm{ext}}$',
                 ha='center', va='center', fontsize=8.4, color='#163A5F')
    ax_a_eq.text(0.50, 0.12,
                 r'Hard threshold: if $V_i \geq V_{\mathrm{th}} \;\Rightarrow\;$ emit spike & reset $V_i \leftarrow V_{\mathrm{reset}}$',
                 ha='center', va='center', fontsize=5.2, fontweight='bold', color=COL_SPIKE)
    ax_a_eq.set_title('Spiking model (e.g., Leaky Integrate-and-Fire)', fontsize=6.8,
                      fontweight='bold', color='#163A5F', pad=6.5)

    ax_a_v.axhline(v_th_lif, color='#C0392B', ls='--', lw=0.75, zorder=2)
    ax_a_v.axhline(v_rst_lif, color='#8894A4', ls=':', lw=0.65, zorder=1)
    ax_a_v.plot(t_lif, v_lif, color=COL_SPIKE, lw=0.52, zorder=3)
    ax_a_v.text(2.97, v_th_lif + 4.0, 'Spike threshold $V_{\\mathrm{th}}$', ha='right', va='bottom',
                fontsize=4.45, color='#C0392B', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.10', fc='white', alpha=0.88, ec='none'), zorder=5)
    ax_a_v.text(2.97, v_rst_lif - 2.0, '$V_{\\mathrm{reset}}$', ha='right', va='top',
                fontsize=4.3, color='#66707D')
    ax_a_v.set_xlim(0, 3.0); ax_a_v.set_ylim(-84, 26)
    ax_a_v.set_xticks([0, 1, 2, 3]); ax_a_v.set_xticklabels([])
    ax_a_v.set_yticks([-70, -50, 0])
    ax_a_v.set_ylabel('Membrane $V$ (mV)', fontsize=5.3, labelpad=2.0)

    # Spike train ticks + smooth rate envelope
    ax_a_spk.vlines(spk_lif, 0.0, 16.0, color=COL_SPIKE, lw=0.58, alpha=0.88, label='Discrete spikes', zorder=2)
    ax_a_spk.plot(t_lif_r, r_lif_smooth, color='#1A1D21', lw=1.15, ls='-', label='Smoothed rate', zorder=4)
    ax_a_spk.set_xlim(0, 3.0); ax_a_spk.set_ylim(-2.0, 56.0)
    ax_a_spk.set_xticks([0, 1, 2, 3]); ax_a_spk.set_yticks([0, 25, 50])
    ax_a_spk.set_xlabel('Time (s)', fontsize=5.3, labelpad=1.8)
    ax_a_spk.set_ylabel('Spikes / rate (sp/s)', fontsize=5.1, labelpad=2.0)
    ax_a_spk.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.88, edgecolor='none',
                    fontsize=4.4, handlelength=1.3, labelspacing=0.18, borderpad=0.15)

    # =========================================================================
    # Panel b: BSG Continuous Firing-Rate Model (Lindén et al., 2022)
    # =========================================================================
    ax_b_eq.set_xlim(-0.02, 1.02); ax_b_eq.set_ylim(-0.04, 1.04); ax_b_eq.axis('off')
    ax_b_eq.text(0.50, 0.66,
                 r'$\tau_V \frac{dV_i}{dt} = -V_i + \sum_j W_{ij}\,R_j(t) + D + \eta_i(t)$',
                 ha='center', va='center', fontsize=8.4, color='#7A1C20')
    ax_b_eq.text(0.50, 0.12,
                 r'No spikes or reset: continuous rate $R_i(t) = f(V_i(t))$ ($\tau_V = 50$ ms, $\sigma_\eta = 4$)',
                 ha='center', va='center', fontsize=5.2, fontweight='bold', color=COL_RATE)
    ax_b_eq.set_title('BSG rate model (Lindén et al., 2022)', fontsize=6.8,
                      fontweight='bold', color='#7A1C20', pad=6.5)

    ax_b_v.axhline(neuron.threshold, color='#777777', ls='--', lw=0.70, zorder=1)
    ax_b_v.plot(t_bsg, v_ex, color='#B83B3F', lw=0.95, zorder=3)
    ax_b_v.text(2.97, neuron.threshold + 2.2, 'Midpoint $V_{\\mathrm{th}} = 20$ (no reset)',
                ha='right', va='bottom', fontsize=4.4, color='#444444',
                bbox=dict(boxstyle='round,pad=0.10', fc='white', alpha=0.88, ec='none'), zorder=5)
    ax_b_v.set_xlim(0, 3.0); ax_b_v.set_ylim(-7, 49)
    ax_b_v.set_xticks([0, 1, 2, 3]); ax_b_v.set_xticklabels([])
    ax_b_v.set_yticks([0, 20, 40])
    ax_b_v.set_ylabel('Input drive $V_i$ (a.u.)', fontsize=5.3, labelpad=2.0)

    ax_b_r.fill_between(t_bsg, 0.0, r_ex, color=COL_RATE, alpha=0.14, lw=0, zorder=1)
    ax_b_r.plot(t_bsg, r_ex, color=COL_RATE, lw=1.20, label='Continuous rate $R_i(t)$', zorder=3)
    ax_b_r.set_xlim(0, 3.0); ax_b_r.set_ylim(-2.0, 56.0)
    ax_b_r.set_xticks([0, 1, 2, 3]); ax_b_r.set_yticks([0, 25, 50])
    ax_b_r.set_xlabel('Time (s)', fontsize=5.3, labelpad=1.8)
    ax_b_r.set_ylabel('Firing rate $R_i$ (sp/s)', fontsize=5.1, labelpad=2.0)
    ax_b_r.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.88, edgecolor='none',
                  fontsize=4.4, handlelength=1.3, borderpad=0.15)

    # =========================================================================
    # Panel c: Exact BSG Asymmetric-tanh Transfer Function f(V) & Local Gain f'(V)
    # =========================================================================
    V_grid = np.linspace(-18.0, 72.0, 400)
    R_grid = f_rate(V_grid, neuron.threshold, neuron.gain, neuron.fmax)
    G_grid = transfer_slope(V_grid, neuron)

    # Subtle shaded zones: rest foot vs. active high-gain band
    ax_c.axvspan(-18, 6, color='#9AA2AE', alpha=0.12, lw=0, zorder=0)
    ax_c.axvspan(13, 27, color='#F6D365', alpha=0.22, lw=0, zorder=0)
    ax_c.axhline(neuron.threshold + neuron.fmax, color='#999999', ls=':', lw=0.65, zorder=1)
    ax_c.axvline(neuron.threshold, color='#777777', ls=':', lw=0.70, zorder=1)

    l_f, = ax_c.plot(V_grid, R_grid, color=COL_RATE, lw=1.65, label='Transfer $R = f(V)$', zorder=4)

    ax_c2 = ax_c.twinx()
    l_g, = ax_c2.plot(V_grid, G_grid, color=COL_GAIN, lw=1.20, ls='--', label="Local gain $f'(V)$", zorder=3)
    ax_c2.spines['top'].set_visible(False)
    ax_c2.spines['right'].set_color(COL_GAIN)
    ax_c2.spines['right'].set_linewidth(0.6)
    ax_c2.tick_params(axis='y', colors=COL_GAIN, labelsize=5.2, length=2.0, width=0.55)
    ax_c2.set_ylim(0.0, 1.52)
    ax_c2.set_yticks([0.0, 0.4, 0.8, 1.2])
    ax_c2.set_ylabel("Slope / gain $f'(V)$", fontsize=5.3, color=COL_GAIN, labelpad=2.5)

    # Mark exact key operating points on f(V) and f'(V)
    r0 = float(f_rate(0.0, neuron.threshold, neuron.gain, neuron.fmax))
    g0 = float(transfer_slope(0.0, neuron))
    ax_c.scatter([0.0, 20.0], [r0, 20.0], s=18, c=[COL_DARK, COL_RATE], edgecolor='white', lw=0.6, zorder=6)
    ax_c2.scatter([0.0, 20.0], [g0, 1.2], s=16, c=COL_GAIN, edgecolor='white', lw=0.55, zorder=6)

    ax_c.annotate(f"Rest ($D=0$)\n$f'(0)={g0:.2f}$",
                  xy=(0.0, r0), xytext=(-16.0, 24.0),
                  fontsize=4.35, color='#333333', ha='left', va='center',
                  arrowprops=dict(arrowstyle='->', lw=0.60, color='#444444', shrinkB=2.5), zorder=7)
    ax_c2.annotate("Peak gain\n$f'(20)=g=1.2$",
                   xy=(20.0, 1.20), xytext=(39.0, 1.07),
                   fontsize=4.35, fontweight='bold', color='#126570', ha='left', va='center',
                   arrowprops=dict(arrowstyle='->', lw=0.60, color=COL_GAIN, shrinkB=2.8), zorder=7)
    ax_c.text(70.5, 72.0, "Ceiling $V_{\\mathrm{th}}+f_{\\max}=70$ sp/s ($f'\\!\\to 0$)",
              ha='right', va='bottom', fontsize=4.2, color='#555555', style='italic')

    # Clean piecewise formula inset in lower-right open corner
    eq_txt = (
        '$V \\leq 20$: $f(V) = 20 + 20\\tanh(g(V-20)/20)$\n'
        '$V > 20$: $f(V) = 20 + 50\\tanh(g(V-20)/50)$'
    )
    ax_c.text(0.98, 0.06, eq_txt, transform=ax_c.transAxes, ha='right', va='bottom',
              fontsize=4.15, linespacing=1.35, color='#222222',
              bbox=dict(boxstyle='round,pad=0.26', fc='white', alpha=0.93, ec='#D0D5DD', lw=0.45), zorder=7)

    ax_c.set_xlim(-18, 72); ax_c.set_ylim(-2, 83)
    ax_c.set_xticks([-10, 0, 20, 40, 60]); ax_c.set_yticks([0, 20, 40, 60])
    ax_c.set_xlabel('Input drive $V$ ($V_{\\mathrm{th}}=20$, $g=1.2$, $f_{\\max}=50$)', fontsize=5.1, labelpad=2.0)
    ax_c.set_ylabel('Firing rate $f(V)$ (sp/s)', fontsize=5.3, color=COL_RATE, labelpad=2.0)
    ax_c.set_title('BSG asymmetric-tanh transfer function & gain', fontsize=6.1, pad=5.0)
    ax_c.legend([l_f, l_g], [l_f.get_label(), l_g.get_label()],
                loc='upper left', frameon=False, fontsize=4.45, handlelength=1.4, labelspacing=0.18)

    # =========================================================================
    # Panel d: How BSG Propagates Rhythms via Continuous Weighted Rates (W @ R)
    # =========================================================================
    phase_lbls = ['$-90°$ (Ext.)', '$0°$ (mid)', '$+90°$ (Flex.)']
    phase_cols = [COL_W1, COL_W2, COL_W3]
    for nid, lbl, col in zip(wave_ids, phase_lbls, phase_cols):
        ax_d.plot(t_bsg, R_bsg[nid, t0:t1], color=col, lw=1.20, label=lbl, zorder=3)

    # Clean phase-delay arrow between first peak of -90 deg (orange) and +90 deg (purple)
    p3_idx = int(np.argmax(R_bsg[wave_ids[2], t0 + 300:t0 + 1100])) + 300
    p1_idx = int(np.argmax(R_bsg[wave_ids[0], t0 + p3_idx:t0 + p3_idx + 1000])) + p3_idx
    y_arr = 54.0
    ax_d.annotate('', xy=(t_bsg[p1_idx], y_arr), xytext=(t_bsg[p3_idx], y_arr),
                  arrowprops=dict(arrowstyle='<->', lw=0.80, color='#333333', mutation_scale=6.0), zorder=6)
    ax_d.text(0.5 * (t_bsg[p3_idx] + t_bsg[p1_idx]), y_arr + 1.8, 'Half-cycle lag (~0.75 s)',
              ha='center', va='bottom', fontsize=4.35, fontweight='bold', color='#333333')

    ax_d.set_xlim(0, 3.0); ax_d.set_ylim(-2, 74)
    ax_d.set_xticks([0, 1, 2, 3]); ax_d.set_yticks([0, 20, 40, 60])
    ax_d.set_xlabel('Time at suprathreshold drive $D = 20$ (s)', fontsize=5.1, labelpad=2.0)
    ax_d.set_ylabel('Firing rate $R_i(t)$ (sp/s)', fontsize=5.3, labelpad=2.0)
    ax_d.set_title('Continuous rate wave in BSG ($N=200$, $C=0.1$, $W\\mathbf{1}=0$)', fontsize=6.0, pad=5.0)
    ax_d.legend(loc='upper center', ncol=3, frameon=False,
                fontsize=4.35, handlelength=1.25, handletextpad=0.30, columnspacing=0.90)

    # =========================================================================
    # Panel e: Crisp Side-by-Side Comparison Card (Spiking vs. BSG Rate Model)
    # =========================================================================
    ax_e.set_xlim(0, 1); ax_e.set_ylim(0, 1); ax_e.axis('off')
    ax_e.text(0.005, 0.99, 'Spiking vs. BSG rate model — key conceptual & mathematical differences',
              ha='left', va='top', fontsize=6.0, fontweight='bold', color=COL_DARK)

    cols_x = [0.00, 0.18, 0.585, 1.00]
    rows = [
        ('Feature', 'Spiking model (e.g., LIF / Hodgkin–Huxley)', 'BSG rate model (Lindén et al., 2022)'),
        ('Neuron output', 'Discrete all-or-none action potentials at times $t_k$', 'Continuous firing rate $R_i(t) \\in [0, 70]$ sp/s'),
        ('Threshold & reset', 'Hard voltage threshold $V_{\\mathrm{th}}$ with post-spike reset & refractoriness', 'No reset; smooth inflection at $V_{\\mathrm{th}} = 20$ (peak slope $g = 1.2$)'),
        ('Synaptic coupling', 'Discrete spike-triggered PSPs / conductances (fast AMPA/GABA)', 'Instantaneous weighted rate sum $\\sum_j W_{ij} R_j$ (Dale, $W\\mathbf{1} = 0$)'),
        ('Membrane dynamics', 'Subthreshold leak $\\tau_m$ (~10–20 ms) + voltage-gated currents', 'Single leaky input filter $\\tau_V = 50$ ms + additive noise ($\\sigma = 4$)'),
        ('Strengths / limits', 'Captures exact spike timing & synchrony; slower to analyze at scale', "Linearizable via Jacobian $f'(V)W$ & fast sweeps; no spike-timing synchrony"),
    ]
    n_r = len(rows)
    y_top = 0.85
    row_h = 0.82 / n_r

    for r_i, (c0, c1, c2) in enumerate(rows):
        y1 = y_top - r_i * row_h
        y0 = y1 - row_h
        ym = 0.5 * (y0 + y1)
        if r_i == 0:
            ax_e.add_patch(FancyBboxPatch((cols_x[0], y0), cols_x[1] - cols_x[0], row_h,
                                          boxstyle='square,pad=0', fc='#2C3440', ec='white', lw=0.6))
            ax_e.add_patch(FancyBboxPatch((cols_x[1], y0), cols_x[2] - cols_x[1], row_h,
                                          boxstyle='square,pad=0', fc='#1F4E79', ec='white', lw=0.6))
            ax_e.add_patch(FancyBboxPatch((cols_x[2], y0), cols_x[3] - cols_x[2], row_h,
                                          boxstyle='square,pad=0', fc='#8C2327', ec='white', lw=0.6))
            ax_e.text(cols_x[0] + 0.012, ym, c0, ha='left', va='center', fontsize=4.8, fontweight='bold', color='white')
            ax_e.text(cols_x[1] + 0.012, ym, c1, ha='left', va='center', fontsize=4.8, fontweight='bold', color='white')
            ax_e.text(cols_x[2] + 0.012, ym, c2, ha='left', va='center', fontsize=4.8, fontweight='bold', color='white')
        else:
            bg = '#F7F8FA' if (r_i % 2 == 1) else '#FFFFFF'
            ax_e.add_patch(FancyBboxPatch((cols_x[0], y0), 1.0, row_h,
                                          boxstyle='square,pad=0', fc=bg, ec='#E2E6EC', lw=0.45))
            ax_e.plot([cols_x[1], cols_x[1]], [y0, y1], color='#E2E6EC', lw=0.45)
            ax_e.plot([cols_x[2], cols_x[2]], [y0, y1], color='#E2E6EC', lw=0.45)
            ax_e.text(cols_x[0] + 0.012, ym, c0, ha='left', va='center', fontsize=4.65, fontweight='bold', color='#22252A')
            ax_e.text(cols_x[1] + 0.012, ym, c1, ha='left', va='center', fontsize=4.55, color='#2A3441')
            ax_e.text(cols_x[2] + 0.012, ym, c2, ha='left', va='center', fontsize=4.55, color='#2A3441')

    # Outer crisp border around table
    ax_e.add_patch(FancyBboxPatch((0.0, y_top - n_r * row_h), 1.0, n_r * row_h,
                                  boxstyle='square,pad=0', fc='none', ec='#B8C0CC', lw=0.65))

    # Bold panel letters a-e
    add_panel_label_xy(fig, 0.014, 0.946, 'a')
    add_panel_label_xy(fig, 0.506, 0.946, 'b')
    add_panel_label_xy(fig, 0.014, 0.534, 'c')
    add_panel_label_xy(fig, 0.506, 0.534, 'd')
    add_panel_label_xy(fig, 0.014, 0.214, 'e')

    pdf_path = os.path.join(out_dir, 'Rate_vs_spiking_BSG.pdf')
    png_path = os.path.join(out_dir, 'Rate_vs_spiking_BSG.png')
    fig.savefig(pdf_path, dpi=600)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    print(f'[plot] Saved {pdf_path} and {png_path}', flush=True)

    caption = f"""**Comparison of spiking neuron models versus the continuous firing-rate model used in the Balanced Sequence Generator (BSG; Lindén et al., 2022).**

**a**, Spiking neuron model (illustrated with a leaky integrate-and-fire [LIF] neuron, $\\tau_m = 20$ ms, $V_L = -70$ mV, $V_{{\\mathrm{{th}}}} = -50$ mV, $V_{{\\mathrm{{reset}}}} = -68$ mV, refractory period 2.5 ms). Top: governing dynamics, in which discrete presynaptic spikes $\\sum_k \\delta(t - t_j^k)$ drive subthreshold voltage fluctuations until $V_i(t)$ crosses a hard spike threshold $V_{{\\mathrm{{th}}}}$, triggering an all-or-none action potential and an immediate voltage reset. Middle: simulated membrane potential $V(t)$ under slow oscillatory synaptic drive (~0.67 Hz). Bottom: resulting discrete spike train (blue vertical ticks) alongside its Gaussian-smoothed firing-rate envelope (black, $\\sigma = 85$ ms, in sp/s).

**b**, Continuous firing-rate model used in the BSG (Lindén et al., 2022; `seed = 1`, suprathreshold global drive $D = 20$). Top: governing equations implemented in `spinalsim.py`: each neuron integrates weighted continuous presynaptic firing rates $\\sum_j W_{{ij}} R_j(t)$, uniform global tonic drive $D$, and independent Gaussian noise $\\eta_i(t)$ ($\\sigma = 4$) through a single leaky filter ($\\tau_V = 50$ ms, discrete step $\\Delta t = 1$ ms), without spike generation or voltage reset. Middle and bottom: continuous input variable $V_i(t)$ (middle, fluctuating smoothly across the inflection point $V_{{\\mathrm{{th}}}} = 20$) and instantaneous firing rate $R_i(t) = f(V_i(t))$ (bottom, in sp/s) for a representative excitatory BSG neuron, tracking the firing-rate envelope directly rather than individual spikes.

**c**, Exact asymmetric-`tanh` firing-rate transfer function $f(V)$ used in the BSG (solid crimson, left axis; $V_{{\\mathrm{{th}}}} = 20$, gain $g = 1.2$, $f_{{\\max}} = 50$ above midpoint, bounding rates smoothly in $[0, 70]$ sp/s) overlaid with its analytical local slope/gain $f'(V)$ (dashed teal, right axis). At rest ($D = 0$, grey shading), neurons sit on the shallow foot ($f(0) = {r0:.2f}$ sp/s, $f'(0) = {g0:.2f}$), keeping effective recurrent coupling weak; raising global tonic drive toward $V_{{\\mathrm{{th}}}} = 20$ (amber shading) shifts neurons onto the peak gain ($f'(20) = g = 1.2$), pushing the linearized Jacobian $\\mathrm{{diag}}(f'(V))W$ across the Hopf instability boundary; pushing drive far above $V_{{\\mathrm{{th}}}}$ drives neurons toward the 70 sp/s saturation ceiling where $f'(V) \\to 0$.

**d**, Continuous rotational wave propagation in the full BSG network ($N = 200$: 100 E / 100 I, $C = 0.1$, exact Dale E/I balance $W\\mathbf{{1}} = 0$, $W_{{\\mathrm{{rad}}}} = 1.0$, $D = 20$). Firing-rate trajectories of three excitatory neurons spaced around the phase cycle ($-90^\\circ$, $0^\\circ$, and $+90^\\circ$) oscillate smoothly in sequence (~0.67 Hz, ~0.75 s half-cycle lag between antagonist pools) driven solely by continuous weighted rate coupling $W R(t)$.

**e**, Summary comparison of discrete spiking models versus the BSG continuous firing-rate model across output representation, thresholding/reset, synaptic coupling, membrane dynamics, and modeling strengths/limitations.
"""
    cap_path = os.path.join(out_dir, 'Rate_vs_spiking_BSG_caption.md')
    with open(cap_path, 'w') as fh:
        fh.write(caption)
    print(f'[caption] Saved {cap_path}', flush=True)


if __name__ == '__main__':
    build_figure()
