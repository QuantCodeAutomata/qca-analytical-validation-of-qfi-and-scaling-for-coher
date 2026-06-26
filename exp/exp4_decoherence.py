"""Experiment 4: Robustness of non-Gaussian metrological advantage under noise channels.

Applies pure dephasing and zero-temperature damping to mth-phase states and
pump-regularized multisqueezed states, then computes noisy QFI and finds the
first critical noise strength s_c where the non-Gaussian advantage is lost.
"""
import sys
import os
sys.path.insert(0, '/workspace/project')

import numpy as np
import scipy.linalg
import scipy.interpolate
import qutip
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional

from src.operators import single_mode_ops
from src.states import mth_phase_state, squeezed_vacuum_state, pump_regularized_multisqueezed
from src.qfi import qfi_mixed_state, qfi_analytical_squeezed
from src.channels import pure_dephasing, zero_temp_damping
from src.utils import gamma_m_from_n_mean


def state_to_density_matrix(state: qutip.Qobj) -> qutip.Qobj:
    """Convert pure state ket to density matrix if needed."""
    if state.type == 'ket':
        return state * state.dag()
    return state


def compute_noisy_qfi(
    rho: qutip.Qobj,
    N: int,
    s_grid: np.ndarray,
    channel: str,
) -> np.ndarray:
    """Apply noise channel at each s and compute QFI.

    channel: 'dephasing' or 'damping'
    """
    fq_arr = []
    for s in s_grid:
        if s == 0.0:
            noisy = rho
        elif channel == 'dephasing':
            noisy = pure_dephasing(rho, s)
        elif channel == 'damping':
            noisy = zero_temp_damping(rho, s)
        else:
            raise ValueError(f"Unknown channel: {channel}")
        fq = qfi_mixed_state(noisy, N)
        fq_arr.append(fq)
    return np.array(fq_arr)


def find_first_crossing(s_grid: np.ndarray, delta_fq: np.ndarray) -> Optional[float]:
    """Find first s where delta_fq changes sign (advantage is lost).

    delta_fq = F_Q^{family}(s) - F_Q^{S}(s)
    Returns s_c (first crossing), or None if no crossing found.
    """
    for i in range(len(delta_fq) - 1):
        if delta_fq[i] > 0 and delta_fq[i + 1] <= 0:
            # Linear interpolation for better precision
            s0, s1 = s_grid[i], s_grid[i + 1]
            d0, d1 = delta_fq[i], delta_fq[i + 1]
            s_c = s0 - d0 * (s1 - s0) / (d1 - d0)
            return float(s_c)
    return None


def validate_dephasing_preserves_n(
    rho: qutip.Qobj, noisy: qutip.Qobj, N: int, tol: float = 1e-10
) -> bool:
    """Validation: pure dephasing must preserve <n>."""
    _, _, _, _, n_op = single_mode_ops(N)
    n_before = float(np.real((rho * n_op).tr()))
    n_after = float(np.real((noisy * n_op).tr()))
    return abs(n_before - n_after) < tol * max(1.0, n_before)


def run_decoherence_curve(
    rho_nG: qutip.Qobj,
    rho_sq: qutip.Qobj,
    N: int,
    s_grid: np.ndarray,
    channel: str,
    label: str,
) -> Dict:
    """Compute noisy QFI curves for non-Gaussian state and squeezed benchmark.

    Returns dict with QFI arrays, delta_fq, and s_c.
    """
    print(f"  Computing {channel} decoherence for {label}...")
    fq_nG = compute_noisy_qfi(rho_nG, N, s_grid, channel)
    fq_sq = compute_noisy_qfi(rho_sq, N, s_grid, channel)
    delta_fq = fq_nG - fq_sq
    s_c = find_first_crossing(s_grid, delta_fq)

    # Validation for dephasing
    if channel == 'dephasing' and s_grid[-1] > 0:
        noisy_test = pure_dephasing(rho_nG, s_grid[len(s_grid) // 2])
        n_preserved = validate_dephasing_preserves_n(rho_nG, noisy_test, N, tol=1e-6)
        print(f"    Dephasing preserves <n>: {n_preserved}")

    return {
        's_grid': s_grid,
        'fq_nG': fq_nG,
        'fq_sq': fq_sq,
        'delta_fq': delta_fq,
        's_c': s_c,
        'channel': channel,
        'label': label,
    }


def run_exp4(
    n_mean_list: List[float] = None,
    s_max_dephasing: float = 3.0,
    s_max_damping: float = 5.0,
    n_s_pts: int = 30,
    N_phase: int = 60,
) -> Dict:
    """Run experiment 4: decoherence robustness of non-Gaussian states.

    For mth-phase states: m=3, m=4 at representative occupations.
    For multisqueezed states: m=3, m=4 at alpha=10 with matched occupation.
    """
    results_dir = '/workspace/project/results'
    os.makedirs(results_dir, exist_ok=True)

    if n_mean_list is None:
        n_mean_list = [0.5, 1.0, 2.0]

    s_grid_d = np.linspace(0, s_max_dephasing, n_s_pts)
    s_grid_a = np.linspace(0, s_max_damping, n_s_pts)

    all_results = {}

    # --- mth-phase states ---
    for m in [3, 4]:
        m_key = f'phase_m{m}'
        all_results[m_key] = {}

        fig_d, axes_d = plt.subplots(1, len(n_mean_list), figsize=(5 * len(n_mean_list), 4))
        fig_a, axes_a = plt.subplots(1, len(n_mean_list), figsize=(5 * len(n_mean_list), 4))
        if len(n_mean_list) == 1:
            axes_d, axes_a = [axes_d], [axes_a]

        for j, n_mean in enumerate(n_mean_list):
            print(f"\nmth-phase m={m}, <n>={n_mean}")

            gamma_m = gamma_m_from_n_mean(n_mean, m)
            psi_nG = mth_phase_state(N_phase, gamma_m, m)
            rho_nG = state_to_density_matrix(psi_nG)
            rho_sq = state_to_density_matrix(squeezed_vacuum_state(N_phase, n_mean))

            # Dephasing
            res_d = run_decoherence_curve(
                rho_nG, rho_sq, N_phase, s_grid_d, 'dephasing',
                f'm={m}, <n>={n_mean}'
            )
            # Damping
            res_a = run_decoherence_curve(
                rho_nG, rho_sq, N_phase, s_grid_a, 'damping',
                f'm={m}, <n>={n_mean}'
            )

            all_results[m_key][n_mean] = {
                'dephasing': res_d,
                'damping': res_a,
                'n_mean': n_mean,
            }

            print(f"  s_c (dephasing): {res_d['s_c']}")
            print(f"  s_c (damping):   {res_a['s_c']}")

            # Plot dephasing
            ax = axes_d[j]
            ax.plot(res_d['s_grid'], res_d['fq_nG'], 'b-', lw=2, label=f'm={m} phase')
            ax.plot(res_d['s_grid'], res_d['fq_sq'], 'k--', lw=2, label='Squeezed')
            if res_d['s_c'] is not None:
                ax.axvline(res_d['s_c'], color='red', linestyle=':', lw=1.5,
                           label=f's_c={res_d["s_c"]:.3f}')
            ax.set_xlabel('s', fontsize=11)
            ax.set_ylabel(r'$F_Q$', fontsize=11)
            ax.set_title(f'<n>={n_mean}', fontsize=11)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

            # Plot damping
            ax = axes_a[j]
            ax.plot(res_a['s_grid'], res_a['fq_nG'], 'b-', lw=2, label=f'm={m} phase')
            ax.plot(res_a['s_grid'], res_a['fq_sq'], 'k--', lw=2, label='Squeezed')
            if res_a['s_c'] is not None:
                ax.axvline(res_a['s_c'], color='red', linestyle=':', lw=1.5,
                           label=f's_c={res_a["s_c"]:.3f}')
            ax.set_xlabel('s', fontsize=11)
            ax.set_ylabel(r'$F_Q$', fontsize=11)
            ax.set_title(f'<n>={n_mean}', fontsize=11)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        fig_d.suptitle(f'Pure Dephasing: m={m} Phase State', fontsize=12)
        fig_d.tight_layout()
        fig_d.savefig(f'{results_dir}/exp4_phase_m{m}_dephasing.png', dpi=150)
        plt.close(fig_d)

        fig_a.suptitle(f'Amplitude Damping: m={m} Phase State', fontsize=12)
        fig_a.tight_layout()
        fig_a.savefig(f'{results_dir}/exp4_phase_m{m}_damping.png', dpi=150)
        plt.close(fig_a)

        print(f"Saved decoherence plots for phase m={m}")

    # --- Multisqueezed states at alpha=10 ---
    alpha = 10.0
    kappa_vals = {3: 0.003, 4: 0.001}  # small kappa to get low-to-moderate occupation
    N_P = 120

    for m in [3, 4]:
        ms_key = f'ms_m{m}'
        all_results[ms_key] = {}

        if m == 3:
            N_LO = 30
        else:
            N_LO = 32

        print(f"\nMultisqueezed m={m}, alpha={alpha}")
        kappa = kappa_vals[m]

        try:
            rho_nG = pump_regularized_multisqueezed(N_LO, N_P, kappa, m, alpha)
            n_mean_ms = float(np.real((rho_nG * single_mode_ops(N_LO)[4]).tr()))
            rho_sq = state_to_density_matrix(squeezed_vacuum_state(N_LO, n_mean_ms))

            print(f"  <n>_ms={n_mean_ms:.4f}")

            res_d = run_decoherence_curve(
                rho_nG, rho_sq, N_LO, s_grid_d, 'dephasing',
                f'ms m={m}, <n>={n_mean_ms:.3f}'
            )
            res_a = run_decoherence_curve(
                rho_nG, rho_sq, N_LO, s_grid_a, 'damping',
                f'ms m={m}, <n>={n_mean_ms:.3f}'
            )

            all_results[ms_key] = {
                'dephasing': res_d,
                'damping': res_a,
                'n_mean': n_mean_ms,
            }

            print(f"  s_c (dephasing): {res_d['s_c']}")
            print(f"  s_c (damping):   {res_a['s_c']}")

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for ax, (res, ch_name) in zip(axes, [(res_d, 'Dephasing'), (res_a, 'Damping')]):
                sg = res['s_grid']
                ax.plot(sg, res['fq_nG'], 'b-', lw=2, label=f'ms m={m}')
                ax.plot(sg, res['fq_sq'], 'k--', lw=2, label='Squeezed')
                if res['s_c'] is not None:
                    ax.axvline(res['s_c'], color='red', ls=':', lw=1.5,
                               label=f's_c={res["s_c"]:.3f}')
                ax.set_xlabel('s', fontsize=11)
                ax.set_ylabel(r'$F_Q$', fontsize=11)
                ax.set_title(f'{ch_name}: ms m={m}, alpha={alpha}, <n>={n_mean_ms:.3f}',
                             fontsize=10)
                ax.legend(fontsize=9)
                ax.grid(True, alpha=0.3)

            fig.tight_layout()
            fig.savefig(f'{results_dir}/exp4_ms_m{m}_decoherence.png', dpi=150)
            plt.close(fig)
            print(f"Saved: {results_dir}/exp4_ms_m{m}_decoherence.png")

        except Exception as exc:
            print(f"  Error for multisqueezed m={m}: {exc}")
            all_results[ms_key] = {'error': str(exc)}

    # --- Critical noise strength s_c vs occupation plot ---
    fig_sc, axes_sc = plt.subplots(1, 2, figsize=(12, 5))

    for ax, channel in zip(axes_sc, ['dephasing', 'damping']):
        for m in [3, 4]:
            m_key = f'phase_m{m}'
            occ_list, sc_list = [], []
            for n_mean, data in all_results.get(m_key, {}).items():
                if isinstance(data, dict) and channel in data:
                    sc = data[channel]['s_c']
                    if sc is not None:
                        occ_list.append(n_mean)
                        sc_list.append(sc)
            if occ_list:
                ax.plot(occ_list, sc_list, '-o', lw=2, markersize=6, label=f'Phase m={m}')

        ax.set_xlabel(r'Initial $\langle n \rangle$', fontsize=12)
        ax.set_ylabel(r'$s_c$', fontsize=12)
        ax.set_title(f'Critical noise s_c — {channel.capitalize()}', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    fig_sc.tight_layout()
    fig_sc.savefig(f'{results_dir}/exp4_sc_vs_n.png', dpi=150)
    plt.close(fig_sc)
    print(f"Saved: {results_dir}/exp4_sc_vs_n.png")

    return all_results


if __name__ == '__main__':
    results = run_exp4(
        n_mean_list=[0.5, 1.0],
        s_max_dephasing=2.0,
        s_max_damping=4.0,
        n_s_pts=25,
        N_phase=60,
    )
    print('\nExperiment 4 completed.')
