"""Experiment 1: Analytical validation of QFI and scaling for coherent, squeezed vacuum, and mth-phase states."""
import sys
import os
sys.path.insert(0, '/workspace/project')

import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fractions import Fraction
from src.utils import double_factorial, qfi_coefficients_mp, beta_exponent_mp, crossover_occupation_mp
from src.qfi import qfi_analytical_coherent, qfi_analytical_squeezed, qfi_analytical_mth_phase


def verify_benchmark_formulas(n_grid: np.ndarray) -> dict:
    """Verify analytical QFI formulas for coherent and squeezed vacuum states."""
    fq_c = np.array([qfi_analytical_coherent(n) for n in n_grid])
    fq_s = np.array([qfi_analytical_squeezed(n) for n in n_grid])
    expected_c = 4.0 * n_grid
    expected_s = 8.0 * (n_grid**2 + n_grid)
    return {
        'coherent_max_err': float(np.max(np.abs(fq_c - expected_c))),
        'squeezed_max_err': float(np.max(np.abs(fq_s - expected_s))),
        'fq_c': fq_c,
        'fq_s': fq_s,
        'n_grid': n_grid,
    }


def verify_mth_phase_special_cases() -> dict:
    """Verify m=2,3,4 coefficient formulas.
    m=2: c2=8, c1=8 -> F_Q^S = 8<n>^2 + 8<n> = 8(<n>^2+<n>) (squeezed vacuum, correct)
    m=3: c2=128/3, c1=28/3
    m=4: c2=904/5, c1=56/5
    """
    results = {}
    for m in [2, 3, 4]:
        c2, c1 = qfi_coefficients_mp(m)
        results[m] = {'c2': c2, 'c1': c1}
    # Verify m=2 matches squeezed vacuum
    c2_2, c1_2 = qfi_coefficients_mp(2)
    # F_Q^S = 8<n>^2 + 8<n>, so c2=8, c1=8
    assert abs(c2_2 - 8.0) < 1e-10, f'm=2: c2={c2_2} != 8'
    assert abs(c1_2 - 8.0) < 1e-10, f'm=2: c1={c1_2} != 8'
    # Verify m=3: c2=128/3, c1=28/3
    c2_3, c1_3 = qfi_coefficients_mp(3)
    assert abs(c2_3 - 128.0/3) < 1e-10, f'm=3: c2={c2_3} != 128/3'
    assert abs(c1_3 - 28.0/3) < 1e-10, f'm=3: c1={c1_3} != 28/3'
    # Verify m=4: c2=904/5, c1=56/5
    c2_4, c1_4 = qfi_coefficients_mp(4)
    assert abs(c2_4 - 904.0/5) < 1e-10, f'm=4: c2={c2_4} != 904/5'
    assert abs(c1_4 - 56.0/5) < 1e-10, f'm=4: c1={c1_4} != 56/5'
    results['m2_matches_squeezed'] = True
    results['m3_coeffs_verified'] = True
    results['m4_coeffs_verified'] = True
    return results


def verify_crossover_occupations() -> dict:
    """Verify beta=3/2 crossover occupations for m=2,3,4."""
    expected = {2: 1.0, 3: 7.0/32, 4: 7.0/113}
    computed = {m: crossover_occupation_mp(m) for m in [2, 3, 4]}
    errors = {m: abs(computed[m] - expected[m]) for m in [2, 3, 4]}
    return {'expected': expected, 'computed': computed, 'errors': errors}


def compute_scaling_curves(m_list: list, n_grid: np.ndarray) -> dict:
    """Compute beta(n) and F_Q(n) for each m."""
    curves = {}
    for m in m_list:
        fq = np.array([qfi_analytical_mth_phase(n, m) for n in n_grid])
        beta = np.array([beta_exponent_mp(n, m) for n in n_grid])
        curves[m] = {'fq': fq, 'beta': beta}
    return curves


def compute_large_m_growth(m_list: list, n_fixed: float = 0.5) -> dict:
    """Evaluate dominant QFI coefficient c2(m) to inspect 4^m scaling."""
    results = {}
    for m in m_list:
        c2, c1 = qfi_coefficients_mp(m)
        crossover = crossover_occupation_mp(m)
        results[m] = {'c2': c2, 'c1': c1, 'crossover': crossover,
                       'fq_at_n_fixed': qfi_analytical_mth_phase(n_fixed, m)}
    return results


def plot_fq_vs_n(curves: dict, fq_s: np.ndarray, n_grid: np.ndarray,
                 save_path: str) -> None:
    """Log-log plot of F_Q vs <n> for mth-phase states and squeezed benchmark."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(n_grid, fq_s, 'k--', linewidth=2, label='Squeezed vacuum')
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(curves)))
    for (m, data), color in zip(curves.items(), colors):
        ax.loglog(n_grid, data['fq'], color=color, linewidth=2, label=f'm={m}')
    ax.set_xlabel(r'$\langle n \rangle$', fontsize=13)
    ax.set_ylabel(r'$F_Q$', fontsize=13)
    ax.set_title('QFI vs Mean Occupation (Analytical)', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'Saved: {save_path}')


def plot_beta_vs_n(curves: dict, n_grid: np.ndarray, save_path: str) -> None:
    """Plot scaling exponent beta vs <n> for mth-phase states."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(1.0, color='gray', linestyle=':', linewidth=1.5, label='SQL (beta=1)')
    ax.axhline(1.5, color='gray', linestyle='--', linewidth=1.5, label='Crossover (beta=3/2)')
    ax.axhline(2.0, color='gray', linestyle='-.', linewidth=1.5, label='HL (beta=2)')
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(curves)))
    for (m, data), color in zip(curves.items(), colors):
        ax.semilogx(n_grid, data['beta'], color=color, linewidth=2, label=f'm={m}')
    ax.set_xlabel(r'$\langle n \rangle$', fontsize=13)
    ax.set_ylabel(r'$\beta = d\log F_Q / d\log\langle n\rangle$', fontsize=13)
    ax.set_title('Scaling Exponent vs Mean Occupation', fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylim([0.8, 2.1])
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'Saved: {save_path}')


def plot_fq_ratio(curves: dict, fq_s: np.ndarray, n_grid: np.ndarray,
                  save_path: str) -> None:
    """Plot ratio F_Q^{mp} / F_Q^S vs <n>."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(1.0, color='k', linestyle='--', linewidth=2, label='Squeezed benchmark')
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(curves)))
    for (m, data), color in zip(curves.items(), colors):
        ratio = data['fq'] / fq_s
        ax.semilogx(n_grid, ratio, color=color, linewidth=2, label=f'm={m}')
    ax.set_xlabel(r'$\langle n \rangle$', fontsize=13)
    ax.set_ylabel(r'$F_Q^{mp} / F_Q^S$', fontsize=13)
    ax.set_title('QFI Advantage Ratio vs Squeezed Vacuum', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'Saved: {save_path}')


def run_exp1() -> dict:
    """Run experiment 1: Analytical QFI validation."""
    results_dir = '/workspace/project/results'
    os.makedirs(results_dir, exist_ok=True)

    n_grid = np.logspace(-2, 2, 500)
    m_list = [2, 3, 4, 5, 6]

    # 1. Verify benchmark formulas
    bench = verify_benchmark_formulas(n_grid)
    assert bench['coherent_max_err'] < 1e-12, 'Coherent QFI mismatch'
    assert bench['squeezed_max_err'] < 1e-12, 'Squeezed QFI mismatch'
    print(f'Coherent QFI error: {bench["coherent_max_err"]:.2e}')
    print(f'Squeezed QFI error: {bench["squeezed_max_err"]:.2e}')

    # 2. Verify special cases
    special = verify_mth_phase_special_cases()
    print('m=2 matches squeezed vacuum:', special['m2_matches_squeezed'])
    print('m=3 coefficients verified:', special['m3_coeffs_verified'])
    print('m=4 coefficients verified:', special['m4_coeffs_verified'])
    for m in [2, 3, 4]:
        print(f'm={m}: c2={special[m]["c2"]:.6f}, c1={special[m]["c1"]:.6f}')

    # 3. Crossover occupations
    crossover = verify_crossover_occupations()
    for m in [2, 3, 4]:
        print(f'Crossover n_c(m={m}): expected={crossover["expected"][m]:.6f}, '
              f'computed={crossover["computed"][m]:.6f}, err={crossover["errors"][m]:.2e}')
    assert all(v < 1e-10 for v in crossover['errors'].values()), 'Crossover occupations mismatch'

    # 4. Scaling curves
    curves = compute_scaling_curves(m_list, n_grid)

    # 5. Large-m growth
    large_m = compute_large_m_growth(list(range(2, 9)), n_fixed=0.5)
    print('\nLarge-m QFI coefficient c2 growth:')
    for m, v in large_m.items():
        print(f'm={m}: c2={v["c2"]:.2e}, crossover_n={v["crossover"]:.4e}')

    # 6. Plots
    plot_fq_vs_n(curves, bench['fq_s'], n_grid, f'{results_dir}/exp1_fq_vs_n.png')
    plot_beta_vs_n(curves, n_grid, f'{results_dir}/exp1_beta_vs_n.png')
    plot_fq_ratio(curves, bench['fq_s'], n_grid, f'{results_dir}/exp1_fq_ratio.png')

    return {
        'benchmark_errors': {'coherent': bench['coherent_max_err'],
                              'squeezed': bench['squeezed_max_err']},
        'special_cases': special,
        'crossover': crossover,
        'large_m': large_m,
    }


if __name__ == '__main__':
    results = run_exp1()
    print('\nExperiment 1 completed successfully.')
