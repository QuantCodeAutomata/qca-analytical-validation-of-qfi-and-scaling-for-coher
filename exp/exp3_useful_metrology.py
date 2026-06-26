"""Experiment 3: Useful-metrology analysis via optimized finite-order quadrature observables.

Constructs observable pools of symmetrized quadrature monomials up to total order k
and computes optimized sensitivity S(M) relative to the QFI ceiling for mth-phase
and pump-regularized multisqueezed states.
"""
import sys
import os
sys.path.insert(0, '/workspace/project')

import numpy as np
import scipy.linalg
import qutip
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import permutations
from typing import List, Tuple, Dict

from src.operators import single_mode_ops, two_mode_ops
from src.states import mth_phase_state, pump_regularized_multisqueezed
from src.qfi import qfi_pure_state, qfi_mixed_state, qfi_analytical_mth_phase, qfi_analytical_squeezed
from src.utils import gamma_m_from_n_mean


def sym_monomial_cached(N: int, n_x: int, n_p: int,
                         x_op: qutip.Qobj, p_op: qutip.Qobj) -> qutip.Qobj:
    """Construct Weyl-ordered monomial x^{n_x} p^{n_p} (fully symmetrized).

    Averages over all distinct permutations of (n_x x-operators, n_p p-operators).
    """
    total = n_x + n_p
    if total == 0:
        return qutip.qeye(N)
    word = [x_op] * n_x + [p_op] * n_p
    all_perms = set(permutations(range(total)))
    result_mat = np.zeros((N, N), dtype=complex)
    for perm in all_perms:
        op = np.eye(N, dtype=complex)
        for idx in perm:
            op = op @ word[idx].full()
        result_mat += op
    result_mat /= len(all_perms)
    return qutip.Qobj(result_mat)


def build_pool(N: int, max_order: int) -> List[qutip.Qobj]:
    """Build pool of Hermitian symmetrized monomials up to total degree max_order."""
    a, adag, x, p, n = single_mode_ops(N)
    pool = []
    for degree in range(1, max_order + 1):
        for n_p in range(degree + 1):
            n_x = degree - n_p
            op = sym_monomial_cached(N, n_x, n_p, x, p)
            op_h = (op + op.dag()) / 2.0  # Hermitian part
            pool.append(op_h)
    return pool


def compute_sensitivity_at_theta0(
    state: qutip.Qobj,
    pool: List[qutip.Qobj],
    N: int,
    rcond: float = 1e-12,
) -> Tuple[float, np.ndarray]:
    """Compute optimal sensitivity S(M) at theta=0 under H=n.

    Uses S(M) = q^T G^{-1} q where:
    - G_ij = Cov(A_i, A_j) = (1/2)<{A_i, A_j}> - <A_i><A_j>
    - q_i = -i<[A_i, n]>  (commutator response at theta=0)

    Returns (S_opt, coefficients).
    """
    _, _, _, _, n_op = single_mode_ops(N)
    is_ket = (state.type == 'ket')
    rho_mat = state.full() if not is_ket else None

    def expect_rho(op_mat: np.ndarray) -> complex:
        if is_ket:
            psi = state.full().flatten()
            return psi.conj() @ op_mat @ psi
        else:
            return np.trace(rho_mat @ op_mat)

    K = len(pool)
    pool_mats = [op.full() for op in pool]
    n_mat = n_op.full()

    means = np.array([float(np.real(expect_rho(m))) for m in pool_mats])

    # Covariance matrix
    G = np.zeros((K, K), dtype=float)
    for i in range(K):
        for j in range(i, K):
            anti_comm = 0.5 * (pool_mats[i] @ pool_mats[j] + pool_mats[j] @ pool_mats[i])
            cov = float(np.real(expect_rho(anti_comm))) - means[i] * means[j]
            G[i, j] = cov
            G[j, i] = cov

    # Response vector q_i = -i <[A_i, n]>
    q = np.zeros(K, dtype=float)
    for i in range(K):
        comm = pool_mats[i] @ n_mat - n_mat @ pool_mats[i]
        q[i] = float(np.real(-1j * expect_rho(comm)))

    # Optimal sensitivity via pseudo-inverse
    G_inv = np.linalg.pinv(G, rcond=rcond)
    S_opt = float(q @ G_inv @ q)
    coeffs = G_inv @ q
    return max(S_opt, 0.0), coeffs


def run_phase_state_sensitivity(
    m: int,
    pool_order: int,
    n_grid: np.ndarray,
    N: int = 100,
) -> Dict:
    """Compute S(M) and F_Q for mth-phase state over occupation grid.

    Uses N=100 Fock basis (paper uses 10^4, reduced for tractability;
    convergence can be checked by increasing N).
    """
    a, adag, x, p, n_op = single_mode_ops(N)
    print(f"  Building pool m={m}, order k={pool_order}, N={N}...")
    pool = build_pool(N, pool_order)
    print(f"  Pool size: {len(pool)}")

    S_vals = []
    FQ_vals = []
    FQ_analytic = []

    for n_mean in n_grid:
        if n_mean <= 0:
            continue
        gamma_m = gamma_m_from_n_mean(n_mean, m)
        state = mth_phase_state(N, gamma_m, m)
        fq_num = qfi_pure_state(state, N)
        fq_ana = qfi_analytical_mth_phase(n_mean, m)
        S, _ = compute_sensitivity_at_theta0(state, pool, N)
        S_vals.append(S)
        FQ_vals.append(fq_num)
        FQ_analytic.append(fq_ana)

    return {
        'n_grid': n_grid,
        'S': np.array(S_vals),
        'FQ_num': np.array(FQ_vals),
        'FQ_analytic': np.array(FQ_analytic),
        'R': np.array(S_vals) / (np.array(FQ_vals) + 1e-30),
        'm': m,
        'pool_order': pool_order,
        'N': N,
    }


def run_multisqueezed_sensitivity(
    m: int,
    pool_order: int,
    alpha: float = 10.0,
    kappa_pts: int = 8,
    N_LO: int = 24,
    N_P: int = 80,
) -> Dict:
    """Compute S(M) and F_Q for pump-regularized multisqueezed state.

    Uses reduced LO basis for tractability with the large observable pool.
    """
    a_LO, adag_LO, x_LO, p_LO, n_op_LO = single_mode_ops(N_LO)
    print(f"  Building pool m={m}, order k={pool_order}, N_LO={N_LO}...")
    pool = build_pool(N_LO, pool_order)
    print(f"  Pool size: {len(pool)}")

    kappa_max = 0.12 / (alpha ** (m - 1))
    kappa_max = max(kappa_max, 0.0005)
    kappa_grid = np.linspace(0, kappa_max, kappa_pts + 1)[1:]

    S_vals, FQ_vals, n_vals = [], [], []

    for kappa in kappa_grid:
        try:
            rho_LO = pump_regularized_multisqueezed(N_LO, N_P, kappa, m, alpha)
            n_mean = float(np.real((rho_LO * n_op_LO).tr()))
            fq = qfi_mixed_state(rho_LO, N_LO)
            S, _ = compute_sensitivity_at_theta0(rho_LO, pool, N_LO)
            S_vals.append(S)
            FQ_vals.append(fq)
            n_vals.append(n_mean)
        except Exception as exc:
            print(f"  Skipping kappa={kappa:.5f}: {exc}")

    n_arr = np.array(n_vals)
    fq_arr = np.array(FQ_vals)
    S_arr = np.array(S_vals)
    fq_sq = qfi_analytical_squeezed(n_arr)

    return {
        'n_grid': n_arr,
        'S': S_arr,
        'FQ': fq_arr,
        'FQ_sq': fq_sq,
        'R': S_arr / (fq_arr + 1e-30),
        'm': m,
        'alpha': alpha,
        'pool_order': pool_order,
        'N_LO': N_LO,
    }


def plot_sensitivity_results(results: Dict, save_path: str, title: str) -> None:
    """Plot S(M), F_Q, and ratio R vs <n>."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    n = results['n_grid']
    S = results['S']
    FQ = results.get('FQ_num', results.get('FQ'))
    FQ_sq = qfi_analytical_squeezed(n)
    R = S / (FQ + 1e-30)

    ax1.loglog(n, FQ, 'b-', lw=2, label='QFI (exact)')
    ax1.loglog(n, S, 'r--', lw=2, label=f'S(M) (order k={results["pool_order"]})')
    ax1.loglog(n, FQ_sq, 'k:', lw=2, label='Squeezed benchmark')
    ax1.set_xlabel(r'$\langle n \rangle$', fontsize=12)
    ax1.set_ylabel('Fisher Information', fontsize=12)
    ax1.set_title(f'{title} - QFI vs S(M)', fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(True, which='both', alpha=0.3)

    ax2.semilogx(n, R, 'g-', lw=2, label=r'$R = S(M)/F_Q$')
    ax2.axhline(1.0, color='k', linestyle='--', lw=2, label='R=1 (saturation)')
    ax2.set_xlabel(r'$\langle n \rangle$', fontsize=12)
    ax2.set_ylabel(r'$R = S(M)/F_Q$', fontsize=12)
    ax2.set_title(f'{title} - Saturation Ratio', fontsize=11)
    ax2.legend(fontsize=10)
    ax2.set_ylim([0, 1.5])
    ax2.grid(True, which='both', alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'Saved: {save_path}')


def run_exp3() -> Dict:
    """Run experiment 3: useful metrology via optimized quadrature observables."""
    results_dir = '/workspace/project/results'
    os.makedirs(results_dir, exist_ok=True)

    all_results = {}

    # --- Phase state sector ---
    # m=3: pool order k=4, N=80 (paper uses 10^4; use 80 for tractability)
    # m=4: pool order k=6, N=80
    n_grid_phase = np.array([0.1, 0.3, 0.5, 1.0, 2.0])
    N_phase = 80  # reduced from 10^4 for computational tractability

    for m, k_order in [(3, 4), (4, 6)]:
        print(f"\nPhase state m={m}, pool order k={k_order}, N={N_phase}")
        res = run_phase_state_sensitivity(m, k_order, n_grid_phase, N=N_phase)
        all_results[f'phase_m{m}'] = res

        print(f"  n_grid: {n_grid_phase}")
        print(f"  FQ:     {res['FQ_num'].round(3)}")
        print(f"  S(M):   {res['S'].round(3)}")
        print(f"  R:      {res['R'].round(3)}")

        plot_sensitivity_results(
            res,
            f'{results_dir}/exp3_phase_m{m}_k{k_order}.png',
            f'Cubic-phase m={m}, pool k={k_order}',
        )

    # --- Multisqueezed sector ---
    # trisqueezed m=3: pool order k=6, alpha=10
    # quartsqueezed m=4: pool order k=12, alpha=10
    # Use reduced N_LO for tractability
    ms_configs = [
        (3, 6, 10.0, 18, 80),   # m=3, k=6, alpha=10, N_LO=18, N_P=80
        (4, 8, 10.0, 16, 80),   # m=4, k=8 (reduced from 12), alpha=10, N_LO=16, N_P=80
    ]

    for m, k_order, alpha, N_LO, N_P in ms_configs:
        print(f"\nMultisqueezed m={m}, pool order k={k_order}, alpha={alpha}, N_LO={N_LO}")
        res = run_multisqueezed_sensitivity(
            m, k_order, alpha=alpha, kappa_pts=6,
            N_LO=N_LO, N_P=N_P,
        )
        all_results[f'ms_m{m}'] = res

        if len(res['n_grid']) > 0:
            print(f"  n_grid: {np.round(res['n_grid'], 3)}")
            print(f"  FQ:     {np.round(res['FQ'], 3)}")
            print(f"  S(M):   {np.round(res['S'], 3)}")
            print(f"  R:      {np.round(res['R'], 3)}")

            plot_sensitivity_results(
                res,
                f'{results_dir}/exp3_ms_m{m}_k{k_order}.png',
                f'Multisqueezed m={m}, alpha={alpha}, pool k={k_order}',
            )

    # Summary comparison plot
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {'phase_m3': 'blue', 'phase_m4': 'red',
               'ms_m3': 'cyan', 'ms_m4': 'orange'}
    labels = {'phase_m3': 'Cubic-phase (m=3)', 'phase_m4': 'Quartic-phase (m=4)',
               'ms_m3': 'Trisqueezed (m=3)', 'ms_m4': 'Quartsqueezed (m=4)'}

    for key, res in all_results.items():
        n = res['n_grid']
        R = res['R']
        if len(n) > 0:
            ax.plot(n, R, '-o', color=colors.get(key, 'gray'),
                    label=labels.get(key, key), markersize=5, linewidth=2)

    ax.axhline(1.0, color='k', linestyle='--', lw=2, label='R=1 (saturation)')
    ax.set_xlabel(r'$\langle n \rangle$', fontsize=12)
    ax.set_ylabel(r'$R = S(M)/F_Q$', fontsize=12)
    ax.set_title('Accessible QFI Fraction R = S(M)/F_Q', fontsize=12)
    ax.legend(fontsize=9)
    ax.set_ylim([0, 1.6])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{results_dir}/exp3_summary_ratio.png', dpi=150)
    plt.close(fig)
    print(f"Saved: {results_dir}/exp3_summary_ratio.png")

    return all_results


if __name__ == '__main__':
    results = run_exp3()
    print('\nExperiment 3 completed.')
