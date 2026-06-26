"""Experiment 2: Numerical QFI and scaling of pump-regularized multisqueezed states.

Constructs trisqueezed (m=3) and quartsqueezed (m=4) states using the explicit
pump-regularized unitary exp[kappa(a^m b† - a†^m b)] acting on |0,alpha>,
traces out the pump, and evaluates mixed-state QFI under H = a†a.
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
from typing import List, Tuple, Dict

from src.states import pump_regularized_multisqueezed
from src.operators import single_mode_ops
from src.qfi import qfi_mixed_state, qfi_analytical_squeezed


def check_convergence(rho: qutip.Qobj) -> float:
    """Return largest Fock-state population in the density matrix diagonal."""
    diag = np.abs(np.diag(rho.full()))
    return float(diag[-1])


def build_multisqueezed_state(
    N_LO: int,
    N_P: int,
    kappa: float,
    m: int,
    alpha: float,
) -> Tuple[qutip.Qobj, float]:
    """Build two-mode state, evolve with pump unitary, trace out pump.

    Returns (rho_LO, edge_population).
    Uses the fast sparse expm_multiply implementation from src.states.
    """
    rho_LO = pump_regularized_multisqueezed(N_LO, N_P, kappa, m, alpha)
    edge_pop = check_convergence(rho_LO)
    return rho_LO, edge_pop


def compute_n_mean_mixed(rho: qutip.Qobj, N_LO: int) -> float:
    """Compute <n> = Tr[rho n] for a mixed state."""
    _, _, _, _, n_op = single_mode_ops(N_LO)
    return float((rho * n_op).tr().real)


def sweep_kappa_grid(
    m: int,
    alpha: float,
    N_LO: int,
    N_P: int,
    kappa_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep over kappa values and compute <n>, F_Q for multisqueezed states.

    Returns (kappa_arr, n_arr, fq_arr).
    """
    n_arr = []
    fq_arr = []
    valid_kappa = []
    for kappa in kappa_grid:
        try:
            rho_LO, edge_pop = build_multisqueezed_state(N_LO, N_P, kappa, m, alpha)
            if edge_pop > 1e-8:
                print(f"  Warning: edge pop={edge_pop:.2e} at kappa={kappa:.4f}, N_LO={N_LO}")
            n_val = compute_n_mean_mixed(rho_LO, N_LO)
            fq_val = qfi_mixed_state(rho_LO, N_LO)
            n_arr.append(n_val)
            fq_arr.append(fq_val)
            valid_kappa.append(kappa)
        except Exception as exc:
            print(f"  Skipping kappa={kappa:.4f}: {exc}")
    return np.array(valid_kappa), np.array(n_arr), np.array(fq_arr)


def first_monotone_branch(
    kappa_arr: np.ndarray,
    n_arr: np.ndarray,
    fq_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restrict arrays to the first monotone-increasing branch of kappa→<n>.

    Rabi-like oscillations make kappa→<n> non-monotone. The paper instructs
    to keep only the principal (first ascending) branch.  We find the last
    kappa before n first turns downward and truncate there.
    """
    cutoff = len(n_arr)  # default: keep all
    for i in range(1, len(n_arr)):
        if n_arr[i] < n_arr[i - 1]:
            cutoff = i
            break
    return kappa_arr[:cutoff], n_arr[:cutoff], fq_arr[:cutoff]


def compute_beta_numerical(n_arr: np.ndarray, fq_arr: np.ndarray) -> np.ndarray:
    """Compute local scaling exponent beta = d log10 F_Q / d log10 <n>.

    Uses central finite differences on log-log data. Assumes n_arr is
    strictly monotone (pass first_monotone_branch output).
    """
    log_n = np.log10(np.maximum(n_arr, 1e-30))
    log_fq = np.log10(np.maximum(fq_arr, 1e-30))
    # Central finite differences
    beta = np.gradient(log_fq, log_n)
    return beta


def fit_max_beta(alpha_list: List[float], max_beta_list: List[float]) -> Tuple[float, float]:
    """Fit log10(max_beta) = a * log10(alpha) + b by linear regression."""
    log_alpha = np.log10(np.array(alpha_list))
    log_max_beta = np.log10(np.array(max_beta_list))
    # Linear regression
    A = np.column_stack([log_alpha, np.ones_like(log_alpha)])
    result = np.linalg.lstsq(A, log_max_beta, rcond=None)
    a, b = result[0]
    return float(a), float(b)


def run_exp2(
    alpha_list: List[float] = None,
    n_kappa_pts: int = 50,
) -> Dict:
    """Run experiment 2: pump-regularized multisqueezed states QFI analysis.

    Uses N_LO=60 (divisible by both 3 and 4) and alpha=[10,20,40] for a
    3-point fit of log10(max_beta) vs log10(alpha).
    """
    if alpha_list is None:
        alpha_list = [10, 20, 40]  # three points needed for reliable slope fit

    results_dir = '/workspace/project/results'
    os.makedirs(results_dir, exist_ok=True)

    all_results = {}

    for m in [3, 4]:
        m_results = {}
        max_betas = []
        valid_alphas = []

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        ax_fq, ax_beta = axes

        n_ref = np.linspace(0.01, 5.0, 200)
        fq_sq_ref = qfi_analytical_squeezed(n_ref)
        ax_fq.plot(n_ref, fq_sq_ref, 'k--', lw=2, label='Squeezed benchmark')

        for alpha in alpha_list:
            # Set Fock space cutoffs  (60 = LCM(3,4)*5 — valid multiple of m for both m=3,4)
            N_LO = 60
            # Pump cutoff: must comfortably contain coherent state |alpha>
            # Coherent state |alpha> has tail ~exp(-alpha^2) beyond N~alpha^2+6*alpha
            N_P = int(alpha ** 2) + int(6 * alpha) + 30

            print(f"  m={m}, alpha={alpha}: N_LO={N_LO}, N_P={N_P}")

            # Log-spaced kappa grid covering the first Rabi branch.
            # m=3: first Rabi fold at kappa*alpha ≈ 0.55 → n_max ≈ 4-5
            # m=4: first Rabi fold at kappa*alpha ≈ 0.090 → n_max ≈ 1.2
            # kappa_min = kappa_max/50 so we include very low-n regime for beta.
            kappa_max = 0.55 / alpha if m == 3 else 0.090 / alpha
            kappa_min = kappa_max / 50.0
            kappa_grid = np.logspace(
                np.log10(kappa_min), np.log10(kappa_max), n_kappa_pts
            )

            kappa_arr, n_arr, fq_arr = sweep_kappa_grid(m, alpha, N_LO, N_P, kappa_grid)

            if len(n_arr) < 3:
                print(f"  Insufficient data for m={m}, alpha={alpha}")
                continue

            # Restrict to principal (first ascending) branch to avoid Rabi-fold artefacts
            kappa_arr, n_arr, fq_arr = first_monotone_branch(kappa_arr, n_arr, fq_arr)
            if len(n_arr) < 3:
                print(f"  Too few points on monotone branch for m={m}, alpha={alpha}")
                continue

            # Compute squeezed benchmark at same occupations
            fq_sq = qfi_analytical_squeezed(n_arr)

            # Compute beta on the monotone branch
            beta_arr = compute_beta_numerical(n_arr, fq_arr)
            max_beta = float(np.max(beta_arr[np.isfinite(beta_arr)]))
            max_betas.append(max_beta)
            valid_alphas.append(alpha)

            m_results[alpha] = {
                'kappa': kappa_arr.tolist(),
                'n_mean': n_arr.tolist(),
                'fq': fq_arr.tolist(),
                'fq_sq': fq_sq.tolist(),
                'beta': beta_arr.tolist(),
                'max_beta': max_beta,
                'N_LO': N_LO,
                'N_P': N_P,
            }

            print(f"  m={m}, alpha={alpha}: max_beta={max_beta:.4f}, "
                  f"<n> range=[{n_arr.min():.4f}, {n_arr.max():.4f}]")

            ax_fq.plot(n_arr, fq_arr, '-o', markersize=3, linewidth=1.5,
                       label=f'alpha={alpha}')
            ax_beta.plot(n_arr, beta_arr, '-o', markersize=3, linewidth=1.5,
                         label=f'alpha={alpha}')

        ax_fq.set_xlabel(r'$\langle n \rangle$', fontsize=12)
        ax_fq.set_ylabel(r'$F_Q$', fontsize=12)
        ax_fq.set_title(f'Multisqueezed QFI (m={m})', fontsize=12)
        ax_fq.legend(fontsize=10)
        ax_fq.set_yscale('log')
        ax_fq.set_xscale('log')
        ax_fq.grid(True, which='both', alpha=0.3)

        ax_beta.axhline(1.0, color='gray', linestyle=':', lw=1.5, label='SQL')
        ax_beta.axhline(1.5, color='gray', linestyle='--', lw=1.5, label='beta=3/2')
        ax_beta.axhline(2.0, color='gray', linestyle='-.', lw=1.5, label='HL')
        ax_beta.set_xlabel(r'$\langle n \rangle$', fontsize=12)
        ax_beta.set_ylabel(r'$\beta_{ms}$', fontsize=12)
        ax_beta.set_title(f'Scaling Exponent (m={m})', fontsize=12)
        ax_beta.legend(fontsize=10)
        ax_beta.set_xscale('log')
        ax_beta.grid(True, which='both', alpha=0.3)

        fig.tight_layout()
        save_path = f'{results_dir}/exp2_m{m}_qfi_beta.png'
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f'Saved: {save_path}')

        # Fit log10(max_beta) vs log10(alpha)
        fit_result = None
        if len(valid_alphas) >= 2:
            a_fit, b_fit = fit_max_beta(valid_alphas, max_betas)
            fit_result = {'a': a_fit, 'b': b_fit,
                          'alphas': valid_alphas, 'max_betas': max_betas}
            print(f"  m={m} fit: a_{m}s={a_fit:.4f}, b_{m}s={b_fit:.4f}")
            if m == 3:
                print(f"  Reference: a_3s=0.1984(4), b_3s=0.0379(6)")
            else:
                print(f"  Reference: a_4s=0.216(4), b_4s=-0.042(5)")
        else:
            print(f"  m={m}: insufficient alpha points for fit (need >= 2), "
                  f"using single-point summary")
            if max_betas:
                fit_result = {'a': None, 'b': None,
                              'alphas': valid_alphas, 'max_betas': max_betas}

        all_results[m] = {'alpha_sweeps': m_results, 'fit': fit_result}

    # Save fit summary plot
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    for m in [3, 4]:
        fr = all_results.get(m, {}).get('fit')
        if fr and fr['alphas']:
            ax2.scatter(np.log10(fr['alphas']), np.log10(fr['max_betas']),
                        label=f'm={m} data', s=60, zorder=5)
            if fr['a'] is not None:
                x_fit = np.array([np.log10(min(fr['alphas'])), np.log10(max(fr['alphas']))])
                y_fit = fr['a'] * x_fit + fr['b']
                ax2.plot(x_fit, y_fit, '--', lw=2, label=f'm={m} fit (a={fr["a"]:.3f})')
    ax2.set_xlabel(r'$\log_{10}(\alpha)$', fontsize=12)
    ax2.set_ylabel(r'$\log_{10}(\max\, \beta_{ms})$', fontsize=12)
    ax2.set_title('Max Scaling Exponent vs Pump Amplitude', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(f'{results_dir}/exp2_fit_max_beta.png', dpi=150)
    plt.close(fig2)
    print(f'Saved: {results_dir}/exp2_fit_max_beta.png')

    return all_results


if __name__ == '__main__':
    # Full production run: alpha=[10,20,40], 50 log-spaced kappa points.
    # alpha=40 requires N_P=1870, dim=112200 — runs fine with sparse expm_multiply.
    results = run_exp2(alpha_list=[10, 20, 40], n_kappa_pts=50)
    print('\nExperiment 2 completed.')
