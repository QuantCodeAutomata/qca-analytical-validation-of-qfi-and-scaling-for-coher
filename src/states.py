"""State generation for coherent, squeezed vacuum, mth-phase, and pump-regularized multisqueezed states."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
import qutip
from typing import Optional
from src.operators import single_mode_ops, two_mode_ops
from src.utils import gamma_m_from_n_mean


def coherent_state(N: int, n_mean: float) -> qutip.Qobj:
    """Return a coherent state |alpha> with alpha = sqrt(n_mean) (real positive)."""
    alpha = np.sqrt(n_mean)
    return qutip.coherent(N, alpha)


def squeezed_vacuum_state(N: int, n_mean: float) -> qutip.Qobj:
    """Return a standard squeezed vacuum state with mean occupation n_mean.
    For squeezed vacuum: <n> = sinh^2(r), so r = arcsinh(sqrt(n_mean)).
    The phase convention follows the standard: S(r)|0>, r real positive.
    Uses qutip.squeeze(N, r) which implements S(r) = exp(r/2 (a^2 - a†^2)).
    """
    r = np.arcsinh(np.sqrt(n_mean))
    vac = qutip.basis(N, 0)
    return (qutip.squeeze(N, r) * vac).unit()


def mth_phase_state(N: int, gamma_m: float, m: int) -> qutip.Qobj:
    """Return the mth-phase state |gamma_m> = exp(i gamma_m x^m)|0>.
    Uses the QuTiP matrix exponential.
    N: Fock space cutoff.
    gamma_m: phase parameter.
    m: order (m >= 2).
    """
    a, adag, x, p, n = single_mode_ops(N)
    vac = qutip.basis(N, 0)
    # Operator: i * gamma_m * x^m
    x_power = x
    for _ in range(m - 1):
        x_power = x_power * x
    generator = 1j * gamma_m * x_power
    state = generator.expm() * vac
    return state.unit()


def mth_phase_state_at_n(N: int, n_mean: float, m: int) -> qutip.Qobj:
    """Return mth-phase state with analytically matched mean occupation n_mean.
    Inverts <n> = m^2 gamma_m^2 (2m-3)!! / 2^m.
    Valid for m >= 3.
    """
    assert m >= 3
    gamma_m = gamma_m_from_n_mean(n_mean, m)
    return mth_phase_state(N, gamma_m, m)


def _build_destruction_power_sparse(N: int, m: int) -> sp.csc_matrix:
    """Build sparse a^m operator in Fock space of size N (pure scipy, no QuTiP).

    (a^m)_{n, n+m} = sqrt((n+m)! / n!)  for  n = 0, ..., N-m-1
    """
    rows, cols, vals = [], [], []
    for n in range(N - m):
        # a^m |n+m> = sqrt((n+m)(n+m-1)...(n+1)) |n>
        coeff = 1.0
        for k in range(m):
            coeff *= (n + m - k)
        coeff = np.sqrt(coeff)
        rows.append(n)
        cols.append(n + m)
        vals.append(coeff)
    return sp.csc_matrix((vals, (rows, cols)), shape=(N, N))


def _build_creation_sparse(N: int) -> sp.csc_matrix:
    """Build sparse a† (creation) operator in Fock space of size N."""
    diag = np.sqrt(np.arange(1, N, dtype=float))
    return sp.diags(diag, offsets=1, format='csc', shape=(N, N))


def _coherent_state_fock(N: int, alpha: float) -> np.ndarray:
    """Return coherent state |alpha> as a Fock-basis vector of length N.

    Uses the formula: c_n = exp(-|alpha|^2/2) alpha^n / sqrt(n!)
    """
    n_arr = np.arange(N, dtype=float)
    log_coeffs = -0.5 * alpha ** 2 + n_arr * np.log(alpha + 1e-300) - 0.5 * np.cumsum(np.log(np.where(n_arr > 0, n_arr, 1)))
    log_coeffs[0] = -0.5 * alpha ** 2  # correct n=0 term
    coeffs = np.exp(log_coeffs)
    # normalise numerically
    return coeffs / np.linalg.norm(coeffs)


def pump_regularized_multisqueezed(
    N_LO: int,
    N_P: int,
    kappa: float,
    m: int,
    alpha: float,
) -> qutip.Qobj:
    """Return the reduced local-oscillator density matrix for the pump-regularized
    multisqueezed state.
    Applies U = exp[kappa (a^m b† - a†^m b)] to |0>_LO |alpha>_P and traces out pump.

    Builds the sparse generator directly without dense matrix conversion, then uses
    scipy.sparse.linalg.expm_multiply for the state evolution.

    N_LO: LO Fock cutoff (should be multiple of m).
    N_P: pump Fock cutoff.
    kappa: coupling strength.
    m: squeezing order (3 or 4).
    alpha: real coherent amplitude of pump.
    """
    # Build sparse single-mode operators
    a_m = _build_destruction_power_sparse(N_LO, m)  # a^m on LO
    bdag = _build_creation_sparse(N_P)               # b† on pump
    # Tensor products via Kronecker product: A⊗B acts on joint space LO⊗pump
    # index convention: total_index = i_LO * N_P + i_P
    I_P = sp.eye(N_P, format='csc')
    I_LO = sp.eye(N_LO, format='csc')
    a_m_tens = sp.kron(a_m, I_P, format='csc')           # a^m ⊗ I_P
    adag_m_tens = sp.kron(a_m.conj().T, I_P, format='csc')  # a†^m ⊗ I_P
    bdag_tens = sp.kron(I_LO, bdag, format='csc')         # I_LO ⊗ b†
    b_tens = sp.kron(I_LO, bdag.conj().T, format='csc')   # I_LO ⊗ b
    # Anti-Hermitian generator G = kappa (a^m b† - a†^m b)
    G = kappa * (a_m_tens.dot(bdag_tens) - adag_m_tens.dot(b_tens))
    # Initial state: |0>_LO ⊗ |alpha>_P
    vac_LO = np.zeros(N_LO, dtype=complex)
    vac_LO[0] = 1.0
    coh_P = _coherent_state_fock(N_P, alpha)
    psi0_vec = np.kron(vac_LO, coh_P)  # matches LO-first tensor convention
    # Evolve: psi = exp(G) psi0 via Krylov (no full matrix exponentiation needed)
    psi_vec = expm_multiply(G, psi0_vec)
    # Partial trace over pump: rho_LO[i,j] = sum_k psi[i,k] conj(psi[j,k])
    psi_mat = psi_vec.reshape(N_LO, N_P)
    rho_arr = psi_mat @ psi_mat.conj().T
    # Symmetrize to remove floating-point asymmetry, then return as QuTiP density matrix
    rho_arr = (rho_arr + rho_arr.conj().T) / 2.0
    return qutip.Qobj(rho_arr, dims=[[N_LO], [N_LO]])
