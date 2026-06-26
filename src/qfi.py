"""Quantum Fisher Information (QFI) computations."""
import numpy as np
import qutip
import scipy.linalg
from typing import Union
from src.operators import single_mode_ops
from src.utils import qfi_coefficients_mp


def qfi_pure_state(state: qutip.Qobj, N: int) -> float:
    """Compute QFI for a pure state under H = n = a†a using F_Q = 4 Var(n).
    F_Q = 4 (<n^2> - <n>^2)
    """
    _, _, _, _, n = single_mode_ops(N)
    n2 = n * n
    n_mean = qutip.expect(n, state).real
    n2_mean = qutip.expect(n2, state).real
    return 4.0 * (n2_mean - n_mean ** 2)


def qfi_mixed_state(rho: qutip.Qobj, N: int) -> float:
    """Compute QFI for a mixed state under H = n = a†a using the spectral formula.
    F_Q = 2 sum_{k,l} p_kl |<psi_k|n|psi_l>|^2
    where p_kl = (p_k - p_l)^2 / (p_k + p_l) for p_k + p_l > 0.
    """
    _, _, _, _, n = single_mode_ops(N)
    rho_matrix = rho.full()
    # Symmetrize to handle roundoff
    rho_matrix = (rho_matrix + rho_matrix.conj().T) / 2.0
    # Eigendecomposition
    eigvals, eigvecs = scipy.linalg.eigh(rho_matrix)
    # Clip small negative eigenvalues from roundoff
    eigvals = np.clip(eigvals, 0.0, None)
    eigvals /= eigvals.sum()  # renormalize
    n_matrix = n.full()
    # Matrix elements of n in eigenbasis: M[k,l] = <psi_k|n|psi_l>
    M = eigvecs.conj().T @ n_matrix @ eigvecs
    # Vectorized p_kl = (p_k - p_l)^2 / (p_k + p_l) — Custom: no library equivalent
    p_row = eigvals[:, np.newaxis]   # K×1
    p_col = eigvals[np.newaxis, :]   # 1×K
    denom = p_row + p_col
    numer = (p_row - p_col) ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        p_kl = np.where(denom > 1e-30, numer / denom, 0.0)
    fq = np.sum(p_kl * np.abs(M) ** 2)
    return 2.0 * fq


def qfi_analytical_coherent(n_mean: float) -> float:
    """Analytical QFI for coherent state: F_Q^C = 4 <n>."""
    return 4.0 * n_mean


def qfi_analytical_squeezed(n_mean: float) -> float:
    """Analytical QFI for standard squeezed vacuum: F_Q^S = 8(<n>^2 + <n>)."""
    return 8.0 * (n_mean ** 2 + n_mean)


def qfi_analytical_mth_phase(n_mean: float, m: int) -> float:
    """Analytical QFI for mth-phase state:
    F_Q^{mp} = c2 * <n>^2 + c1 * <n>
    c2 = 4 * ((4m-5)!! / ((2m-3)!!)^2 - 1)
    c1 = (4m^2 - 8) / (2m - 3)
    Valid for m >= 2.
    """
    c2, c1 = qfi_coefficients_mp(m)
    return c2 * n_mean ** 2 + c1 * n_mean
