"""Noise channels: pure dephasing and zero-temperature amplitude damping in Fock basis."""
import numpy as np
import qutip
import scipy.linalg
from typing import Tuple


def pure_dephasing(rho: qutip.Qobj, s: float) -> qutip.Qobj:
    """Apply pure dephasing channel to density matrix rho.
    rho_tilde_nm = exp[-(s/2)(n-m)^2] * rho_nm
    Preserves <n> (number state occupation).
    """
    N = rho.shape[0]
    rho_matrix = rho.full()
    n_indices = np.arange(N)
    # Dephasing kernel: exp[-(s/2)(n-m)^2]
    diff = n_indices[:, None] - n_indices[None, :]
    kernel = np.exp(-0.5 * s * diff ** 2)
    rho_noisy = rho_matrix * kernel
    # Symmetrize and clip
    rho_noisy = (rho_noisy + rho_noisy.conj().T) / 2.0
    return qutip.Qobj(rho_noisy, dims=rho.dims)


def zero_temp_damping(rho: qutip.Qobj, s: float, k_max: int = None) -> qutip.Qobj:
    """Apply zero-temperature amplitude damping channel.
    rho_tilde_nm = exp[-s(n+m)/2] * sum_{k=0}^inf (1-exp(-s))^k
                   * sqrt[(n+k)!(m+k)! / (k!^2 n! m!)] * rho_{n+k, m+k}
    Uses the Appendix-corrected formula with parameter s (not the main-text form).
    Equivalent to passing through a beamsplitter with transmissivity eta = exp(-s).
    """
    from scipy.special import gammaln
    N = rho.shape[0]
    rho_matrix = rho.full()
    eta = np.exp(-s)
    eta_loss = 1.0 - eta  # 1 - exp(-s)
    if k_max is None:
        k_max = N
    rho_noisy = np.zeros((N, N), dtype=complex)
    # Precompute log factorials
    log_fact = np.zeros(2 * N + k_max + 10)
    for i in range(1, len(log_fact)):
        log_fact[i] = log_fact[i - 1] + np.log(i)
    for n_idx in range(N):
        for m_idx in range(N):
            val = 0.0
            prefactor = np.exp(-s * (n_idx + m_idx) / 2.0)
            if abs(prefactor) < 1e-300:
                continue
            for k in range(k_max):
                nk = n_idx + k
                mk = m_idx + k
                if nk >= N or mk >= N:
                    break
                if abs(rho_matrix[nk, mk]) < 1e-300:
                    continue
                if eta_loss <= 0:
                    # No damping; eta_loss^k = 1 only for k=0
                    if k == 0:
                        val += rho_matrix[nk, mk]
                    continue
                # sqrt[(n+k)!(m+k)!/(k!^2 n! m!)] * (1-eta)^k
                # = exp(0.5*(log(n+k)!+log(m+k)!) - log(k!) - 0.5*(log(n!)+log(m!)))
                # Note: k!^2 under sqrt -> single log_fact[k] in exponent
                log_coef = (
                    k * np.log(eta_loss)
                    + 0.5 * (log_fact[nk] + log_fact[mk])
                    - log_fact[k]
                    - 0.5 * (log_fact[n_idx] + log_fact[m_idx])
                )
                coef = np.exp(log_coef)
                val += coef * rho_matrix[nk, mk]
            rho_noisy[n_idx, m_idx] = prefactor * val
    rho_noisy = (rho_noisy + rho_noisy.conj().T) / 2.0
    return qutip.Qobj(rho_noisy, dims=rho.dims)
