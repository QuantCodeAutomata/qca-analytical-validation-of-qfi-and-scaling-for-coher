"""Quadrature observable pools and sensitivity optimization."""
import numpy as np
import qutip
import scipy.linalg
from itertools import product, permutations
from typing import List, Tuple
from src.operators import single_mode_ops


def sym_monomial(N: int, n_x: int, n_p: int) -> qutip.Qobj:
    """Construct the fully symmetrized (Weyl-ordered) monomial x^{n_x} p^{n_p}.
    Averages over all distinct operator-ordering permutations.
    """
    a, adag, x, p, n = single_mode_ops(N)
    total = n_x + n_p
    if total == 0:
        return qutip.qeye(N)
    word = [x] * n_x + [p] * n_p
    # Generate all distinct permutations
    all_perms = set(permutations(range(total)))
    result = qutip.Qobj(np.zeros((N, N), dtype=complex))
    for perm in all_perms:
        op = qutip.qeye(N)
        for idx in perm:
            op = op * word[idx]
        result = result + op
    result = result * (1.0 / len(all_perms))
    return result


def build_observable_pool(N: int, max_order: int) -> List[qutip.Qobj]:
    """Build pool of all symmetrized monomials in x, p up to total degree max_order.
    Returns list of Hermitian operators.
    """
    pool = []
    for degree in range(1, max_order + 1):
        for n_p in range(degree + 1):
            n_x = degree - n_p
            op = sym_monomial(N, n_x, n_p)
            # Keep only Hermitian operators
            op_h = (op + op.dag()) / 2.0
            pool.append(op_h)
    return pool


def compute_sensitivity(
    state: qutip.Qobj,
    pool: List[qutip.Qobj],
    N: int,
    rcond: float = 1e-12,
) -> Tuple[float, np.ndarray]:
    """Compute optimized sensitivity S(M) for a state under H=n.
    Uses S(A) = [d/dtheta <A>]^2 / Var(A) at theta=0.
    The response q_n = -i<[A_n, H]> and covariance G_nm = Cov(A_n, A_m).
    Returns (S_opt, coefficients).
    """
    _, _, _, _, n_op = single_mode_ops(N)
    is_pure = state.type == 'ket'

    def expect_val(op):
        if is_pure:
            return qutip.expect(op, state).real
        else:
            return (state * op).tr().real

    def expect_complex(op):
        if is_pure:
            return qutip.expect(op, state)
        else:
            return (state * op).tr()

    K = len(pool)
    # Covariance matrix G_nm = (1/2)<A_n A_m + A_m A_n> - <A_n><A_m>
    G = np.zeros((K, K), dtype=float)
    q = np.zeros(K, dtype=float)
    means = np.array([expect_val(A) for A in pool])
    for i, Ai in enumerate(pool):
        for j, Aj in enumerate(pool):
            if j < i:
                G[i, j] = G[j, i]
                continue
            anti_comm = (Ai * Aj + Aj * Ai) * 0.5
            G[i, j] = expect_val(anti_comm) - means[i] * means[j]
        # Response: q_i = -i <[A_i, H]>
        comm = Ai * n_op - n_op * Ai
        q[i] = (-1j * expect_complex(comm)).real

    # Optimal sensitivity: S = q^T G^{-1} q
    G_inv = np.linalg.pinv(G, rcond=rcond)
    S_opt = float(q @ G_inv @ q)
    coeffs = G_inv @ q
    return S_opt, coeffs
