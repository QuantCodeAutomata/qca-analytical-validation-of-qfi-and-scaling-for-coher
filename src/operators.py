"""Single-mode and two-mode bosonic operators in truncated Fock space."""
import numpy as np
import qutip
from typing import Tuple


def single_mode_ops(N: int) -> Tuple:
    """Return (a, adag, x, p, n) for a single-mode bosonic system.
    N: Fock space cutoff.
    x = (a + a†) / sqrt(2), p = (a - a†) / (i sqrt(2))
    """
    a = qutip.destroy(N)
    adag = a.dag()
    n = adag * a
    x = (a + adag) / np.sqrt(2)
    p = (a - adag) / (1j * np.sqrt(2))
    return a, adag, x, p, n


def two_mode_ops(N_LO: int, N_P: int) -> Tuple:
    """Return (a, adag, b, bdag, n_a) for a two-mode system (LO ⊗ pump).
    N_LO: local-oscillator Fock cutoff.
    N_P: pump Fock cutoff.
    """
    eye_LO = qutip.qeye(N_LO)
    eye_P = qutip.qeye(N_P)
    a_bare = qutip.destroy(N_LO)
    b_bare = qutip.destroy(N_P)
    a = qutip.tensor(a_bare, eye_P)
    adag = a.dag()
    b = qutip.tensor(eye_LO, b_bare)
    bdag = b.dag()
    n_a = adag * a
    return a, adag, b, bdag, n_a
