"""Utility functions for quantum metrology calculations."""
import numpy as np
from scipy.special import factorial2
from typing import Union


def double_factorial(n: int) -> int:
    """Compute n!! (double factorial) for integer n >= -1.
    Conventions: (-1)!! = 1, 0!! = 1."""
    if n < -1:
        raise ValueError(f"double_factorial undefined for n={n}")
    if n <= 0:
        return 1
    return int(factorial2(n, exact=True))


def gamma_m_from_n_mean(n_mean: float, m: int) -> float:
    """Invert <n> = m^2 * gamma_m^2 * (2m-3)!! / 2^m to get gamma_m.
    Valid for m >= 3."""
    assert m >= 3, "Formula valid for m >= 3"
    assert n_mean >= 0, "Mean occupation must be non-negative"
    df = double_factorial(2 * m - 3)
    gamma_sq = n_mean * (2 ** m) / (m ** 2 * df)
    return np.sqrt(gamma_sq)


def qfi_coefficients_mp(m: int) -> tuple:
    """Return (c2, c1) for the mth-phase QFI formula
    F_Q^{mp} = c2 * <n>^2 + c1 * <n>, where
    c2 = 4 * ((4m-5)!! / ((2m-3)!!)^2 - 1)
    c1 = (4m^2 - 8) / (2m - 3)
    Valid for m >= 2.
    """
    df_4m5 = double_factorial(4 * m - 5)
    df_2m3 = double_factorial(2 * m - 3)
    c2 = 4.0 * (df_4m5 / (df_2m3 ** 2) - 1.0)
    c1 = (4.0 * m ** 2 - 8.0) / (2.0 * m - 3.0)
    return c2, c1


def beta_exponent_mp(n_mean: float, m: int) -> float:
    """Local scaling exponent beta = d log F_Q / d log <n> for mth-phase states.
    beta = 2 - c1 / (c2 * <n> + c1)
    """
    c2, c1 = qfi_coefficients_mp(m)
    if c2 * n_mean + c1 <= 0:
        return 1.0
    return 2.0 - c1 / (c2 * n_mean + c1)


def crossover_occupation_mp(m: int) -> float:
    """Occupation <n> where beta = 3/2, i.e., the SQL-to-Heisenberg crossover.
    Solves beta = 3/2 analytically: <n>_c = c1 / c2
    """
    c2, c1 = qfi_coefficients_mp(m)
    return c1 / c2
