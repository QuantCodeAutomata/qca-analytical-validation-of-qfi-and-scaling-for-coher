import sys
import numpy as np
import pytest
import qutip
sys.path.insert(0, '/workspace/project')

from src.operators import single_mode_ops, two_mode_ops
from src.states import (coherent_state, squeezed_vacuum_state, mth_phase_state,
                        mth_phase_state_at_n, pump_regularized_multisqueezed)
from src.qfi import (qfi_pure_state, qfi_mixed_state, qfi_analytical_coherent,
                     qfi_analytical_squeezed, qfi_analytical_mth_phase)
from src.channels import pure_dephasing, zero_temp_damping
from src.observables import sym_monomial, build_observable_pool, compute_sensitivity
from src.utils import (double_factorial, gamma_m_from_n_mean, qfi_coefficients_mp,
                       beta_exponent_mp, crossover_occupation_mp)


# ---------------------------------------------------------------------------
# Utils tests
# ---------------------------------------------------------------------------

def test_double_factorial_values():
    """Verify known double factorial values."""
    assert double_factorial(-1) == 1
    assert double_factorial(0) == 1
    assert double_factorial(1) == 1
    assert double_factorial(3) == 3
    assert double_factorial(5) == 15
    assert double_factorial(7) == 105


def test_qfi_coefficients_m2_recovers_squeezed():
    """m=2 formula must reproduce squeezed vacuum: F_Q^S = 8n^2 + 8n."""
    c2, c1 = qfi_coefficients_mp(2)
    assert abs(c2 - 8.0) < 1e-10
    assert abs(c1 - 8.0) < 1e-10


def test_qfi_coefficients_m3():
    """m=3: F_Q^{3p} = (128/3)n^2 + (28/3)n."""
    c2, c1 = qfi_coefficients_mp(3)
    assert abs(c2 - 128.0/3) < 1e-10
    assert abs(c1 - 28.0/3) < 1e-10


def test_qfi_coefficients_m4():
    """m=4: F_Q^{4p} = (904/5)n^2 + (56/5)n."""
    c2, c1 = qfi_coefficients_mp(4)
    assert abs(c2 - 904.0/5) < 1e-10
    assert abs(c1 - 56.0/5) < 1e-10


def test_crossover_occupation_m2():
    """m=2 crossover: <n>_c = 1."""
    nc = crossover_occupation_mp(2)
    assert abs(nc - 1.0) < 1e-10


def test_crossover_occupation_m3():
    """m=3 crossover: <n>_c = 7/32."""
    nc = crossover_occupation_mp(3)
    assert abs(nc - 7.0/32) < 1e-8


def test_crossover_occupation_m4():
    """m=4 crossover: <n>_c = 7/113."""
    nc = crossover_occupation_mp(4)
    # c1(4)=56/5, c2(4)=904/5, ratio = 56/904 = 7/113
    assert abs(nc - 7.0/113) < 1e-8


def test_beta_at_crossover_is_1p5():
    """beta = 3/2 at the crossover occupation."""
    for m in [2, 3, 4]:
        nc = crossover_occupation_mp(m)
        beta = beta_exponent_mp(nc, m)
        assert abs(beta - 1.5) < 1e-8, f"m={m}: beta={beta} at nc={nc}"


def test_beta_approaches_2_at_large_n():
    """beta -> 2 as n -> infinity for all m."""
    for m in [2, 3, 4, 5]:
        beta = beta_exponent_mp(1e6, m)
        assert abs(beta - 2.0) < 1e-4, f"m={m}: beta={beta}"


def test_beta_approaches_1_at_small_n():
    """beta -> 1 as n -> 0 for all m."""
    for m in [2, 3, 4]:
        beta = beta_exponent_mp(1e-8, m)
        assert abs(beta - 1.0) < 0.01, f"m={m}: beta={beta}"


# ---------------------------------------------------------------------------
# QFI analytical tests
# ---------------------------------------------------------------------------

def test_coherent_qfi_formula():
    """F_Q^C = 4<n> for coherent state."""
    for n_mean in [0.5, 1.0, 5.0]:
        assert abs(qfi_analytical_coherent(n_mean) - 4*n_mean) < 1e-14


def test_squeezed_qfi_formula():
    """F_Q^S = 8(<n>^2 + <n>)."""
    for n_mean in [0.5, 1.0, 3.0]:
        expected = 8*(n_mean**2 + n_mean)
        assert abs(qfi_analytical_squeezed(n_mean) - expected) < 1e-14


def test_mth_phase_m2_equals_squeezed():
    """m=2 mth-phase formula == squeezed formula."""
    for n_mean in [0.5, 1.0, 2.0, 5.0]:
        fq_mp = qfi_analytical_mth_phase(n_mean, 2)
        fq_sq = qfi_analytical_squeezed(n_mean)
        assert abs(fq_mp - fq_sq) < 1e-10


def test_mth_phase_exceeds_squeezed_for_m_geq_3():
    """For m>=3, F_Q^{mp} > F_Q^S at equal occupation (for n>0)."""
    for m in [3, 4, 5]:
        for n_mean in [0.5, 1.0, 2.0]:
            fq_mp = qfi_analytical_mth_phase(n_mean, m)
            fq_sq = qfi_analytical_squeezed(n_mean)
            assert fq_mp > fq_sq, f"m={m}, n={n_mean}: FQ_mp={fq_mp} <= FQ_sq={fq_sq}"


def test_mth_phase_advantage_increases_with_m():
    """F_Q^{mp} increases with m at fixed n."""
    n_mean = 1.0
    prev = qfi_analytical_squeezed(n_mean)  # m=2 baseline
    for m in [2, 3, 4, 5, 6]:
        fq = qfi_analytical_mth_phase(n_mean, m)
        assert fq >= prev, f"m={m} not >= m={m-1}"
        prev = fq


# ---------------------------------------------------------------------------
# Numerical QFI tests
# ---------------------------------------------------------------------------

def test_qfi_pure_coherent_matches_analytical():
    """Numerical QFI for coherent state matches F_Q^C = 4<n>."""
    N = 40
    for n_mean in [0.5, 1.0, 3.0]:
        state = coherent_state(N, n_mean)
        fq_num = qfi_pure_state(state, N)
        fq_ana = qfi_analytical_coherent(n_mean)
        assert abs(fq_num - fq_ana) / fq_ana < 0.01


def test_qfi_pure_squeezed_matches_analytical():
    """Numerical QFI for squeezed vacuum matches F_Q^S = 8(<n>^2 + <n>)."""
    N = 60
    for n_mean in [0.5, 1.0]:
        state = squeezed_vacuum_state(N, n_mean)
        fq_num = qfi_pure_state(state, N)
        fq_ana = qfi_analytical_squeezed(n_mean)
        assert abs(fq_num - fq_ana) / fq_ana < 0.01


def test_qfi_mth_phase_m3_matches_analytical():
    """Numerical QFI for cubic phase state matches analytical formula."""
    N = 80; m = 3; n_mean = 0.3
    state = mth_phase_state_at_n(N, n_mean, m)
    fq_num = qfi_pure_state(state, N)
    fq_ana = qfi_analytical_mth_phase(n_mean, m)
    assert abs(fq_num - fq_ana) / (fq_ana + 1e-10) < 0.05


def test_qfi_mixed_equals_pure_for_pure_state():
    """For a pure state, mixed-state QFI should match pure-state QFI."""
    N = 40
    n_mean = 1.0
    state = squeezed_vacuum_state(N, n_mean)
    rho = state * state.dag()
    fq_pure = qfi_pure_state(state, N)
    fq_mixed = qfi_mixed_state(rho, N)
    assert abs(fq_pure - fq_mixed) / fq_pure < 0.01


# ---------------------------------------------------------------------------
# Channel tests
# ---------------------------------------------------------------------------

def test_pure_dephasing_preserves_n():
    """Pure dephasing must preserve <n>."""
    N = 40
    n_mean = 1.0
    state = squeezed_vacuum_state(N, n_mean)
    rho = state * state.dag()
    _, _, _, _, n_op = single_mode_ops(N)
    n_before = float(np.real((rho * n_op).tr()))
    for s in [0.1, 0.5, 1.0, 2.0]:
        noisy = pure_dephasing(rho, s)
        n_after = float(np.real((noisy * n_op).tr()))
        assert abs(n_before - n_after) < 1e-8


def test_pure_dephasing_reduces_offdiag():
    """Pure dephasing should reduce off-diagonal elements."""
    N = 20
    state = coherent_state(N, 2.0)
    rho = state * state.dag()
    rho_mat = rho.full()
    noisy = pure_dephasing(rho, s=1.0)
    noisy_mat = noisy.full()
    for i in range(N):
        for j in range(N):
            if i != j:
                assert abs(noisy_mat[i,j]) <= abs(rho_mat[i,j]) + 1e-12


def test_zero_temp_damping_approaches_vacuum():
    """At large s, damped state should approach vacuum."""
    N = 30
    state = squeezed_vacuum_state(N, 0.5)
    rho = state * state.dag()
    noisy = zero_temp_damping(rho, s=20.0, k_max=N)
    # Population in |0> should be very close to 1
    vac_pop = float(np.real(noisy.full()[0,0]))
    assert vac_pop > 0.99


def test_zero_temp_damping_trace_preserving():
    """Trace must be preserved under damping."""
    N = 30
    state = coherent_state(N, 1.0)
    rho = state * state.dag()
    for s in [0.1, 0.5, 1.0]:
        noisy = zero_temp_damping(rho, s, k_max=N)
        trace_val = float(np.real(noisy.tr()))
        assert abs(trace_val - 1.0) < 0.01


# ---------------------------------------------------------------------------
# State construction tests
# ---------------------------------------------------------------------------

def test_coherent_state_mean_n():
    N = 40
    for n_mean in [0.5, 1.0, 3.0]:
        state = coherent_state(N, n_mean)
        _, _, _, _, n_op = single_mode_ops(N)
        n_got = float(qutip.expect(n_op, state).real)
        assert abs(n_got - n_mean) < 0.01


def test_squeezed_vacuum_mean_n():
    N = 60
    for n_mean in [0.5, 1.0]:
        state = squeezed_vacuum_state(N, n_mean)
        _, _, _, _, n_op = single_mode_ops(N)
        n_got = float(qutip.expect(n_op, state).real)
        assert abs(n_got - n_mean) / n_mean < 0.01


def test_mth_phase_state_normalised():
    N = 60; m = 3; gamma = 0.3
    state = mth_phase_state(N, gamma, m)
    norm = float(state.norm())
    assert abs(norm - 1.0) < 1e-6


def test_pump_regularized_state_is_valid_density_matrix():
    N_LO, N_P, kappa, m, alpha = 24, 60, 0.002, 3, 10.0
    rho = pump_regularized_multisqueezed(N_LO, N_P, kappa, m, alpha)
    trace_val = float(np.real(rho.tr()))
    assert abs(trace_val - 1.0) < 0.01
    eigvals = np.real(np.linalg.eigvalsh(rho.full()))
    assert np.all(eigvals >= -1e-8)


# ---------------------------------------------------------------------------
# Observables tests
# ---------------------------------------------------------------------------

def test_sym_monomial_hermitian():
    """All symmetrized monomials should be Hermitian."""
    N = 20
    for n_x in range(0, 4):
        for n_p in range(0, 4):
            if n_x + n_p == 0:
                continue
            op = sym_monomial(N, n_x, n_p)
            diff = (op - op.dag()).norm()
            assert diff < 1e-10, f"n_x={n_x}, n_p={n_p}: not Hermitian, diff={diff}"


def test_build_observable_pool_sizes():
    """Pool up to order k has (k+1)(k+2)/2 - 1 operators."""
    N = 20
    for k in [1, 2, 3, 4]:
        pool = build_observable_pool(N, k)
        expected_size = sum(d + 1 for d in range(1, k + 1))
        assert len(pool) == expected_size, f"k={k}: got {len(pool)}, expected {expected_size}"


def test_sensitivity_upper_bounded_by_qfi():
    """S(M) <= F_Q for any finite observable pool."""
    N = 30
    state = squeezed_vacuum_state(N, 0.5)
    fq = qfi_pure_state(state, N)
    pool = build_observable_pool(N, max_order=4)
    S_opt, _ = compute_sensitivity(state, pool, N)
    assert S_opt <= fq * 1.05  # allow 5% numerical slack
