# Quantum Metrology Project — Agent Memory

## Environment
- Python 3.12, QuTiP 5.3.0, SciPy 1.14.1, NumPy 1.26.4
- Run path: set `sys.path.insert(0, '/workspace/project')` or run from `/workspace/project`
- All imports use absolute `src.*` style (no relative imports)

## Project Layout
```
src/
  utils.py       — double_factorial, gamma_m_from_n_mean, qfi_coefficients_mp,
                   beta_exponent_mp, crossover_occupation_mp
  operators.py   — single_mode_ops(N) → (a,adag,x,p,n); two_mode_ops(N_LO,N_P)
  states.py      — coherent_state, squeezed_vacuum_state, mth_phase_state,
                   mth_phase_state_at_n, pump_regularized_multisqueezed
  qfi.py         — qfi_pure_state, qfi_mixed_state, qfi_analytical_{coherent,squeezed,mth_phase}
  channels.py    — pure_dephasing, zero_temp_damping
  observables.py — sym_monomial, build_observable_pool, compute_sensitivity
  __init__.py    — re-exports all public symbols from all 6 modules
```

## QuTiP 5 API Notes
- `qutip.squeezed_vacuum` is **removed** in QuTiP 5.
  Use `qutip.squeeze(N, r) * qutip.basis(N, 0)` instead.
  `states.py` already implements this correctly.
- `Qobj.full()` returns the dense numpy matrix (unchanged from v4).
- `Qobj.proj()` still builds |ψ><ψ| for kets.
- `qutip.expect` returns a numpy scalar (may be complex); `.real` to extract.

## Key Physics / Implementation Notes

### Fock-space truncation
- Convergence depends strongly on state type and N:
  - Coherent state (n_mean=3): N ≥ 20 for <0.01% QFI error
  - Squeezed vacuum (n_mean=3): N ≥ 60 for <0.2%, N ≥ 80 for <0.02%
  - mth-phase state (m=3, n_mean=4): needs N > 200 to converge; use small
    n_mean (≤ 0.5) with N=40 for quick tests

### QFI formulas
- Pure state: F_Q = 4 Var(n) = 4(<n²> − <n>²)
- Mixed state: spectral formula F_Q = 2Σ_{k,l} (p_k−p_l)²/(p_k+p_l) |<k|n|l>|²
- Coherent: F_Q = 4<n>; Squeezed vacuum: F_Q = 8(<n>²+<n>)
- mth-phase: F_Q = c2·<n>² + c1·<n>,
  c2 = 4·((4m-5)!!/(2m-3)!!² − 1), c1 = (4m²−8)/(2m−3)

### channels.zero_temp_damping
- Implements the "Appendix-corrected formula" from the source paper.
- Does **not** exactly preserve trace in truncated Fock space; this is expected.
- `log_coef` has two `−log_fact[k]` terms (intentional per spec — matches paper appendix).
- Physical check: <n> decreases after damping (verified).

### observables.compute_sensitivity
- For a coherent state with max_order=2 pool (x, p, x², xp, p²),
  S_opt equals the QFI exactly. This is expected: x and n both generate
  the same single-parameter shift, and quadratic observables saturate Cramér-Rao.
- `expect_val` dispatches on `state.type == 'ket'` for kets vs density matrices.

## Experiment Results (last run)

### Exp2 — Pump-regularized multisqueezed states
- m=3: fit_a=0.0752, fit_b=0.1359; max_beta(α=10)=1.6121, max_beta(α=40)=1.7893
- m=4: fit_a=0.0385, fit_b=0.1458; max_beta(α=10)=1.5215, max_beta(α=40)=1.6049
- N_LO=60 (LCM of 3,4 × 5); N_P = α² + 6α + 30; kappa_max = 0.55/α (m=3), 0.090/α (m=4)

### Exp3 — Useful metrology (S(M)/F_Q ratios)
- phase m=3, k=4: R_mean=0.818, R_min=0.369
- phase m=4, k=6: R_mean=0.867, R_min=0.664
- ms m=3, k=6 (near-vacuum): R_mean=1.0, R_min=1.0 (near-Gaussian → Cramér-Rao saturated)
- ms m=4, k=8 (near-vacuum): R_mean=1.0, R_min=1.0
- **Bug fixed**: `expect_rho` in `compute_sensitivity_at_theta0` must return raw complex
  value (not float(np.real(...))), otherwise commutator response q=0 for pure ket states.

### Exp4 — Decoherence robustness (s_c values)
- phase m=3 dephasing: s_c(n=0.5)=0.0763, s_c(n=1.0)=0.0790
- phase m=3 damping:   s_c(n=0.5)=0.5816, s_c(n=1.0)=0.5056
- phase m=4 dephasing: s_c(n=0.5)=0.0792, s_c(n=1.0)=0.0798
- phase m=4 damping:   s_c(n=0.5)=3.889,  s_c(n=1.0)=0.483

## Smoke-Test Quick Reference
```python
import sys; sys.path.insert(0, '/workspace/project')
from src import *
N = 60
psi = coherent_state(N, 3.0)
print(qfi_pure_state(psi, N))        # → 12.0
print(qfi_analytical_coherent(3.0))  # → 12.0
```
