/-!
# LIEP-LEAN — statements recorded but not machine-checked

Each tag below names a claim of Proof A or Proof B that this project does **not** formalise,
with the reason. They are listed here so that the checker counts them (status 3) and the
FINDINGS can say exactly what the Lean project does not cover. Nothing here is left as an unproved
declaration; the file holds tags only.

The reason in every case is the same: the written proof invokes a named theorem of dynamical
systems or analysis (LaSalle's invariance principle, the Łojasiewicz gradient inequality, the
implicit function theorem for the equilibrium branch, Tikhonov's singular-perturbation estimate,
the spectral radius of the path graph) whose Lean statement would require modelling ODE
trajectories or spectral theory that Mathlib does not yet package in the needed form; the
*pointwise* identities those arguments rest on are proved in the other files.
-/

-- [3] prop:lyapunov
-- convergence to the critical set (LaSalle): only the pointwise identity `⟨D, Π_z D⟩ = ‖Π_z D‖²`
-- and `Π_z z = 0` are checked (`tproj_inner`, `tproj_self`, `tproj_decay`).

-- [3] rem:lojasiewicz
-- convergence to a single point: the Łojasiewicz gradient inequality itself (not in Mathlib), the
-- existence of an accumulation point and the trapping step are not formalised; the length bound the
-- proof integrates is (`A_lojasiewicz_length`, 2026-11-10, Lojasiewicz.lean, with the inequality and
-- the chain rule as hypotheses).

-- [3] prop:relax-lyapunov
-- convergence to the aligned fixed points (LaSalle): only the descent identity, its sign, its
-- equality case and the radial derivative are checked (`A_relax_descent_*`, `A_radial*`).

-- [3] rem:integrators
-- the Hessian factorisation `∇²Φ = Λ (I − J)` and the local stability comparison of the two
-- schemes: not formalised.

-- [3] rem:convergence-caveat
-- the discrete LaSalle conclusion: only the two inequalities behind `eq:step-bound-app` are
-- checked (`A_step_v_bound`, `A_step_descent`).

-- [3] prop:regime
-- (H2) implicit-function smoothness of the branch and (H4) the Tikhonov/Grönwall tracking
-- estimate: not formalised; the single-mode in-phase/quadrature split is (`A_single_mode`).

-- [3] prop:centered-average
-- the change-of-variables identity with the weight `w(β) = 4β²/(πε²√(ε²−β²))` and `∫w = 1`:
-- not formalised; the cubic-model identity it implies is (`A_centered_average`).

-- [3] rem:B-codebook
-- the value `χ² = 2 + (√5 − 1)/128` for the codebook of the measurements (64 oscillators, 10 classes):
-- a finite trigonometric sum, derived in the text and not formalised; `χ ≤ 2` is (`B_code_dist_le_two`).

-- [3] prop:B-atten
-- the three linear-algebra bounds the proof takes from the weights (`|(W₂ᵀ z)_j| ≤ ν`, `|(W₂ δ)_k| ≤ r‖δ‖`,
-- `‖W₂ᵀ z‖ ≤ ρ₂ √d₂`) are hypotheses of `B_atten_hidden` and `B_atten_output`; the chaining of the two
-- steps (`e₁ ≤ E₁` feeding Step 2) is done in the text.

-- Removed from Supplementary Note B on 2026-12-01 together with their statements: `eq:B-chain`
-- (spectral radius of the chain matrix), `cor:B-scalar` (scalar form of the perturbation bound) and the
-- general-depth form of `thm:B-perturbation` with its Neumann-series step (the note states two layers,
-- which `B_perturbation_two` proves in full).
