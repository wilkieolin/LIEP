import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# LIEP-LEAN — the Łojasiewicz argument (Proof A §A.3, `rem:lojasiewicz` and `prop:aligned`)

Added 2026-11-10 after the remark "Convergence to a single point" was restated as a proposition
with a proof. The Łojasiewicz gradient inequality itself (a theorem of real-analytic geometry)
is not in Mathlib and is taken as a **hypothesis**; what is checked is the calculus that the
written proof performs with it:

* `A_lojasiewicz_length` — the finite-length estimate. Written in scalar form along one
  trajectory: `φ(t) = Φ(θ(t))` is the energy and `g(t) = ‖∇Φ(θ(t))‖ = ‖θ'(t)‖` the speed, so the
  chain rule `φ' = −g²` is a hypothesis rather than derived from a vector-valued ODE. The
  conclusion `∫ g ≤ (c/ϑ)(φ(t0) − f̄)^ϑ` is the bound the proof integrates. Status 2 because the
  inequality and the chain rule are hypotheses; the accumulation-point and trapping steps of the
  proof are not restated (they remain under the status-3 tag in `NotFormalised.lean`).
* `A_lojasiewicz_crit_value` — inside a Łojasiewicz neighbourhood every critical point carries
  the reference value, the one-line fact the instability step of `prop:aligned` rests on.
-/

namespace Liep

open Set

/-- Critical points inside a Łojasiewicz neighbourhood all carry the reference value: if
`|x − f̄|^(1−ϑ) ≤ c · 0` with `ϑ < 1`, then `x = f̄`. -/
-- [1] prop:aligned
theorem A_lojasiewicz_crit_value {x fbar c ϑ : ℝ}
    (hL : |x - fbar| ^ (1 - ϑ) ≤ c * 0) : x = fbar := by
  rw [mul_zero] at hL
  have h0 : |x - fbar| ^ (1 - ϑ) = 0 := le_antisymm hL (Real.rpow_nonneg (abs_nonneg _) _)
  rw [Real.rpow_eq_zero_iff_of_nonneg (abs_nonneg _)] at h0
  exact sub_eq_zero.mp (abs_eq_zero.mp h0.1)

/-- The Łojasiewicz length bound in scalar form. Along a gradient trajectory the energy `φ`
satisfies `φ' = −g²` where `g = ‖∇f‖ = ‖γ'‖`; if the gradient inequality
`(φ − f̄)^(1−ϑ) ≤ c g` holds on `[t0, t1]` and `φ > f̄` there, the length `∫ g` is bounded by
`(c/ϑ)(φ(t0) − f̄)^ϑ`. -/
-- [2] rem:lojasiewicz
theorem A_lojasiewicz_length {φ g : ℝ → ℝ} {t0 t1 fbar c ϑ : ℝ} (ht : t0 ≤ t1)
    (hc : 0 < c) (hϑ0 : 0 < ϑ)
    (hφ : ∀ t ∈ Icc t0 t1, HasDerivAt φ (-(g t) ^ 2) t)
    (hg0 : ∀ t ∈ Icc t0 t1, 0 ≤ g t)
    (hgc : ContinuousOn g (Icc t0 t1))
    (hpos : ∀ t ∈ Icc t0 t1, fbar < φ t)
    (hL : ∀ t ∈ Icc t0 t1, (φ t - fbar) ^ (1 - ϑ) ≤ c * g t) :
    ∫ t in t0..t1, g t ≤ (c / ϑ) * (φ t0 - fbar) ^ ϑ := by
  have hI : uIcc t0 t1 = Icc t0 t1 := uIcc_of_le ht
  -- ψ = (φ − f̄)^ϑ and its derivative
  set ψ' : ℝ → ℝ := fun t => (-(g t) ^ 2) * ϑ * (φ t - fbar) ^ (ϑ - 1) with hψ'
  have hψ : ∀ t ∈ Icc t0 t1, HasDerivAt (fun t => (φ t - fbar) ^ ϑ) (ψ' t) t := by
    intro t ht'
    have h1 : HasDerivAt (fun t => φ t - fbar) (-(g t) ^ 2) t := (hφ t ht').sub_const _
    exact h1.rpow_const (Or.inl (sub_pos.mpr (hpos t ht')).ne')
  -- continuity of φ and of ψ' on the interval
  have hφc : ContinuousOn φ (Icc t0 t1) := fun t ht' => (hφ t ht').continuousAt.continuousWithinAt
  have hψ'c : ContinuousOn ψ' (Icc t0 t1) := by
    have h1 : ContinuousOn (fun t => φ t - fbar) (Icc t0 t1) := hφc.sub continuousOn_const
    have h2 : ContinuousOn (fun t => (φ t - fbar) ^ (ϑ - 1)) (Icc t0 t1) :=
      h1.rpow_const (fun t ht' => Or.inl (sub_pos.mpr (hpos t ht')).ne')
    exact (((hgc.pow 2).neg).mul continuousOn_const).mul h2
  have hint : ∫ t in t0..t1, ψ' t = (φ t1 - fbar) ^ ϑ - (φ t0 - fbar) ^ ϑ :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t ht' => hψ t (hI ▸ ht'))
      (hψ'c.intervalIntegrable_of_Icc ht)
  -- pointwise: (ϑ/c) g ≤ −ψ'
  have hpt : ∀ t ∈ Icc t0 t1, (ϑ / c) * g t ≤ -ψ' t := by
    intro t ht'
    have hpos' := sub_pos.mpr (hpos t ht')
    have hgpos : 0 < g t := by
      rcases (hg0 t ht').lt_or_eq with h | h
      · exact h
      · exfalso
        have := hL t ht'
        rw [← h, mul_zero] at this
        exact absurd this (not_le.mpr (Real.rpow_pos_of_pos hpos' _))
    have hA : (φ t - fbar) ^ (ϑ - 1) = ((φ t - fbar) ^ (1 - ϑ))⁻¹ := by
      rw [← Real.rpow_neg hpos'.le]; congr 1; ring
    have hB : (c * g t)⁻¹ ≤ ((φ t - fbar) ^ (1 - ϑ))⁻¹ :=
      inv_anti₀ (Real.rpow_pos_of_pos hpos' _) (hL t ht')
    simp only [hψ']
    rw [hA]
    have hcg : 0 < c * g t := mul_pos hc hgpos
    calc (ϑ / c) * g t = ϑ * (g t) ^ 2 * (c * g t)⁻¹ := by field_simp
      _ ≤ ϑ * (g t) ^ 2 * ((φ t - fbar) ^ (1 - ϑ))⁻¹ :=
          mul_le_mul_of_nonneg_left hB (by positivity)
      _ = -((-(g t) ^ 2) * ϑ * ((φ t - fbar) ^ (1 - ϑ))⁻¹) := by ring
  -- integrate
  have hgi : IntervalIntegrable g MeasureTheory.volume t0 t1 := hgc.intervalIntegrable_of_Icc ht
  have hψ'i : IntervalIntegrable ψ' MeasureTheory.volume t0 t1 := hψ'c.intervalIntegrable_of_Icc ht
  have hmono : ∫ t in t0..t1, (ϑ / c) * g t ≤ ∫ t in t0..t1, -ψ' t :=
    intervalIntegral.integral_mono_on ht (hgi.const_mul _) hψ'i.neg hpt
  rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_neg, hint] at hmono
  have hψ1 : 0 ≤ (φ t1 - fbar) ^ ϑ := Real.rpow_nonneg (sub_pos.mpr (hpos t1 ⟨ht, le_rfl⟩)).le _
  have hϑc : 0 < ϑ / c := div_pos hϑ0 hc
  have : (ϑ / c) * ∫ t in t0..t1, g t ≤ (φ t0 - fbar) ^ ϑ := by linarith
  calc ∫ t in t0..t1, g t = (c / ϑ) * ((ϑ / c) * ∫ t in t0..t1, g t) := by field_simp
    _ ≤ (c / ϑ) * (φ t0 - fbar) ^ ϑ := mul_le_mul_of_nonneg_left this (div_pos hc hϑ0).le

end Liep
