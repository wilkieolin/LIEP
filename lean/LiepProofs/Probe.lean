import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Integral.CircleIntegral
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

/-!
# LIEP-LEAN — probes and demodulation (Proof A §A.5, §A.5.1, §A.6, §A.7)

`eq:centered-app`, `prop:centered-average`, `prop:ab`, `prop:contour`, `eq:lockin-average-app`
and the single-mode low-pass computation in the proof of `prop:regime`.
-/

namespace Liep

open Real intervalIntegral ComplexConjugate

/-! ### Static estimators (`eq:centered-app`) -/

/-- `eq:centered-app` for the Taylor model `z*(β) = z° + β u₁ + β² u₂ + β³ u₃`: the centred
difference cancels the even orders exactly. -/
-- [1] eq:centered-app
theorem A_centered_difference (z0 u1 u2 u3 : ℂ) {β : ℂ} (hβ : β ≠ 0) :
    ((z0 + β * u1 + β ^ 2 * u2 + β ^ 3 * u3) - (z0 + (-β) * u1 + (-β) ^ 2 * u2 + (-β) ^ 3 * u3))
      / (2 * β) = u1 + β ^ 2 * u3 := by
  field_simp
  ring

/-- The one-sided difference carries the `O(β)` bias `β u₂` ("Static estimators" paragraph). -/
-- [1] eq:centered-app
theorem A_onesided_difference (z0 u1 u2 u3 : ℂ) {β : ℂ} (hβ : β ≠ 0) :
    ((z0 + β * u1 + β ^ 2 * u2 + β ^ 3 * u3) - z0) / β = u1 + β * u2 + β ^ 2 * u3 := by
  field_simp
  ring

/-! ### The cosine probe (`prop:centered-average`) -/

theorem integral_cos_zero_two_pi : ∫ φ in (0:ℝ)..(2 * π), Real.cos φ = 0 := by
  rw [integral_cos, Real.sin_two_pi, Real.sin_zero, sub_zero]

theorem integral_cos_sq_zero_two_pi : ∫ φ in (0:ℝ)..(2 * π), Real.cos φ ^ 2 = π := by
  rw [integral_cos_sq, Real.sin_two_pi, Real.sin_zero, Real.cos_two_pi]
  ring

theorem integral_cos_cube_zero_two_pi : ∫ φ in (0:ℝ)..(2 * π), Real.cos φ ^ 3 = 0 := by
  have h := integral_cos_pow (a := 0) (b := 2 * π) (n := 1)
  simp only [pow_one, Real.sin_two_pi, Real.sin_zero, mul_zero, sub_zero, zero_div, zero_add,
    integral_cos_zero_two_pi] at h
  exact h

theorem integral_cos_fourth_zero_two_pi : ∫ φ in (0:ℝ)..(2 * π), Real.cos φ ^ 4 = 3 / 4 * π := by
  have h := integral_cos_pow (a := 0) (b := 2 * π) (n := 2)
  simp only [Real.sin_two_pi, Real.sin_zero, mul_zero, sub_zero, zero_div, zero_add,
    integral_cos_sq_zero_two_pi] at h
  rw [h]; norm_num

/-- `prop:centered-average` for the cubic model and one real coordinate: the period average of
`z*(ε cos φ) cos φ` is `(ε/2)(u₁ + (3/4) ε² u₃)`, i.e. `(2/ε)⟨z cos⟩ = u₁ + (3/4) ε² u₃`, with
`⟨cos²⟩ = 1/2` and `⟨cos⁴⟩ = 3/8` as in the proof. The change-of-variables form with the weight
`w(β)` is not formalised (see FINDINGS). -/
-- [2] prop:centered-average
theorem A_centered_average (z0 u1 u2 u3 ε : ℝ) :
    ∫ φ in (0:ℝ)..(2 * π),
        (z0 + (ε * Real.cos φ) * u1 + (ε * Real.cos φ) ^ 2 * u2 + (ε * Real.cos φ) ^ 3 * u3)
          * Real.cos φ
      = π * (ε * u1 + 3 / 4 * ε ^ 3 * u3) := by
  have hfun : (fun φ => (z0 + (ε * Real.cos φ) * u1 + (ε * Real.cos φ) ^ 2 * u2
      + (ε * Real.cos φ) ^ 3 * u3) * Real.cos φ)
      = fun φ => z0 * Real.cos φ + (ε * u1) * Real.cos φ ^ 2 + (ε ^ 2 * u2) * Real.cos φ ^ 3
        + (ε ^ 3 * u3) * Real.cos φ ^ 4 := by
    funext φ; ring
  rw [hfun]
  have i1 : IntervalIntegrable (fun φ => z0 * Real.cos φ) MeasureTheory.volume 0 (2 * π) :=
    (by fun_prop : Continuous fun φ => z0 * Real.cos φ).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun φ => (ε * u1) * Real.cos φ ^ 2) MeasureTheory.volume 0 (2 * π) :=
    (by fun_prop : Continuous fun φ => (ε * u1) * Real.cos φ ^ 2).intervalIntegrable _ _
  have i3 : IntervalIntegrable (fun φ => (ε ^ 2 * u2) * Real.cos φ ^ 3)
      MeasureTheory.volume 0 (2 * π) :=
    (by fun_prop : Continuous fun φ => (ε ^ 2 * u2) * Real.cos φ ^ 3).intervalIntegrable _ _
  have i4 : IntervalIntegrable (fun φ => (ε ^ 3 * u3) * Real.cos φ ^ 4)
      MeasureTheory.volume 0 (2 * π) :=
    (by fun_prop : Continuous fun φ => (ε ^ 3 * u3) * Real.cos φ ^ 4).intervalIntegrable _ _
  rw [integral_add (i1.add i2 |>.add i3) i4, integral_add (i1.add i2) i3, integral_add i1 i2,
    integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul,
    integral_cos_zero_two_pi, integral_cos_sq_zero_two_pi, integral_cos_cube_zero_two_pi,
    integral_cos_fourth_zero_two_pi]
  ring

/-- The normalised form `(2/ε) ⟨z(t) cos(ω_p t)⟩_T = u₁ + (3/4) ε² u₃` of `prop:centered-average`. -/
-- [2] prop:centered-average
theorem A_centered_average_normalised (z0 u1 u2 u3 : ℝ) {ε : ℝ} (hε : ε ≠ 0) :
    2 / ε * ((1 / (2 * π)) * ∫ φ in (0:ℝ)..(2 * π),
        (z0 + (ε * Real.cos φ) * u1 + (ε * Real.cos φ) ^ 2 * u2 + (ε * Real.cos φ) ^ 3 * u3)
          * Real.cos φ)
      = u1 + 3 / 4 * ε ^ 2 * u3 := by
  rw [A_centered_average]
  have : π ≠ 0 := Real.pi_ne_zero
  field_simp

/-! ### Complex nudges and non-holomorphicity (`prop:ab`, `prop:contour`) -/

/-- `prop:ab`: if the first variation `a β + b β̄` of a unit-modulus equilibrium is tangent to the
circle for every complex `β`, then `b = −(z°)² ā`, hence `|b| = |a|` and
`a + b = 2i z° Im(z̄° a)`. -/
-- [1] prop:ab
theorem A_ab (z0 a b : ℂ) (hz : ‖z0‖ = 1)
    (htan : ∀ β : ℂ, (conj z0 * (a * β + b * conj β)).re = 0) :
    b = -(z0 ^ 2) * conj a ∧ ‖b‖ = ‖a‖ ∧
      a + b = 2 * Complex.I * z0 * (((conj z0 * a).im : ℝ) : ℂ) := by
  have hz' : z0.re ^ 2 + z0.im ^ 2 = 1 := by
    have := Complex.sq_norm z0
    rw [hz, Complex.normSq_apply] at this
    nlinarith
  have h1 := htan 1
  have h2 := htan Complex.I
  simp only [mul_one, map_one, Complex.mul_re, Complex.add_re, Complex.add_im, Complex.conj_re,
    Complex.conj_im, Complex.mul_im, Complex.I_re, Complex.I_im, Complex.conj_I, Complex.neg_re,
    Complex.neg_im] at h1 h2
  have hb : b = -(z0 ^ 2) * conj a := by
    apply Complex.ext
    · simp only [Complex.neg_re, Complex.neg_im, Complex.mul_re, Complex.conj_re, Complex.conj_im,
        sq, Complex.mul_im]
      linear_combination z0.re * h1 - z0.im * h2 - b.re * hz'
    · simp only [Complex.neg_re, Complex.neg_im, Complex.mul_re, Complex.mul_im, Complex.conj_re,
        Complex.conj_im, sq]
      linear_combination z0.im * h1 + z0.re * h2 - b.im * hz'
  refine ⟨hb, ?_, ?_⟩
  · rw [hb, norm_mul, norm_neg, norm_pow, hz, Complex.norm_conj]; ring
  · rw [hb]
    apply Complex.ext
    · simp only [Complex.add_re, Complex.mul_re, Complex.mul_im, Complex.neg_re, Complex.neg_im,
        Complex.conj_re, Complex.conj_im, Complex.I_re, Complex.I_im, Complex.ofReal_re,
        Complex.ofReal_im, Complex.re_ofNat, Complex.im_ofNat, sq]
      linear_combination (-a.re) * hz'
    · simp only [Complex.add_im, Complex.mul_re, Complex.mul_im, Complex.neg_re, Complex.neg_im,
        Complex.conj_re, Complex.conj_im, Complex.I_re, Complex.I_im, Complex.ofReal_re,
        Complex.ofReal_im, Complex.re_ofNat, Complex.im_ofNat, sq]
      linear_combination (-a.im) * hz'

/-- `prop:contour`: Cauchy's formula applied to the linearised map `z° + a β + b β̄` on the
circle `|β| = r` returns `a` (the `b β̄` term integrates to zero at every radius). The
`O(|β|²)` remainder of `eq:linearized-map-app` is not modelled; its contribution is `O(r)`. -/
-- [2] prop:contour
theorem A_contour (z0 a b : ℂ) {r : ℝ} (hr : 0 < r) :
    (1 / (2 * π * Complex.I)) * (∮ β in C(0, r), (z0 + a * β + b * conj β) * β ^ (-2 : ℤ)) = a := by
  -- on the circle `conj β = r² / β`
  have hEq : Set.EqOn (fun β : ℂ => (z0 + a * β + b * conj β) * β ^ (-2 : ℤ))
      (fun β : ℂ => z0 * (β - 0) ^ (-2 : ℤ) + a * (β - 0) ^ (-1 : ℤ)
        + (b * (r : ℂ) ^ 2) * (β - 0) ^ (-3 : ℤ))
      (Metric.sphere (0 : ℂ) r) := by
    intro β hβ
    have hβn : ‖β‖ = r := by simpa using hβ
    have hβ0 : β ≠ 0 := by
      intro h; rw [h, norm_zero] at hβn; exact hr.ne hβn
    have hconj : conj β = (r : ℂ) ^ 2 / β := by
      rw [eq_div_iff hβ0, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq, hβn]
      push_cast; ring
    simp only [sub_zero, hconj]
    rw [zpow_neg, zpow_neg, zpow_neg, zpow_ofNat, zpow_ofNat, zpow_ofNat, pow_one]
    field_simp
  rw [circleIntegral.integral_congr hr.le hEq]
  have hz0 : (0 : ℂ) ∉ Metric.sphere (0 : ℂ) |r| := by
    rw [abs_of_pos hr]; simp; exact hr.ne
  have c2 : CircleIntegrable (fun β : ℂ => z0 * (β - 0) ^ (-2 : ℤ)) 0 r := by
    have := (circleIntegrable_sub_zpow_iff (c := 0) (w := 0) (R := r) (n := -2)).mpr
      (Or.inr (Or.inr hz0))
    exact this.const_mul z0
  have c1 : CircleIntegrable (fun β : ℂ => a * (β - 0) ^ (-1 : ℤ)) 0 r := by
    have := (circleIntegrable_sub_zpow_iff (c := 0) (w := 0) (R := r) (n := -1)).mpr
      (Or.inr (Or.inr hz0))
    exact this.const_mul a
  have c3 : CircleIntegrable (fun β : ℂ => (b * (r : ℂ) ^ 2) * (β - 0) ^ (-3 : ℤ)) 0 r := by
    have := (circleIntegrable_sub_zpow_iff (c := 0) (w := 0) (R := r) (n := -3)).mpr
      (Or.inr (Or.inr hz0))
    exact this.const_mul _
  have c12 : CircleIntegrable
      (fun β : ℂ => z0 * (β - 0) ^ (-2 : ℤ) + a * (β - 0) ^ (-1 : ℤ)) 0 r := c2.add c1
  have hinv : (∮ β in C(0, r), (β - 0) ^ (-1 : ℤ)) = 2 * π * Complex.I := by
    simp_rw [zpow_neg_one]
    exact circleIntegral.integral_sub_inv_of_mem_ball (by simpa using hr)
  rw [circleIntegral.integral_add c12 c3, circleIntegral.integral_add c2 c1,
    circleIntegral.integral_const_mul, circleIntegral.integral_const_mul,
    circleIntegral.integral_const_mul,
    circleIntegral.integral_sub_zpow_of_ne (n := -2) (by norm_num) 0 0 r,
    circleIntegral.integral_sub_zpow_of_ne (n := -3) (by norm_num) 0 0 r, hinv]
  have : (2 * (π : ℂ) * Complex.I) ≠ 0 := by
    simp [Real.pi_ne_zero, Complex.I_ne_zero]
  field_simp
  ring

/-- `prop:contour`, the `N`-point discretisation `(1/(N r)) Σₙ f(r e^{iφₙ}) e^{−iφₙ}` with
`φₙ = 2πn/N`: returns `a` for `N ≥ 3` (for `N = 2` the `b` term survives, since `e^{−2iφₙ} = 1`). -/
-- [2] prop:contour
theorem A_contour_discrete (z0 a b : ℂ) {r : ℝ} (hr : 0 < r) {N : ℕ} (hN : 3 ≤ N) :
    let ζ : ℂ := Complex.exp (2 * π * Complex.I / N)
    let ξ : ℂ := Complex.exp (-(2 * π * Complex.I / N))
    (1 / ((N : ℂ) * r)) * ∑ n ∈ Finset.range N,
        (z0 + a * ((r : ℂ) * ζ ^ n) + b * conj ((r : ℂ) * ζ ^ n)) * ξ ^ n = a := by
  intro ζ ξ
  have hN0 : (N : ℂ) ≠ 0 := by exact_mod_cast (show N ≠ 0 by omega)
  have hr0 : (r : ℂ) ≠ 0 := by exact_mod_cast hr.ne'
  have hζ : IsPrimitiveRoot ζ N := Complex.isPrimitiveRoot_exp N (by omega)
  have hξζ : ξ = ζ⁻¹ := by simp only [ζ, ξ]; rw [Complex.exp_neg]
  have hξ : IsPrimitiveRoot ξ N := by rw [hξζ]; exact hζ.inv
  have hζn : ‖ζ‖ = 1 := hζ.norm'_eq_one (by omega)
  have hconjζ : conj ζ = ξ := by
    rw [hξζ, Complex.inv_def, Complex.normSq_eq_norm_sq, hζn]; simp
  have hζξ : ζ * ξ = 1 := by
    rw [hξζ]; exact mul_inv_cancel₀ (hζ.ne_zero (by omega))
  have hξN : ξ ^ N = 1 := hξ.pow_eq_one
  -- `ξ^m ≠ 1` for `0 < m < N`, in particular for `m = 1, 2` when `N ≥ 3`
  have hξpow : ∀ m : ℕ, 0 < m → m < N → ξ ^ m ≠ 1 := by
    intro m hm hmN h
    have hd := (hξ.pow_eq_one_iff_dvd m).mp h
    have := Nat.le_of_dvd hm hd
    omega
  have hsum1 : ∑ n ∈ Finset.range N, ξ ^ n = 0 := by
    rw [geom_sum_eq (by simpa using hξpow 1 (by norm_num) (by omega)), hξN, sub_self, zero_div]
  have hsum2 : ∑ n ∈ Finset.range N, (ξ ^ 2) ^ n = 0 := by
    rw [geom_sum_eq (hξpow 2 (by norm_num) (by omega)), ← pow_mul, mul_comm, pow_mul, hξN,
      one_pow, sub_self, zero_div]
  have hterm : ∀ n ∈ Finset.range N,
      (z0 + a * ((r : ℂ) * ζ ^ n) + b * conj ((r : ℂ) * ζ ^ n)) * ξ ^ n
        = z0 * ξ ^ n + a * r + (b * r) * (ξ ^ 2) ^ n := by
    intro n _
    rw [map_mul, map_pow, hconjζ, Complex.conj_ofReal]
    have : ζ ^ n * ξ ^ n = 1 := by rw [← mul_pow, hζξ, one_pow]
    calc (z0 + a * ((r : ℂ) * ζ ^ n) + b * ((r : ℂ) * ξ ^ n)) * ξ ^ n
        = z0 * ξ ^ n + a * r * (ζ ^ n * ξ ^ n) + (b * r) * (ξ ^ n * ξ ^ n) := by ring
      _ = z0 * ξ ^ n + a * r + (b * r) * (ξ ^ 2) ^ n := by
          rw [this, mul_one, ← pow_mul, ← sq, ← pow_mul, mul_comm 2 n]
  rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum, hsum1, Finset.sum_const, Finset.card_range,
    show ∑ x ∈ Finset.range N, b * r * (ξ ^ 2) ^ x = b * r * ∑ x ∈ Finset.range N, (ξ ^ 2) ^ x from
      (Finset.mul_sum _ _ _).symm, hsum2]
  simp only [mul_zero, zero_add, add_zero, nsmul_eq_mul]
  field_simp

/-! ### The lock-in average (`eq:lockin-average-app`) -/

/-- `eq:lockin-average-app` for the second-order model
`H(t) = H° + ε H₁ cos(ω t) + ε² (R₀ + R₂ cos(2 ω t))`: over an integer number `n ≥ 1` of
probe periods the DC term and the second harmonic average to zero against `cos(ω t)` and the
average is `(ε/2) H₁`. (The `O(ε³)` tail is not modelled.) -/
-- [2] eq:lockin-average-app
theorem A_lockin_average (H0 H1 R0 R2 ε ω : ℝ) (hω : 0 < ω) {n : ℕ} (hn : 0 < n) :
    (1 / (2 * π * n / ω)) * ∫ t in (0:ℝ)..(2 * π * n / ω),
        (H0 + ε * H1 * Real.cos (ω * t) + ε ^ 2 * (R0 + R2 * Real.cos (2 * (ω * t))))
          * Real.cos (ω * t)
      = ε * H1 / 2 := by
  have hsub := integral_comp_mul_left
    (fun x => (H0 + ε * H1 * Real.cos x + ε ^ 2 * (R0 + R2 * Real.cos (2 * x))) * Real.cos x)
    (a := 0) (b := 2 * π * n / ω) hω.ne'
  rw [hsub, mul_zero, show ω * (2 * π * n / ω) = 2 * π * n by field_simp, smul_eq_mul]
  have hfun : (fun x => (H0 + ε * H1 * Real.cos x + ε ^ 2 * (R0 + R2 * Real.cos (2 * x)))
      * Real.cos x)
      = fun x => (H0 - ε ^ 2 * R2 + ε ^ 2 * R0) * Real.cos x + (ε * H1) * Real.cos x ^ 2
          + (2 * ε ^ 2 * R2) * Real.cos x ^ 3 := by
    funext x
    rw [Real.cos_two_mul]
    ring
  rw [hfun]
  have hb : (2 * π * n : ℝ) = ((2 * n : ℕ) : ℝ) * π := by push_cast; ring
  have hsin : Real.sin (2 * π * n) = 0 := by rw [hb]; exact Real.sin_nat_mul_pi _
  have i1 : IntervalIntegrable (fun x => (H0 - ε ^ 2 * R2 + ε ^ 2 * R0) * Real.cos x)
      MeasureTheory.volume 0 (2 * π * n) :=
    (by fun_prop : Continuous fun x => (H0 - ε ^ 2 * R2 + ε ^ 2 * R0) * Real.cos x)
      |>.intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun x => (ε * H1) * Real.cos x ^ 2)
      MeasureTheory.volume 0 (2 * π * n) :=
    (by fun_prop : Continuous fun x => (ε * H1) * Real.cos x ^ 2).intervalIntegrable _ _
  have i3 : IntervalIntegrable (fun x => (2 * ε ^ 2 * R2) * Real.cos x ^ 3)
      MeasureTheory.volume 0 (2 * π * n) :=
    (by fun_prop : Continuous fun x => (2 * ε ^ 2 * R2) * Real.cos x ^ 3).intervalIntegrable _ _
  have e1 : ∫ x in (0:ℝ)..(2 * π * n), Real.cos x = 0 := by
    rw [integral_cos, hsin, Real.sin_zero, sub_zero]
  have e2 : ∫ x in (0:ℝ)..(2 * π * n), Real.cos x ^ 2 = π * n := by
    rw [integral_cos_sq, hsin, Real.sin_zero]; ring
  have e3 : ∫ x in (0:ℝ)..(2 * π * n), Real.cos x ^ 3 = 0 := by
    have h := integral_cos_pow (a := 0) (b := 2 * π * n) (n := 1)
    simp only [pow_one, hsin, Real.sin_zero, mul_zero, sub_zero, zero_div, zero_add, e1] at h
    exact h
  rw [integral_add (i1.add i2) i3, integral_add i1 i2, integral_const_mul, integral_const_mul,
    integral_const_mul, e1, e2, e3]
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have : π ≠ 0 := Real.pi_ne_zero
  have hω' : ω ≠ 0 := hω.ne'
  field_simp
  ring

/-! ### The single-mode low-pass computation (`prop:regime`, `rem:tracking-status`) -/

/-- The in-phase part of `χ(0)/(1 + i ω/κ)` is `χ(0)/(1 + (ω/κ)²)` and the quadrature part is
`−χ(0)(ω/κ)/(1 + (ω/κ)²)`: the `O(ω_p/κ)` lag is entirely in quadrature (`prop:regime`'s proof,
and the paragraph "Adiabaticity (H4)"). -/
-- [1] prop:regime
theorem A_single_mode (χ0 x : ℝ) :
    ((χ0 : ℂ) / (1 + (x : ℂ) * Complex.I)).re = χ0 / (1 + x ^ 2) ∧
    ((χ0 : ℂ) / (1 + (x : ℂ) * Complex.I)).im = -(χ0 * x) / (1 + x ^ 2) := by
  have h2 : (1 + x ^ 2 : ℝ) ≠ 0 := by positivity
  constructor
  · rw [Complex.div_re]
    simp [Complex.normSq_apply]
    ring_nf
  · rw [Complex.div_im]
    simp [Complex.normSq_apply]
    ring_nf

end Liep
