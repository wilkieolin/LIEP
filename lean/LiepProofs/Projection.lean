import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.InnerProductSpace.ProdL2
import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# LIEP-LEAN — the unit projection u(g) = g/|g|

Statements of Supplementary Note B (`lem:B-unit`, `prop:B-scale`; `prop:B-soft` was cut from the
note on 2026-12-01 and is marked so), and the equivariance of the projection used by Proof A (`rem:soft`,
`prop:frame`, the remark "Scale of the drive").

Every declaration is tagged `-- [status] tex-label` for the checker: status 1 = proved as
written, 2 = proved under an added or changed hypothesis (stated in the docstring), 3 = not
formalised (statement kept, proof is `sorry`).
-/

namespace Liep

open Complex

/-! ### The projection on a real inner product space

Lemma B.1 is proved once for any real inner product space `E`; the complex-scalar form of the
paper is the case `E = ℂ`, and the soft projection of §B.8 is the case `E = ℂ × ℝ`
(with the Euclidean norm), which is how `prop:B-soft`'s Lipschitz constant falls out of
Lemma B.1 without a derivative computation. -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The unit projection `g ↦ g/‖g‖` (with `0 ↦ 0`). -/
noncomputable def unitProj (g : E) : E := (‖g‖⁻¹ : ℝ) • g

theorem unitProj_norm {g : E} (h : g ≠ 0) : ‖unitProj g‖ = 1 := by
  rw [unitProj, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.mpr h)]

theorem unitProj_norm_le (g : E) : ‖unitProj g‖ ≤ 1 := by
  by_cases h : g = 0
  · simp [unitProj, h]
  · exact (unitProj_norm h).le

/-- `lem:B-unit`, the sharp increment bound `|u(a) − u(b)| (|a| + |b|) ≤ 2 |a − b|`, in any real
inner product space. The proof is the law-of-cosines computation of the paper written with inner
products: with `r = ‖a‖`, `s = ‖b‖`, `p = ⟪a,b⟫`, the difference of the two sides squared is
`2 (r s + p) (r − s)²`. -/
-- [1] lem:B-unit
theorem B_unit_general (a b : E) (ha : a ≠ 0) (hb : b ≠ 0) :
    ‖unitProj a - unitProj b‖ * (‖a‖ + ‖b‖) ≤ 2 * ‖a - b‖ := by
  have hra : 0 < ‖a‖ := norm_pos_iff.mpr ha
  have hrb : 0 < ‖b‖ := norm_pos_iff.mpr hb
  have hpb : |inner ℝ a b| ≤ ‖a‖ * ‖b‖ := abs_real_inner_le_norm a b
  have h1 : ‖unitProj a - unitProj b‖ ^ 2 = 2 - 2 * inner ℝ a b / (‖a‖ * ‖b‖) := by
    rw [norm_sub_sq_real, unitProj_norm ha, unitProj_norm hb]
    simp only [unitProj, real_inner_smul_left, real_inner_smul_right]
    field_simp
    ring
  have h2 : ‖a - b‖ ^ 2 = ‖a‖ ^ 2 - 2 * inner ℝ a b + ‖b‖ ^ 2 := norm_sub_sq_real a b
  have hrs : 0 < ‖a‖ * ‖b‖ := mul_pos hra hrb
  have hp' : 0 ≤ ‖a‖ * ‖b‖ + inner ℝ a b := by linarith [neg_abs_le (inner ℝ a b)]
  have h3 : (‖unitProj a - unitProj b‖ * (‖a‖ + ‖b‖)) ^ 2 ≤ (2 * ‖a - b‖) ^ 2 := by
    rw [mul_pow, h1, mul_pow, h2]
    rw [show (2 - 2 * inner ℝ a b / (‖a‖ * ‖b‖)) = (2 * (‖a‖ * ‖b‖) - 2 * inner ℝ a b) / (‖a‖ * ‖b‖) by
      field_simp]
    rw [div_mul_eq_mul_div, div_le_iff₀ hrs]
    nlinarith [mul_nonneg hp' (sq_nonneg (‖a‖ - ‖b‖))]
  exact le_of_pow_le_pow_left₀ two_ne_zero (by positivity) h3

/-- Equality case recorded in `lem:B-unit` ("with equality whenever |a| = |b|"). -/
-- [1] lem:B-unit
theorem B_unit_general_eq (a b : E) (ha : a ≠ 0) (hb : b ≠ 0) (hab : ‖a‖ = ‖b‖) :
    ‖unitProj a - unitProj b‖ * (‖a‖ + ‖b‖) = 2 * ‖a - b‖ := by
  have hra : 0 < ‖a‖ := norm_pos_iff.mpr ha
  have h1 : ‖unitProj a - unitProj b‖ ^ 2 = 2 - 2 * inner ℝ a b / (‖a‖ * ‖b‖) := by
    rw [norm_sub_sq_real, unitProj_norm ha, unitProj_norm hb]
    simp only [unitProj, real_inner_smul_left, real_inner_smul_right]
    field_simp
    ring
  have h2 : ‖a - b‖ ^ 2 = ‖a‖ ^ 2 - 2 * inner ℝ a b + ‖b‖ ^ 2 := norm_sub_sq_real a b
  have h3 : (‖unitProj a - unitProj b‖ * (‖a‖ + ‖b‖)) ^ 2 = (2 * ‖a - b‖) ^ 2 := by
    rw [mul_pow, h1, mul_pow, h2, ← hab]
    field_simp
    ring
  exact (pow_left_inj₀ (by positivity) (by positivity) two_ne_zero).mp h3

/-- The second claim of `lem:B-unit`: drives bounded below by `μ` give the `1/μ` bound. -/
-- [1] lem:B-unit
theorem B_unit_general_mu (a b : E) {μ : ℝ} (hμ : 0 < μ) (ha : μ ≤ ‖a‖) (hb : μ ≤ ‖b‖) :
    ‖unitProj a - unitProj b‖ ≤ ‖a - b‖ / μ := by
  have ha0 : a ≠ 0 := norm_pos_iff.mp (hμ.trans_le ha)
  have hb0 : b ≠ 0 := norm_pos_iff.mp (hμ.trans_le hb)
  have h := B_unit_general a b ha0 hb0
  rw [le_div_iff₀ hμ]
  nlinarith [norm_nonneg (unitProj a - unitProj b)]

/-- The third claim of `lem:B-unit`: the unconditional bound by the diameter of the unit circle. -/
-- [1] lem:B-unit
theorem B_unit_general_two (a b : E) : ‖unitProj a - unitProj b‖ ≤ 2 := by
  calc ‖unitProj a - unitProj b‖ ≤ ‖unitProj a‖ + ‖unitProj b‖ := norm_sub_le _ _
    _ ≤ 1 + 1 := add_le_add (unitProj_norm_le a) (unitProj_norm_le b)
    _ = 2 := by norm_num

/-! ### The complex-scalar projection of the paper -/

/-- `u(g) = g/|g|` on `ℂ`, the entrywise map of the paper (`u(0) = 0` by convention here;
`rem:soft` discusses the discontinuity). -/
noncomputable def uproj (g : ℂ) : ℂ := g / (‖g‖ : ℂ)

theorem uproj_eq_unitProj (g : ℂ) : uproj g = unitProj g := by
  simp [uproj, unitProj, Complex.real_smul, div_eq_inv_mul]

theorem uproj_norm {g : ℂ} (h : g ≠ 0) : ‖uproj g‖ = 1 := by
  rw [uproj_eq_unitProj]; exact unitProj_norm h

theorem uproj_norm_le (g : ℂ) : ‖uproj g‖ ≤ 1 := by
  rw [uproj_eq_unitProj]; exact unitProj_norm_le g

@[simp] theorem uproj_zero : uproj 0 = 0 := by simp [uproj]

/-- `u(c g) = u(g)` for `c > 0`: the remark "Scale of the drive" (Proof A) and the first line of
`prop:B-scale`'s proof. -/
-- [1] prop:B-scale
theorem uproj_mul_pos {c : ℝ} (hc : 0 < c) (g : ℂ) : uproj ((c : ℂ) * g) = uproj g := by
  unfold uproj
  rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hc.le, Complex.ofReal_mul,
    mul_div_mul_left _ _ (by exact_mod_cast hc.ne')]

/-- Equivariance under a unit-modulus rotation, `u(w g) = w u(g)` for `|w| = 1` (`rem:soft`,
and the step "the projector is equivariant" of `prop:frame`). -/
-- [1] prop:frame
theorem uproj_rot {w : ℂ} (hw : ‖w‖ = 1) (g : ℂ) : uproj (w * g) = w * uproj g := by
  unfold uproj
  rw [norm_mul, hw, one_mul, mul_div_assoc]

/-- A fixed point of the projection is a unit vector that is a positive multiple of its drive
(the reading of `eq:fixed-point-app`). -/
-- [1] prop:fixed-points
theorem uproj_aligned {D : ℂ} (hD : D ≠ 0) :
    ‖uproj D‖ = 1 ∧ D = (‖D‖ : ℂ) * uproj D ∧ 0 < ‖D‖ := by
  refine ⟨uproj_norm hD, ?_, norm_pos_iff.mpr hD⟩
  unfold uproj
  have : (‖D‖ : ℂ) ≠ 0 := by exact_mod_cast (norm_ne_zero_iff.mpr hD)
  field_simp

/-- `lem:B-unit` for the scalar map `u` on `ℂ`, in the form stated in the paper. -/
-- [1] lem:B-unit
theorem B_unit (a b : ℂ) (ha : a ≠ 0) (hb : b ≠ 0) :
    ‖uproj a - uproj b‖ ≤ 2 * ‖a - b‖ / (‖a‖ + ‖b‖) := by
  rw [le_div_iff₀ (by positivity), uproj_eq_unitProj, uproj_eq_unitProj]
  exact B_unit_general a b ha hb

-- [1] lem:B-unit
theorem B_unit_mu (a b : ℂ) {μ : ℝ} (hμ : 0 < μ) (ha : μ ≤ ‖a‖) (hb : μ ≤ ‖b‖) :
    ‖uproj a - uproj b‖ ≤ ‖a - b‖ / μ := by
  rw [uproj_eq_unitProj, uproj_eq_unitProj]; exact B_unit_general_mu a b hμ ha hb

-- [1] lem:B-unit
theorem B_unit_two (a b : ℂ) : ‖uproj a - uproj b‖ ≤ 2 := by
  rw [uproj_eq_unitProj, uproj_eq_unitProj]; exact B_unit_general_two a b

/-- `eq:B-vec`: the entrywise bound summed over a finite index set, in the Euclidean norm
squared `Σ |·|²` (the paper's `‖·‖₂²`). -/
-- [1] lem:B-unit
theorem B_unit_vec {ι : Type*} [Fintype ι] (a b : ι → ℂ) {μ : ℝ} (hμ : 0 < μ)
    (ha : ∀ i, μ ≤ ‖a i‖) (hb : ∀ i, μ ≤ ‖b i‖) :
    ∑ i, ‖uproj (a i) - uproj (b i)‖ ^ 2 ≤ (∑ i, ‖a i - b i‖ ^ 2) / μ ^ 2 := by
  rw [Finset.sum_div]
  apply Finset.sum_le_sum
  intro i _
  rw [← div_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (B_unit_mu (a i) (b i) hμ (ha i) (hb i)) 2

/-- `eq:B-vec`, the second alternative `‖u(a) − u(b)‖₂ ≤ 2√d` (squared: `4 d`). -/
-- [1] lem:B-unit
theorem B_unit_vec_two {ι : Type*} [Fintype ι] (a b : ι → ℂ) :
    ∑ i, ‖uproj (a i) - uproj (b i)‖ ^ 2 ≤ 4 * Fintype.card ι := by
  calc ∑ i, ‖uproj (a i) - uproj (b i)‖ ^ 2 ≤ ∑ _i : ι, (2 : ℝ) ^ 2 := by
        apply Finset.sum_le_sum
        intro i _
        exact pow_le_pow_left₀ (norm_nonneg _) (B_unit_two (a i) (b i)) 2
    _ = 4 * Fintype.card ι := by simp; ring

/-! ### Scale invariance (`prop:B-scale`) -/

/-- The feedforward recursion `z_{ℓ+1} = u(f_ℓ(z_ℓ))` entrywise from a clamped input. `f_ℓ` is the
affine map `z ↦ W_ℓ z + b_ℓ` of the paper, but nothing below needs linearity. -/
noncomputable def ffState {α : Type*} (f : ℕ → (α → ℂ) → (α → ℂ)) (x : α → ℂ) : ℕ → (α → ℂ)
  | 0 => x
  | ℓ + 1 => fun i => uproj (f ℓ (ffState f x ℓ) i)

/-- `prop:B-scale` (i): rescaling every layer's `(W_ℓ, b_ℓ)` by `c_ℓ > 0` leaves the
feedforward state unchanged. -/
-- [1] prop:B-scale
theorem B_scale_ff {α : Type*} (f : ℕ → (α → ℂ) → (α → ℂ)) (c : ℕ → ℝ) (hc : ∀ ℓ, 0 < c ℓ)
    (x : α → ℂ) :
    ffState (fun ℓ z i => ((c ℓ : ℝ) : ℂ) * f ℓ z i) x = ffState f x := by
  funext ℓ
  induction ℓ with
  | zero => rfl
  | succ ℓ ih =>
    funext i
    simp only [ffState, ih]
    exact uproj_mul_pos (hc ℓ) _

/-- `prop:B-scale` (ii), `eq:B-ratio`: the settle drive `c_ℓ (W_ℓ z_{ℓ-1} + b_ℓ) + c_{ℓ+1} W_{ℓ+1}ᵀ z_{ℓ+1}`
projects to the same state as `(W_ℓ z_{ℓ-1} + b_ℓ) + (c_{ℓ+1}/c_ℓ) W_{ℓ+1}ᵀ z_{ℓ+1}`, so the
operator depends on the `c` only through the ratios, and not at all when they agree. -/
-- [1] prop:B-scale
theorem B_scale_settle {c c' : ℝ} (hc : 0 < c) (_hc' : 0 < c') (x y : ℂ) :
    uproj ((c : ℂ) * x + (c' : ℂ) * y) = uproj (x + ((c' / c : ℝ) : ℂ) * y) := by
  have : (c : ℂ) * x + (c' : ℂ) * y = (c : ℂ) * (x + ((c' / c : ℝ) : ℂ) * y) := by
    have hc0 : (c : ℂ) ≠ 0 := by exact_mod_cast hc.ne'
    push_cast
    field_simp
  rw [this, uproj_mul_pos hc]

-- [1] prop:B-scale
theorem B_scale_settle_eq {c : ℝ} (hc : 0 < c) (x y : ℂ) :
    uproj ((c : ℂ) * x + (c : ℂ) * y) = uproj (x + y) := by
  rw [← mul_add, uproj_mul_pos hc]

/-! ### The soft projection (`prop:B-soft`, `rem:soft`) -/

/-- `u_ε(g) = g / √(|g|² + ε²)` (`eq:soft-project-app`, `eq:B-softproj`). -/
noncomputable def usoft (ε : ℝ) (g : ℂ) : ℂ := g / ((Real.sqrt (‖g‖ ^ 2 + ε ^ 2) : ℝ) : ℂ)

/-- `prop:B-soft`: `u_ε` maps into the open unit polydisc. -/
-- [cut 2026-12-01] prop:B-soft (still cited from Proof A, rem:soft)
theorem usoft_norm_lt {ε : ℝ} (hε : 0 < ε) (g : ℂ) : ‖usoft ε g‖ < 1 := by
  unfold usoft
  have hpos : 0 < Real.sqrt (‖g‖ ^ 2 + ε ^ 2) := Real.sqrt_pos.mpr (by positivity)
  rw [norm_div, Complex.norm_real, Real.norm_of_nonneg hpos.le, div_lt_one hpos]
  calc ‖g‖ = Real.sqrt (‖g‖ ^ 2) := (Real.sqrt_sq (norm_nonneg g)).symm
    _ < Real.sqrt (‖g‖ ^ 2 + ε ^ 2) := Real.sqrt_lt_sqrt (by positivity) (by nlinarith)

/-- `rem:soft`: `u_ε(0) = 0`, continuously. -/
-- [1] rem:soft
theorem usoft_zero (ε : ℝ) : usoft ε 0 = 0 := by simp [usoft]

/-- `rem:soft`: `u_ε` is equivariant under rotations. -/
-- [1] rem:soft
theorem usoft_rot (ε : ℝ) {w : ℂ} (hw : ‖w‖ = 1) (g : ℂ) : usoft ε (w * g) = w * usoft ε g := by
  unfold usoft
  rw [norm_mul, hw, one_mul, mul_div_assoc]

/-- `u_ε(g)` is the first component of the unit projection of `(g, ε)` in `ℂ × ℝ` with the
Euclidean norm. This is the device by which `prop:B-soft`'s Lipschitz bound follows from
Lemma B.1. -/
theorem usoft_eq_unitProj_fst (ε : ℝ) (g : ℂ) :
    usoft ε g = (WithLp.ofLp (unitProj (WithLp.toLp 2 (g, ε) : WithLp 2 (ℂ × ℝ)))).1 := by
  have hn : ‖(WithLp.toLp 2 (g, ε) : WithLp 2 (ℂ × ℝ))‖ = Real.sqrt (‖g‖ ^ 2 + ε ^ 2) := by
    rw [WithLp.prod_norm_eq_of_L2]
    simp [Real.norm_eq_abs, sq_abs]
  simp only [unitProj, hn, usoft]
  simp [Complex.real_smul, div_eq_inv_mul]

/-- `prop:B-soft`: `u_ε` is globally `1/ε`-Lipschitz. Proof: Lemma B.1 in `ℂ × ℝ` applied to
`(a, ε)` and `(b, ε)`, whose norms are at least `ε` and whose difference has norm `|a − b|`. -/
-- [cut 2026-12-01] prop:B-soft
theorem usoft_lipschitz {ε : ℝ} (hε : 0 < ε) (a b : ℂ) :
    ‖usoft ε a - usoft ε b‖ ≤ ‖a - b‖ / ε := by
  set A : WithLp 2 (ℂ × ℝ) := WithLp.toLp 2 (a, ε)
  set B : WithLp 2 (ℂ × ℝ) := WithLp.toLp 2 (b, ε)
  have hA : ε ≤ ‖A‖ := by
    rw [WithLp.prod_norm_eq_of_L2]
    simp only [A]
    calc ε = Real.sqrt (ε ^ 2) := (Real.sqrt_sq hε.le).symm
      _ ≤ Real.sqrt (‖a‖ ^ 2 + ‖ε‖ ^ 2) := by
        apply Real.sqrt_le_sqrt
        simp [Real.norm_eq_abs, sq_abs]
  have hB : ε ≤ ‖B‖ := by
    rw [WithLp.prod_norm_eq_of_L2]
    simp only [B]
    calc ε = Real.sqrt (ε ^ 2) := (Real.sqrt_sq hε.le).symm
      _ ≤ Real.sqrt (‖b‖ ^ 2 + ‖ε‖ ^ 2) := by
        apply Real.sqrt_le_sqrt
        simp [Real.norm_eq_abs, sq_abs]
  have hAB : ‖A - B‖ = ‖a - b‖ := by
    rw [WithLp.prod_norm_eq_of_L2]
    simp [A, B, Real.sqrt_sq (norm_nonneg _)]
  have hgen := B_unit_general_mu A B hε hA hB
  rw [hAB] at hgen
  -- the first component of a vector in `ℂ × ℝ` (Euclidean) is bounded by its norm
  have hfst : ∀ x : WithLp 2 (ℂ × ℝ), ‖(WithLp.ofLp x).1‖ ≤ ‖x‖ := by
    intro x
    have h := WithLp.prod_norm_sq_eq_of_L2 x
    have : ‖(WithLp.ofLp x).1‖ ^ 2 ≤ ‖x‖ ^ 2 := by
      rw [h]; change ‖(WithLp.ofLp x).1‖ ^ 2 ≤ ‖(WithLp.ofLp x).1‖ ^ 2 + ‖(WithLp.ofLp x).2‖ ^ 2
      nlinarith [sq_nonneg ‖(WithLp.ofLp x).2‖]
    exact le_of_pow_le_pow_left₀ two_ne_zero (norm_nonneg _) this
  rw [usoft_eq_unitProj_fst, usoft_eq_unitProj_fst]
  calc ‖(WithLp.ofLp (unitProj A)).1 - (WithLp.ofLp (unitProj B)).1‖
      = ‖(WithLp.ofLp (unitProj A - unitProj B)).1‖ := by simp
    _ ≤ ‖unitProj A - unitProj B‖ := hfst _
    _ ≤ ‖a - b‖ / ε := hgen

/-- `prop:B-soft`, sharpness: `|u_ε(b) − u_ε(0)| / |b| = 1/φ(b)`, and `1/φ(b) → 1/ε` as `b → 0`. -/
-- [cut 2026-12-01] prop:B-soft
theorem usoft_sharp {ε : ℝ} (hε : 0 < ε) {b : ℂ} (hb : b ≠ 0) :
    ‖usoft ε b - usoft ε 0‖ / ‖b‖ = 1 / Real.sqrt (‖b‖ ^ 2 + ε ^ 2) := by
  rw [usoft_zero, sub_zero, usoft, norm_div, Complex.norm_real,
    Real.norm_of_nonneg (Real.sqrt_nonneg _)]
  have : ‖b‖ ≠ 0 := norm_ne_zero_iff.mpr hb
  field_simp

-- [cut 2026-12-01] prop:B-soft
theorem usoft_sharp_limit {ε : ℝ} (hε : 0 < ε) :
    Filter.Tendsto (fun b : ℂ => 1 / Real.sqrt (‖b‖ ^ 2 + ε ^ 2)) (nhds 0) (nhds (1 / ε)) := by
  have h : Continuous (fun b : ℂ => 1 / Real.sqrt (‖b‖ ^ 2 + ε ^ 2)) := by
    apply Continuous.div continuous_const
    · exact (Real.continuous_sqrt.comp ((continuous_norm.pow 2).add continuous_const))
    · intro b
      exact (Real.sqrt_pos.mpr (by positivity)).ne'
  have := h.tendsto 0
  simpa [Real.sqrt_sq hε.le] using this

end Liep
