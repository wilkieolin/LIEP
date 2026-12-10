import LiepProofs.Projection
import Mathlib.Analysis.Normed.Operator.Basic
import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

/-!
# LIEP-LEAN — backprop-to-EP conversion (Supplementary Note B; revised 2026-12-01, see the end of the file)

Kept: `thm:B-perturbation` (two layers, with `eq:B-loopgain`), `lem:B-margin-shift`, `prop:B-acc-exact`, `prop:B-atten`.
Marked `[cut 2026-12-01]`: statements of results removed from the note (their proofs still build).
-/

namespace Liep

open Complex ComplexConjugate

/-! ### Contraction of the settle operator (`lem:B-contraction`) -/

/-- `eq:B-argdiff`, the drive step: for drives `g = W z₀ + Wᵀ z₂ + b` built from bounded linear
maps, `‖g(z) − g(z')‖ ≤ ‖W‖ ‖z₀ − z₀'‖ + ‖Wᵀ‖ ‖z₂ − z₂'‖`; the bias cancels. -/
-- [1] thm:B-perturbation
theorem B_drive_diff {V₀ V₁ V₂ : Type*} [NormedAddCommGroup V₀] [NormedSpace ℝ V₀]
    [NormedAddCommGroup V₁] [NormedSpace ℝ V₁] [NormedAddCommGroup V₂] [NormedSpace ℝ V₂]
    (W : V₀ →L[ℝ] V₁) (Wt : V₂ →L[ℝ] V₁) (b : V₁) (z₀ z₀' : V₀) (z₂ z₂' : V₂) :
    ‖(W z₀ + Wt z₂ + b) - (W z₀' + Wt z₂' + b)‖ ≤ ‖W‖ * ‖z₀ - z₀'‖ + ‖Wt‖ * ‖z₂ - z₂'‖ := by
  have : (W z₀ + Wt z₂ + b) - (W z₀' + Wt z₂' + b) = W (z₀ - z₀') + Wt (z₂ - z₂') := by
    simp [map_sub]; abel
  rw [this]
  calc ‖W (z₀ - z₀') + Wt (z₂ - z₂')‖ ≤ ‖W (z₀ - z₀')‖ + ‖Wt (z₂ - z₂')‖ := norm_add_le _ _
    _ ≤ ‖W‖ * ‖z₀ - z₀'‖ + ‖Wt‖ * ‖z₂ - z₂'‖ :=
        add_le_add (W.le_opNorm _) (Wt.le_opNorm _)

/-- The "survives squaring and summation" step of `lem:B-contraction`: if `0 ≤ f ≤ g`
componentwise then `Σ f² ≤ Σ g²`. -/
-- [cut 2026-12-01] lem:B-contraction
theorem B_sum_sq_mono {ι : Type*} [Fintype ι] (f g : ι → ℝ) (hf : ∀ i, 0 ≤ f i)
    (hfg : ∀ i, f i ≤ g i) : ∑ i, f i ^ 2 ≤ ∑ i, g i ^ 2 :=
  Finset.sum_le_sum fun i _ => pow_le_pow_left₀ (hf i) (hfg i) 2

/-- `lem:B-contraction`, the Banach step: a `κ_F`-contraction on a complete, nonempty,
`F`-invariant set has a unique fixed point and the iterates converge geometrically. The set
`𝒟_μ` of the paper is a closed subset of a compact product of tori, hence complete; here it is
any complete metric space. -/
-- [cut 2026-12-01] lem:B-contraction
theorem B_contraction_banach {X : Type*} [MetricSpace X] [CompleteSpace X] [Nonempty X]
    (F : X → X) (κ : NNReal) (hκ : κ < 1) (hF : LipschitzWith κ F) :
    ∃ zs, F zs = zs ∧ (∀ z, F z = z → z = zs) ∧
      ∀ z n, dist (F^[n] z) zs ≤ (κ : ℝ) ^ n * dist z zs := by
  have hc : ContractingWith κ F := ⟨hκ, hF⟩
  refine ⟨hc.fixedPoint F, hc.fixedPoint_isFixedPt, fun z hz => hc.fixedPoint_unique hz, ?_⟩
  intro z n
  have hfix : F^[n] (hc.fixedPoint F) = hc.fixedPoint F :=
    Function.IsFixedPt.iterate hc.fixedPoint_isFixedPt n
  calc dist (F^[n] z) (hc.fixedPoint F) = dist (F^[n] z) (F^[n] (hc.fixedPoint F)) := by rw [hfix]
    _ ≤ (κ : ℝ) ^ n * dist z (hc.fixedPoint F) := by
        have := (hF.iterate n).dist_le_mul z (hc.fixedPoint F)
        simpa using this

/-- `rem:B-depth`: `ρ(A) = 2 cos(π/(L+1))` takes the values `1`, `√2`, `√3` at `L = 2, 3, 5`. -/
-- [cut 2026-12-01] rem:B-depth
theorem B_depth_values :
    2 * Real.cos (Real.pi / 3) = 1 ∧ 2 * Real.cos (Real.pi / 4) = Real.sqrt 2 ∧
      2 * Real.cos (Real.pi / 6) = Real.sqrt 3 := by
  refine ⟨?_, ?_, ?_⟩
  · rw [Real.cos_pi_div_three]; norm_num
  · rw [Real.cos_pi_div_four]; ring
  · rw [Real.cos_pi_div_six]; ring

/-- `eq:B-chain` (partial): `2 cos x` is an eigenvalue of the chain matrix, with eigenvector
`v_j = sin(j x)`, `x = π/(L+1)`: the recurrence `sin((j−1)x) + sin((j+1)x) = 2 cos x · sin(j x)`
holds for every `j`, and the boundary values `sin(0) = sin((L+1)x) = 0` close it at the ends.
That `2 cos(π/(L+1))` is the *largest* eigenvalue is not formalised. -/
-- [cut 2026-12-01] eq:B-chain
theorem B_chain_eigen (L : ℕ) (j : ℕ) :
    let x := Real.pi / (L + 1)
    Real.sin (((j : ℝ) - 1) * x) + Real.sin (((j : ℝ) + 1) * x) = 2 * Real.cos x * Real.sin (j * x)
      ∧ Real.sin (0 * x) = 0 ∧ Real.sin (((L : ℝ) + 1) * x) = 0 := by
  intro x
  refine ⟨?_, by simp, ?_⟩
  · rw [sub_mul, add_mul, one_mul, Real.sin_sub, Real.sin_add]; ring
  · simp only [x]
    rw [mul_div_cancel₀ _ (by positivity : ((L : ℝ) + 1) ≠ 0)]
    exact Real.sin_pi

/-! ### The perturbation bound (`thm:B-perturbation`) -/

/-- `eq:B-argdiff`/`eq:B-recursion`, the analytic step at one layer: with drives bounded below
by `μ`, `e_ℓ² = Σ|u(g*) − u(gff)|² ≤ ‖g* − gff‖²/μ²` and
`‖g* − gff‖ ≤ ρ_ℓ e_{ℓ−1} + ρ_{ℓ+1} e_{ℓ+1} + ‖W_{ℓ+1}ᵀ zff_{ℓ+1}‖`, the bias cancelling.
Stated for one layer with explicit Euclidean sums (the first inequality; the second is
`B_drive_diff`); the two-layer assembly is `B_perturbation_two`. -/
-- [1] thm:B-perturbation
theorem B_recursion_step {ι : Type*} [Fintype ι] (gs gff : ι → ℂ) {μ : ℝ} (hμ : 0 < μ)
    (hgs : ∀ i, μ ≤ ‖gs i‖) (hgff : ∀ i, μ ≤ ‖gff i‖) :
    ∑ i, ‖uproj (gs i) - uproj (gff i)‖ ^ 2 ≤ (∑ i, ‖gs i - gff i‖ ^ 2) / μ ^ 2 :=
  B_unit_vec gs gff hμ hgs hgff

/-- The linear-algebra step of `thm:B-perturbation`: if `(I − G) e ≤ s` componentwise and
`N ≥ 0` is a left inverse of `I − G` (which the Neumann series provides when `ρ(G) < 1`), then
`e ≤ N s`. The existence of the entrywise-nonnegative inverse is taken as a hypothesis. -/
-- [cut 2026-12-01] thm:B-perturbation (general depth; the note states two layers)
theorem B_perturbation_linear {L : ℕ} (G N : Matrix (Fin L) (Fin L) ℝ) (e s : Fin L → ℝ)
    (hN : ∀ i j, 0 ≤ N i j) (hinv : N * (1 - G) = 1)
    (hrec : ∀ i, ((1 - G).mulVec e) i ≤ s i) :
    ∀ i, e i ≤ (N.mulVec s) i := by
  intro i
  have h1 : e = N.mulVec ((1 - G).mulVec e) := by
    rw [Matrix.mulVec_mulVec, hinv, Matrix.one_mulVec]
  have h2 : (N.mulVec ((1 - G).mulVec e)) i ≤ (N.mulVec s) i := by
    simp only [Matrix.mulVec, dotProduct]
    exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hrec j) (hN i j)
  calc e i = (N.mulVec ((1 - G).mulVec e)) i := by rw [← h1]
    _ ≤ (N.mulVec s) i := h2

/-- `thm:B-perturbation` at `L = 2`, fully explicit: with `G = [[0, g₁₂],[g₂₁, 0]]` and
`g₁₂ g₂₁ < 1`, the recursion `e₁ ≤ g₁₂ e₂ + s₁`, `e₂ ≤ g₂₁ e₁ + s₂` gives
`e₁ ≤ (s₁ + g₁₂ s₂)/(1 − g₁₂ g₂₁)` and `e₂ ≤ (g₂₁ s₁ + s₂)/(1 − g₁₂ g₂₁)`, which is `(I−G)⁻¹ s`. -/
-- [1] thm:B-perturbation
theorem B_perturbation_two {g12 g21 e1 e2 s1 s2 : ℝ} (hg12 : 0 ≤ g12) (hg21 : 0 ≤ g21)
    (hρ : g12 * g21 < 1) (_he1 : 0 ≤ e1) (_he2 : 0 ≤ e2)
    (h1 : e1 ≤ g12 * e2 + s1) (h2 : e2 ≤ g21 * e1 + s2) :
    e1 ≤ (s1 + g12 * s2) / (1 - g12 * g21) ∧ e2 ≤ (g21 * s1 + s2) / (1 - g12 * g21) := by
  have hpos : 0 < 1 - g12 * g21 := by linarith
  constructor
  · rw [le_div_iff₀ hpos]; nlinarith [mul_le_mul_of_nonneg_left h2 hg12]
  · rw [le_div_iff₀ hpos]; nlinarith [mul_le_mul_of_nonneg_left h1 hg21]

/-- `eq:B-loopgain`: the characteristic polynomial of `G = [[0, a],[b, 0]]` is `X² − ab`, so its
eigenvalues are `±√(ab)` and `ρ(G) = √(ab)`; with `a = ρ₂/μ₁`, `b = ρ₂/μ₂` this is
`ρ₂/√(μ₁ μ₂)`. -/
-- [1] eq:B-loopgain
theorem B_loopgain_charpoly (a b : ℝ) :
    (!![0, a; b, 0] : Matrix (Fin 2) (Fin 2) ℝ).charpoly
      = Polynomial.X ^ 2 - Polynomial.C (a * b) := by
  rw [Matrix.charpoly_fin_two]
  simp [Matrix.trace_fin_two, Matrix.det_fin_two, Polynomial.C_mul]
  ring

-- [1] eq:B-loopgain
theorem B_loopgain_eigen (a b lam : ℝ) (v : Fin 2 → ℝ) (hv : v ≠ 0)
    (h : (!![0, a; b, 0] : Matrix (Fin 2) (Fin 2) ℝ).mulVec v = lam • v) : lam ^ 2 = a * b := by
  have h0 := congrFun h 0
  have h1 := congrFun h 1
  simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two] at h0 h1
  by_cases hv0 : v 0 = 0
  · have hv1 : v 1 ≠ 0 := by
      intro hv1; apply hv; funext i; fin_cases i <;> simp [hv0, hv1]
    have : lam ^ 2 * v 1 = a * b * v 1 := by
      calc lam ^ 2 * v 1 = lam * (lam * v 1) := by ring
        _ = lam * (b * v 0) := by rw [h1]
        _ = b * (lam * v 0) := by ring
        _ = b * (a * v 1) := by rw [h0]
        _ = a * b * v 1 := by ring
    exact mul_right_cancel₀ hv1 this
  · have : lam ^ 2 * v 0 = a * b * v 0 := by
      calc lam ^ 2 * v 0 = lam * (lam * v 0) := by ring
        _ = lam * (a * v 1) := by rw [h0]
        _ = a * (lam * v 1) := by ring
        _ = a * (b * v 0) := by rw [h1]
        _ = a * b * v 0 := by ring
    exact mul_right_cancel₀ hv0 this

-- [1] eq:B-loopgain
theorem B_loopgain_eigenvector {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    (!![0, a; b, 0] : Matrix (Fin 2) (Fin 2) ℝ).mulVec ![Real.sqrt a, Real.sqrt b]
      = Real.sqrt (a * b) • ![Real.sqrt a, Real.sqrt b] := by
  have hab : Real.sqrt (a * b) = Real.sqrt a * Real.sqrt b := Real.sqrt_mul ha b
  funext i
  fin_cases i
  · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two, hab]
    linear_combination (-Real.sqrt b) * Real.mul_self_sqrt ha
  · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two, hab]
    linear_combination (-Real.sqrt a) * Real.mul_self_sqrt hb

/-! ### Classification accuracy (`lem:B-margin-shift`, `prop:B-acc-exact`; `thm:B-accuracy` cut) -/

/-- `eq:B-margin`, first definition: the normalised codebook similarity `Re⟨c, z⟩ / d`. -/
noncomputable def logit {d : ℕ} (c z : Fin d → ℂ) : ℝ := (∑ i, conj (c i) * z i).re / d

/-- `eq:B-logitshift`: one logit moves by at most the relative deviation
`δ̂ = ‖δ‖₂/√d`, by Cauchy–Schwarz with `‖c‖₂ = √d`. -/
-- [1] lem:B-margin-shift
theorem B_logit_shift {d : ℕ} (hd : 0 < d) (c z z' : Fin d → ℂ) (hc : ∀ i, ‖c i‖ = 1) :
    |logit c z' - logit c z| ≤ Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2) / Real.sqrt d := by
  have hdr : (0 : ℝ) < d := by exact_mod_cast hd
  have hdiff : logit c z' - logit c z = (∑ i, conj (c i) * (z' i - z i)).re / d := by
    unfold logit
    rw [← sub_div, ← Complex.sub_re, ← Finset.sum_sub_distrib]
    congr 2
    apply Finset.sum_congr rfl
    intro i _; ring
  rw [hdiff, abs_div, abs_of_pos hdr, div_le_div_iff₀ hdr (Real.sqrt_pos.mpr hdr)]
  -- |Re Σ| ≤ Σ ‖δ_i‖ ≤ √d √(Σ ‖δ_i‖²)
  have h1 : |(∑ i, conj (c i) * (z' i - z i)).re| ≤ ∑ i, ‖z' i - z i‖ := by
    calc |(∑ i, conj (c i) * (z' i - z i)).re| ≤ ‖∑ i, conj (c i) * (z' i - z i)‖ :=
          Complex.abs_re_le_norm _
      _ ≤ ∑ i, ‖conj (c i) * (z' i - z i)‖ := norm_sum_le _ _
      _ = ∑ i, ‖z' i - z i‖ := by
          apply Finset.sum_congr rfl
          intro i _
          rw [norm_mul, Complex.norm_conj, hc i, one_mul]
  have h2 : ∑ i, ‖z' i - z i‖ ≤ Real.sqrt d * Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2) := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin d => (1 : ℝ))
      (fun i => ‖z' i - z i‖)
    simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one] at hcs
    rw [← Real.sqrt_mul hdr.le]
    apply Real.le_sqrt_of_sq_le
    exact hcs
  calc |(∑ i, conj (c i) * (z' i - z i)).re| * Real.sqrt d
      ≤ (∑ i, ‖z' i - z i‖) * Real.sqrt d := by gcongr
    _ ≤ (Real.sqrt d * Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2)) * Real.sqrt d := by gcongr
    _ = Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2) * d := by
        rw [mul_comm (Real.sqrt d), mul_assoc, Real.mul_self_sqrt hdr.le]

/-- The margin `logit_y − max_{j ≠ y} logit_j` (`eq:B-margin`), over a nonempty set of
competitors. -/
noncomputable def margin {d : ℕ} {K : Type*} (S : Finset K) (hS : S.Nonempty) (c : K → Fin d → ℂ)
    (y : K) (z : Fin d → ℂ) : ℝ :=
  logit (c y) z - S.sup' hS (fun j => logit (c j) z)

/-- A finite maximum moves by at most the largest pointwise move. -/
theorem sup'_sub_sup'_le {K : Type*} (S : Finset K) (hS : S.Nonempty) (f g : K → ℝ) (t : ℝ)
    (h : ∀ j ∈ S, |f j - g j| ≤ t) : |S.sup' hS f - S.sup' hS g| ≤ t := by
  rw [abs_le]
  obtain ⟨i, hi, hfi⟩ := Finset.exists_mem_eq_sup' hS f
  obtain ⟨k, hk, hgk⟩ := Finset.exists_mem_eq_sup' hS g
  constructor
  · -- sup' f ≥ f k ≥ g k − t = sup' g − t
    have : f k ≤ S.sup' hS f := Finset.le_sup' f hk
    have := abs_le.mp (h k hk)
    linarith
  · have : g i ≤ S.sup' hS g := Finset.le_sup' g hi
    have := abs_le.mp (h i hi)
    linarith

/-- `lem:B-margin-shift`: the margin under `z*` differs from the margin under `zff` by at most
`2 δ̂_L`, for any states (on the torus or not). -/
-- [1] lem:B-margin-shift
theorem B_margin_shift {d : ℕ} (hd : 0 < d) {K : Type*} (S : Finset K) (hS : S.Nonempty)
    (c : K → Fin d → ℂ) (hc : ∀ j i, ‖c j i‖ = 1) (y : K) (z z' : Fin d → ℂ) :
    |margin S hS c y z' - margin S hS c y z|
      ≤ 2 * (Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2) / Real.sqrt d) := by
  unfold margin
  set δ := Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2) / Real.sqrt d
  have hy := B_logit_shift hd (c y) z z' (hc y)
  have hsup := sup'_sub_sup'_le S hS (fun j => logit (c j) z') (fun j => logit (c j) z) δ
    (fun j _ => B_logit_shift hd (c j) z z' (hc j))
  calc |logit (c y) z' - S.sup' hS (fun j => logit (c j) z')
        - (logit (c y) z - S.sup' hS (fun j => logit (c j) z))|
      = |(logit (c y) z' - logit (c y) z)
          - (S.sup' hS (fun j => logit (c j) z') - S.sup' hS (fun j => logit (c j) z))| := by
        ring_nf
    _ ≤ |logit (c y) z' - logit (c y) z|
          + |S.sup' hS (fun j => logit (c j) z') - S.sup' hS (fun j => logit (c j) z)| :=
        abs_sub _ _
    _ ≤ δ + δ := add_le_add hy hsup
    _ = 2 * δ := by ring

/-- `prop:B-acc-exact`, as a count: the samples correct under `zff` are, except for those with
`0 < γ_i ≤ 2 δ̂_i`, also correct under `z*`. -/
-- [1] prop:B-acc-exact
theorem B_acc_exact_count {N : ℕ} (γ γs δ : Fin N → ℝ) (h : ∀ i, |γs i - γ i| ≤ 2 * δ i) :
    (Finset.univ.filter fun i => 0 < γ i).card
      ≤ (Finset.univ.filter fun i => 0 < γs i).card
        + (Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ 2 * δ i).card := by
  calc (Finset.univ.filter fun i => 0 < γ i).card
      ≤ ((Finset.univ.filter fun i => 0 < γs i)
          ∪ (Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ 2 * δ i)).card := by
        apply Finset.card_le_card
        intro i hi
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_union] at hi ⊢
        by_cases hle : γ i ≤ 2 * δ i
        · exact Or.inr ⟨hi, hle⟩
        · left
          have := abs_le.mp (h i)
          linarith
    _ ≤ _ := Finset.card_union_le _ _

/-- `prop:B-acc-exact`, `eq:B-accexact`: `acc_EP ≥ acc_BP − (1/N) #{i : 0 < γ_i ≤ 2 δ̂_i}`. -/
-- [1] prop:B-acc-exact
theorem B_acc_exact {N : ℕ} (hN : 0 < N) (γ γs δ : Fin N → ℝ)
    (h : ∀ i, |γs i - γ i| ≤ 2 * δ i) :
    ((Finset.univ.filter fun i => 0 < γs i).card : ℝ) / N
      ≥ ((Finset.univ.filter fun i => 0 < γ i).card : ℝ) / N
        - ((Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ 2 * δ i).card : ℝ) / N := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have := B_acc_exact_count γ γs δ h
  rw [ge_iff_le, ← sub_div, div_le_div_iff_of_pos_right hNr]
  have : ((Finset.univ.filter fun i => 0 < γ i).card : ℝ)
      ≤ (Finset.univ.filter fun i => 0 < γs i).card
        + (Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ 2 * δ i).card := by exact_mod_cast this
  linarith

/-- `thm:B-accuracy`, `eq:B-accbound`: under the margin-regularity hypothesis (A4) with density
bound `1/γ_typ`, and `δ̂_i ≤ Δ̂` for every sample, `acc_BP − acc_EP ≤ 2 Δ̂ / γ_typ`. -/
-- [cut 2026-12-01] thm:B-accuracy
theorem B_accuracy {N : ℕ} (hN : 0 < N) (γ γs δ : Fin N → ℝ) (Δ γtyp : ℝ) (_hγtyp : 0 < γtyp)
    (hΔ : ∀ i, δ i ≤ Δ) (hΔ0 : 0 ≤ Δ)
    (h : ∀ i, |γs i - γ i| ≤ 2 * δ i)
    (hA4 : ∀ t, 0 ≤ t →
      ((Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ t).card : ℝ) / N ≤ t / γtyp) :
    ((Finset.univ.filter fun i => 0 < γ i).card : ℝ) / N
      - ((Finset.univ.filter fun i => 0 < γs i).card : ℝ) / N ≤ 2 * Δ / γtyp := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hexact := B_acc_exact hN γ γs δ h
  have hsub : (Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ 2 * δ i)
      ⊆ (Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ 2 * Δ) := by
    intro i hi
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
    exact ⟨hi.1, hi.2.trans (by linarith [hΔ i])⟩
  have hcard : ((Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ 2 * δ i).card : ℝ) / N
      ≤ ((Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ 2 * Δ).card : ℝ) / N := by
    apply div_le_div_of_nonneg_right _ hNr.le
    exact_mod_cast Finset.card_le_card hsub
  have h4 := hA4 (2 * Δ) (by linarith)
  linarith

/-! ### Finite-time settling (`lem:B-finite`) -/

/-- `lem:B-finite`, first claim: the damped map `T_Δt = (1−Δt) Id + Δt F` has exactly the fixed
points of `F`, for every `Δt ≠ 0` (`rem:B-nodiscr`). -/
-- [cut 2026-12-01] lem:B-finite (still cited from Proof A, eq:settle-app)
theorem B_finite_fixed_points {V : Type*} [AddCommGroup V] [Module ℝ V] (F : V → V) {dt : ℝ}
    (hdt : dt ≠ 0) (z : V) : (1 - dt) • z + dt • F z = z ↔ F z = z := by
  constructor
  · intro h
    have h' : dt • (F z - z) = 0 := by
      rw [smul_sub]
      have : (1 - dt) • z = z - dt • z := by rw [sub_smul, one_smul]
      rw [this] at h
      -- h : z - dt • z + dt • F z = z
      have := h
      rw [sub_add_eq_add_sub, add_sub_assoc] at this
      -- this : z + (dt • F z - dt • z) = z
      have h2 : dt • F z - dt • z = 0 := by
        have := this; rw [add_eq_left] at this; exact this
      exact h2
    rcases smul_eq_zero.mp h' with h1 | h1
    · exact absurd h1 hdt
    · exact sub_eq_zero.mp h1
  · intro h
    rw [h, sub_smul, one_smul, sub_add_cancel]

/-- `lem:B-finite`, `eq:B-finitebound`: if `F` is `κ_F`-Lipschitz on a set `S` containing the
fixed point `z*` and **every damped iterate** (the hypothesis the submitted proof used implicitly:
`𝒟_μ` of `lem:B-contraction` lies on the torus, which the damped iterates leave), then
`‖z_k − z*‖ ≤ (1 − Δt (1 − κ_F))^k ‖z_0 − z*‖` with no additive term. Since 2026-11-09 the TeX
states the lemma on a closed, `T_Δt`-invariant, drive-separated set in the polydisc (`rem:B-finite-set`),
which supplies `hz` and, via `B_contraction_banach`, `hzs`; the tag below records the check of the
submitted version. -/
-- [cut 2026-12-01] lem:B-finite (still cited from Proof A, eq:settle-app)
theorem B_finite_rate {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] (F : V → V)
    (S : Set V) {κ : ℝ} (hκ : 0 ≤ κ)
    (hF : ∀ z ∈ S, ∀ z' ∈ S, ‖F z - F z'‖ ≤ κ * ‖z - z'‖)
    (zs : V) (hzs : zs ∈ S) (hfix : F zs = zs) {dt : ℝ} (h0 : 0 < dt) (h1 : dt ≤ 1)
    (z : ℕ → V) (hz : ∀ k, z k ∈ S)
    (hstep : ∀ k, z (k + 1) = (1 - dt) • z k + dt • F (z k)) :
    ∀ k, ‖z k - zs‖ ≤ (1 - dt * (1 - κ)) ^ k * ‖z 0 - zs‖ := by
  intro k
  induction k with
  | zero => simp
  | succ k ih =>
    have hdiff : z (k + 1) - zs = (1 - dt) • (z k - zs) + dt • (F (z k) - F zs) := by
      rw [hstep k, hfix, smul_sub, smul_sub, sub_smul, one_smul, sub_smul, one_smul]
      abel
    have hlip := hF (z k) (hz k) zs hzs
    calc ‖z (k + 1) - zs‖ = ‖(1 - dt) • (z k - zs) + dt • (F (z k) - F zs)‖ := by rw [hdiff]
      _ ≤ ‖(1 - dt) • (z k - zs)‖ + ‖dt • (F (z k) - F zs)‖ := norm_add_le _ _
      _ = (1 - dt) * ‖z k - zs‖ + dt * ‖F (z k) - F zs‖ := by
          rw [norm_smul, norm_smul, Real.norm_of_nonneg (by linarith), Real.norm_of_nonneg h0.le]
      _ ≤ (1 - dt) * ‖z k - zs‖ + dt * (κ * ‖z k - zs‖) := by gcongr
      _ = (1 - dt * (1 - κ)) * ‖z k - zs‖ := by ring
      _ ≤ (1 - dt * (1 - κ)) * ((1 - dt * (1 - κ)) ^ k * ‖z 0 - zs‖) :=
          mul_le_mul_of_nonneg_left ih (by nlinarith)
      _ = (1 - dt * (1 - κ)) ^ (k + 1) * ‖z 0 - zs‖ := by ring

/-! ### Revision of 2026-12-01: Supplementary Note B

Proof B was cut to a note on conversion. The declarations above keep their line numbers (Proof A
cites some of them); those whose statement was removed from the note carry the marker
`[cut 2026-12-01]` in place of a status tag, so the checker no longer counts them. Everything below
was added for the revised note: the margin displacement with the codebook constant `χ`
(`lem:B-margin-shift`), the at-risk count with a general displacement bound (`prop:B-acc-exact`),
and the attenuated-feedback bound at two layers (`prop:B-atten`). -/

/-- The logit is additive in the code: `logit (c − c') z = logit c z − logit c' z`. -/
theorem logit_sub {d : ℕ} (c c' z : Fin d → ℂ) :
    logit (fun i => c i - c' i) z = logit c z - logit c' z := by
  unfold logit
  rw [← sub_div, ← Complex.sub_re, ← Finset.sum_sub_distrib]
  congr 2
  apply Finset.sum_congr rfl
  intro i _
  rw [map_sub]; ring

/-- `eq:B-pairshift`: for any vector `a` (in the note, `a = c_y − c_j`), the similarity
`Re⟨a, z⟩/d` moves by at most `(‖a‖₂/√d) · (‖z' − z‖₂/√d)`, by Cauchy–Schwarz. -/
-- [1] lem:B-margin-shift
theorem B_pair_shift {d : ℕ} (hd : 0 < d) (a z z' : Fin d → ℂ) :
    |logit a z' - logit a z|
      ≤ Real.sqrt (∑ i, ‖a i‖ ^ 2) / Real.sqrt d
          * (Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2) / Real.sqrt d) := by
  have hdr : (0 : ℝ) < d := by exact_mod_cast hd
  have hdiff : logit a z' - logit a z = (∑ i, conj (a i) * (z' i - z i)).re / d := by
    unfold logit
    rw [← sub_div, ← Complex.sub_re, ← Finset.sum_sub_distrib]
    congr 2
    apply Finset.sum_congr rfl
    intro i _; ring
  have h1 : |(∑ i, conj (a i) * (z' i - z i)).re| ≤ ∑ i, ‖a i‖ * ‖z' i - z i‖ := by
    calc |(∑ i, conj (a i) * (z' i - z i)).re| ≤ ‖∑ i, conj (a i) * (z' i - z i)‖ :=
          Complex.abs_re_le_norm _
      _ ≤ ∑ i, ‖conj (a i) * (z' i - z i)‖ := norm_sum_le _ _
      _ = ∑ i, ‖a i‖ * ‖z' i - z i‖ := by
          apply Finset.sum_congr rfl
          intro i _
          rw [norm_mul, Complex.norm_conj]
  have h2 : ∑ i, ‖a i‖ * ‖z' i - z i‖
      ≤ Real.sqrt (∑ i, ‖a i‖ ^ 2) * Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2) :=
    Real.sum_mul_le_sqrt_mul_sqrt Finset.univ _ _
  rw [hdiff, abs_div, abs_of_pos hdr, div_mul_div_comm, Real.mul_self_sqrt hdr.le]
  exact div_le_div_of_nonneg_right (h1.trans h2) hdr.le

/-- `lem:B-margin-shift`, general form: if every competitor's code is within `χ √d` of the true
class's code, the margin moves by at most `χ δ̂`, for any two states. -/
-- [1] lem:B-margin-shift
theorem B_margin_shift_codebook {d : ℕ} (hd : 0 < d) {K : Type*} (S : Finset K) (hS : S.Nonempty)
    (c : K → Fin d → ℂ) (y : K) (χ : ℝ)
    (hχ : ∀ j ∈ S, Real.sqrt (∑ i, ‖c y i - c j i‖ ^ 2) ≤ χ * Real.sqrt d)
    (z z' : Fin d → ℂ) :
    |margin S hS c y z' - margin S hS c y z|
      ≤ χ * (Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2) / Real.sqrt d) := by
  have hdr : (0 : ℝ) < d := by exact_mod_cast hd
  have hsd : 0 < Real.sqrt d := Real.sqrt_pos.mpr hdr
  have hδ0 : 0 ≤ Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2) / Real.sqrt d :=
    div_nonneg (Real.sqrt_nonneg _) hsd.le
  have hpair : ∀ j ∈ S,
      |(logit (c y) z' - logit (c j) z') - (logit (c y) z - logit (c j) z)|
        ≤ χ * (Real.sqrt (∑ i, ‖z' i - z i‖ ^ 2) / Real.sqrt d) := by
    intro j hj
    have h := B_pair_shift hd (fun i => c y i - c j i) z z'
    rw [logit_sub, logit_sub] at h
    refine h.trans ?_
    apply mul_le_mul_of_nonneg_right _ hδ0
    rw [div_le_iff₀ hsd]
    exact hχ j hj
  unfold margin
  obtain ⟨i, hi, hfi⟩ := Finset.exists_mem_eq_sup' hS (fun j => logit (c j) z')
  obtain ⟨k, hk, hgk⟩ := Finset.exists_mem_eq_sup' hS (fun j => logit (c j) z)
  have h1 : logit (c k) z' ≤ S.sup' hS (fun j => logit (c j) z') :=
    Finset.le_sup' (fun j => logit (c j) z') hk
  have h2 : logit (c i) z ≤ S.sup' hS (fun j => logit (c j) z) :=
    Finset.le_sup' (fun j => logit (c j) z) hi
  have hpi := abs_le.mp (hpair i hi)
  have hpk := abs_le.mp (hpair k hk)
  rw [abs_le]
  constructor <;> linarith

/-- `lem:B-margin-shift`, the constant: two codes with unit-modulus entries are at most `2 √d`
apart, so `χ ≤ 2` always. -/
-- [1] lem:B-margin-shift
theorem B_code_dist_le_two {d : ℕ} (c c' : Fin d → ℂ) (hc : ∀ i, ‖c i‖ = 1)
    (hc' : ∀ i, ‖c' i‖ = 1) : Real.sqrt (∑ i, ‖c i - c' i‖ ^ 2) ≤ 2 * Real.sqrt d := by
  have h : ∑ i, ‖c i - c' i‖ ^ 2 ≤ 4 * d := by
    calc ∑ i, ‖c i - c' i‖ ^ 2 ≤ ∑ _i : Fin d, (2 : ℝ) ^ 2 := by
          apply Finset.sum_le_sum
          intro i _
          have : ‖c i - c' i‖ ≤ 2 := by
            calc ‖c i - c' i‖ ≤ ‖c i‖ + ‖c' i‖ := norm_sub_le _ _
              _ = 2 := by rw [hc i, hc' i]; norm_num
          exact pow_le_pow_left₀ (norm_nonneg _) this 2
      _ = 4 * d := by simp; ring
  have h4 : Real.sqrt 4 = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)
  calc Real.sqrt (∑ i, ‖c i - c' i‖ ^ 2) ≤ Real.sqrt (4 * d) := Real.sqrt_le_sqrt h
    _ = 2 * Real.sqrt d := by rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4), h4]

/-- `prop:B-acc-exact`, the samples lost: with a per-sample bound `t_i` on the margin
displacement, every sample that is correct under `zff` and not under `z*` has `0 < γ_i ≤ t_i`. -/
-- [1] prop:B-acc-exact
theorem B_lost_le_at_risk {N : ℕ} (γ γs t : Fin N → ℝ) (h : ∀ i, |γs i - γ i| ≤ t i) :
    (Finset.univ.filter fun i => 0 < γ i ∧ ¬ 0 < γs i).card
      ≤ (Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ t i).card := by
  apply Finset.card_le_card
  intro i hi
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
  have h1 := abs_le.mp (h i)
  have h2 := not_lt.mp hi.2
  exact ⟨hi.1, by linarith⟩

/-- `prop:B-acc-exact`, `eq:B-accexact` with a general displacement bound `t_i` (the note uses
`t_i = χ δ̂_i`; `B_acc_exact` above is the case `t_i = 2 δ̂_i`). -/
-- [1] prop:B-acc-exact
theorem B_acc_at_risk {N : ℕ} (hN : 0 < N) (γ γs t : Fin N → ℝ)
    (h : ∀ i, |γs i - γ i| ≤ t i) :
    ((Finset.univ.filter fun i => 0 < γs i).card : ℝ) / N
      ≥ ((Finset.univ.filter fun i => 0 < γ i).card : ℝ) / N
        - ((Finset.univ.filter fun i => 0 < γ i ∧ γ i ≤ t i).card : ℝ) / N := by
  have e : ∀ i, 2 * (t i / 2) = t i := fun i => by ring
  have h' : ∀ i, |γs i - γ i| ≤ 2 * (t i / 2) := fun i => by rw [e i]; exact h i
  have key := B_acc_exact hN γ γs (fun i => t i / 2) h'
  simp only [e] at key
  exact key

/-- The increment bound with a floor on one argument only: if `|b_i| ≥ m` and `|a_i − b_i| ≤ t < m`
for every `i`, then `|a_i| ≥ m − t` and `Σ|u(a_i) − u(b_i)|² ≤ B²/(m − t)²` whenever
`Σ|a_i − b_i|² ≤ B²`. Both steps of `prop:B-atten` are instances. -/
-- [1] prop:B-atten
theorem B_unit_vec_floor {ι : Type*} [Fintype ι] (a b : ι → ℂ) {m t B : ℝ} (ht0 : 0 ≤ t)
    (ht : t < m) (hb : ∀ i, m ≤ ‖b i‖) (hab : ∀ i, ‖a i - b i‖ ≤ t)
    (hB : ∑ i, ‖a i - b i‖ ^ 2 ≤ B ^ 2) :
    ∑ i, ‖uproj (a i) - uproj (b i)‖ ^ 2 ≤ B ^ 2 / (m - t) ^ 2 := by
  have hμ : 0 < m - t := by linarith
  have ha : ∀ i, m - t ≤ ‖a i‖ := by
    intro i
    have h1 : ‖b i‖ - ‖a i‖ ≤ ‖b i - a i‖ := norm_sub_norm_le _ _
    rw [norm_sub_rev] at h1
    linarith [hb i, hab i]
  have hb' : ∀ i, m - t ≤ ‖b i‖ := fun i => by linarith [hb i]
  calc ∑ i, ‖uproj (a i) - uproj (b i)‖ ^ 2 ≤ (∑ i, ‖a i - b i‖ ^ 2) / (m - t) ^ 2 :=
        B_unit_vec a b hμ ha hb'
    _ ≤ B ^ 2 / (m - t) ^ 2 := div_le_div_of_nonneg_right hB (by positivity)

/-- `prop:B-atten`, Step 1 (first bound of `eq:B-atten-hidden`): the hidden layer of the two-layer network with
feedback scaled by `η`. `g` is the feedforward drive, `f = W₂ᵀ z₂*` the feedback at the EP state.
Hypotheses taken from linear algebra and not proved here: `|f_j| ≤ ν` (absolute column sums of
`W₂`, unit-modulus `z₂*`) and `Σ|f_j|² ≤ Φ²` with `Φ = ρ₂ √d₂` (operator norm). -/
-- [2] prop:B-atten
theorem B_atten_hidden {ι : Type*} [Fintype ι] (g f : ι → ℂ) {η m ν Φ : ℝ} (hη : 0 ≤ η)
    (hν : 0 ≤ ν) (hm : ∀ i, m ≤ ‖g i‖) (hf : ∀ i, ‖f i‖ ≤ ν) (hΦ : ∑ i, ‖f i‖ ^ 2 ≤ Φ ^ 2)
    (hsmall : η * ν < m) :
    ∑ i, ‖uproj (g i + (η : ℂ) * f i) - uproj (g i)‖ ^ 2 ≤ (η * Φ) ^ 2 / (m - η * ν) ^ 2 := by
  have hn : ∀ i, ‖g i + (η : ℂ) * f i - g i‖ = η * ‖f i‖ := fun i => by
    rw [add_sub_cancel_left, norm_mul, Complex.norm_real, Real.norm_of_nonneg hη]
  refine B_unit_vec_floor (fun i => g i + (η : ℂ) * f i) g (mul_nonneg hη hν) hsmall hm ?_ ?_
  · intro i
    show ‖g i + (η : ℂ) * f i - g i‖ ≤ η * ν
    rw [hn i]
    exact mul_le_mul_of_nonneg_left (hf i) hη
  · show ∑ i, ‖g i + (η : ℂ) * f i - g i‖ ^ 2 ≤ (η * Φ) ^ 2
    calc ∑ i, ‖g i + (η : ℂ) * f i - g i‖ ^ 2 = ∑ i, η ^ 2 * ‖f i‖ ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          rw [hn i, mul_pow]
      _ = η ^ 2 * ∑ i, ‖f i‖ ^ 2 := by rw [Finset.mul_sum]
      _ ≤ η ^ 2 * Φ ^ 2 := mul_le_mul_of_nonneg_left hΦ (sq_nonneg η)
      _ = (η * Φ) ^ 2 := by ring

/-- `prop:B-atten`, Step 2 (second bound of `eq:B-atten-hidden`): the output layer. Its drive in the attenuated
network is `η (W₂ z₁ + b₂)`, and the factor `η > 0` passes through the projection; `g` is the
unscaled feedforward drive and `h = W₂ δ₁`. Hypotheses taken from linear algebra and not proved
here: `|h_k| ≤ r E` (row norms of `W₂`, Cauchy–Schwarz, `‖δ₁‖ ≤ E`) and `Σ|h_k|² ≤ (ρ E)²`
(operator norm). -/
-- [2] prop:B-atten
theorem B_atten_output {ι : Type*} [Fintype ι] (g h : ι → ℂ) {η m r ρ E : ℝ} (hη : 0 < η)
    (hrE : 0 ≤ r * E) (hm : ∀ k, m ≤ ‖g k‖) (hh : ∀ k, ‖h k‖ ≤ r * E)
    (hρ : ∑ k, ‖h k‖ ^ 2 ≤ (ρ * E) ^ 2) (hsmall : r * E < m) :
    ∑ k, ‖uproj ((η : ℂ) * (g k + h k)) - uproj ((η : ℂ) * g k)‖ ^ 2
      ≤ (ρ * E) ^ 2 / (m - r * E) ^ 2 := by
  simp only [uproj_mul_pos hη]
  have hn : ∀ k, g k + h k - g k = h k := fun k => add_sub_cancel_left _ _
  refine B_unit_vec_floor (fun k => g k + h k) g hrE hsmall hm ?_ ?_
  · intro k
    show ‖g k + h k - g k‖ ≤ r * E
    rw [hn k]; exact hh k
  · show ∑ k, ‖g k + h k - g k‖ ^ 2 ≤ (ρ * E) ^ 2
    simp only [hn]; exact hρ

end Liep
