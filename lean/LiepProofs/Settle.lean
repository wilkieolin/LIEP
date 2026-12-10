import LiepProofs.Projection
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# LIEP-LEAN — the settling update and the flows (Proof A §A.3–A.4, §A.8)

Per-oscillator statements: every claim of Proof A about the discrete update
`z ← (1 − Δt) z + Δt u(D)` and the relaxation flow `ż = −z + u(D)` is a statement about one
complex coordinate at a time, which is how it is checked here. The convergence claims that rest
on LaSalle's principle and the Łojasiewicz inequality are not formalised (see FINDINGS).
-/

namespace Liep

open Complex ComplexConjugate

/-! ### `prop:fixed-points` -/

/-- `prop:fixed-points` (i): `z` is a fixed point of the damped update iff `z = u(D)`. The
projection is only used through its value `u`, so the statement is for any `u`. -/
-- [1] prop:fixed-points
theorem A_fixed_points_iff {dt : ℝ} (hdt : dt ≠ 0) (z u : ℂ) :
    ((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u = z ↔ z = u := by
  constructor
  · intro h
    have h' : (dt : ℂ) * (u - z) = 0 := by push_cast at h ⊢; linear_combination h
    rcases mul_eq_zero.mp h' with h1 | h1
    · exact absurd (by exact_mod_cast h1) hdt
    · exact (sub_eq_zero.mp h1).symm
  · intro h
    rw [h]; push_cast; ring

/-- `prop:fixed-points` (ii): the closed unit polydisc is forward invariant, entry by entry. -/
-- [1] prop:fixed-points
theorem A_polydisc {dt : ℝ} (h0 : 0 ≤ dt) (h1 : dt ≤ 1) {z u : ℂ} (hz : ‖z‖ ≤ 1) (hu : ‖u‖ ≤ 1) :
    ‖((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u‖ ≤ 1 := by
  calc ‖((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u‖
      ≤ ‖((1 - dt : ℝ) : ℂ) * z‖ + ‖(dt : ℂ) * u‖ := norm_add_le _ _
    _ = (1 - dt) * ‖z‖ + dt * ‖u‖ := by
        rw [norm_mul, norm_mul, Complex.norm_real, Complex.norm_real,
          Real.norm_of_nonneg (by linarith), Real.norm_of_nonneg h0]
    _ ≤ (1 - dt) * 1 + dt * 1 := by gcongr
    _ = 1 := by ring

/-! ### `rem:modulus` -/

/-- `eq:modulus-identity-app`: the exact modulus recursion, with `Re(z̄ u) = |z| cos α`. -/
-- [1] rem:modulus
theorem A_modulus_identity (dt : ℝ) (z u : ℂ) (hu : ‖u‖ = 1) :
    ‖((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u‖ ^ 2
      = (1 - dt) ^ 2 * ‖z‖ ^ 2 + dt ^ 2 + 2 * dt * (1 - dt) * (conj z * u).re := by
  rw [← Complex.real_smul, ← Complex.real_smul, norm_add_sq_real, norm_smul, norm_smul,
    real_inner_smul_left, real_inner_smul_right, Complex.inner, hu]
  simp only [Real.norm_eq_abs, mul_pow, sq_abs, one_pow, mul_one]
  rw [mul_comm u (conj z)]
  ring

/-- `rem:modulus`: the counter-example `Δt = 1/2`, `z = 1`, `u(D) = −1` gives `z' = 0`, so the
modulus deficit jumps from `0` to `1`. -/
-- [1] rem:modulus
theorem A_modulus_counterexample :
    ((1 - (1/2 : ℝ) : ℝ) : ℂ) * 1 + ((1/2 : ℝ) : ℂ) * (-1) = 0 := by
  push_cast; ring

/-- `rem:modulus`: the triangle inequality bounds the modulus from above, hence the deficit from
below, `1 − |z'| ≥ (1 − Δt)(1 − |z|)`: the opposite of a contraction. -/
-- [1] rem:modulus
theorem A_modulus_deficit_lower {dt : ℝ} (h0 : 0 ≤ dt) (h1 : dt ≤ 1) (z u : ℂ) (hu : ‖u‖ = 1) :
    (1 - dt) * (1 - ‖z‖) ≤ 1 - ‖((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u‖ := by
  have : ‖((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u‖ ≤ (1 - dt) * ‖z‖ + dt := by
    calc ‖((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u‖
        ≤ ‖((1 - dt : ℝ) : ℂ) * z‖ + ‖(dt : ℂ) * u‖ := norm_add_le _ _
      _ = (1 - dt) * ‖z‖ + dt := by
          rw [norm_mul, norm_mul, Complex.norm_real, Complex.norm_real, hu,
            Real.norm_of_nonneg (by linarith), Real.norm_of_nonneg h0, mul_one]
  linarith

/-- `rem:modulus`: with aligned phases (`Re(z̄ u) = |z|`) the deficit contracts exactly at rate
`1 − Δt`. -/
-- [1] rem:modulus
theorem A_modulus_aligned {dt : ℝ} (h0 : 0 ≤ dt) (h1 : dt ≤ 1) (z u : ℂ) (hu : ‖u‖ = 1)
    (hz : ‖z‖ ≤ 1) (halign : (conj z * u).re = ‖z‖) :
    1 - ‖((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u‖ = (1 - dt) * (1 - ‖z‖) := by
  have hsq := A_modulus_identity dt z u hu
  rw [halign] at hsq
  have hsq' : ‖((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u‖ ^ 2 = ((1 - dt) * ‖z‖ + dt) ^ 2 := by
    rw [hsq]; ring
  have hpos : 0 ≤ (1 - dt) * ‖z‖ + dt := by nlinarith [norm_nonneg z]
  have := (pow_left_inj₀ (norm_nonneg _) hpos two_ne_zero).mp hsq'
  rw [this]; ring

/-! ### `prop:relax-lyapunov` (the pointwise identities) -/

/-- The descent identity of `eq:relax-descent-app`, one oscillator:
`Re( conj(−D) · (−z + u(D)) ) = Re(D̄ z) − |D|`. (`∇Φ = −D` is the Wirtinger computation of
§A.2, taken as the definition of the drive here.) -/
-- [1] prop:relax-lyapunov
theorem A_relax_descent_identity (D z : ℂ) :
    (conj (-D) * (-z + uproj D)).re = (conj D * z).re - ‖D‖ := by
  by_cases hD : D = 0
  · simp [hD]
  · have h1 : conj D * uproj D = (‖D‖ : ℂ) := by
      unfold uproj
      have hn : (‖D‖ : ℂ) ≠ 0 := by exact_mod_cast norm_ne_zero_iff.mpr hD
      rw [mul_div_assoc', mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]
      field_simp
      push_cast
      ring
    have : conj (-D) * (-z + uproj D) = conj D * z - (‖D‖ : ℂ) := by
      rw [map_neg, neg_mul, mul_add, h1]; ring
    rw [this, Complex.sub_re, Complex.ofReal_re]

/-- `eq:relax-descent-app` is non-positive on the closed polydisc:
`Re(D̄ z) ≤ |D||z| ≤ |D|`. -/
-- [1] prop:relax-lyapunov
theorem A_relax_descent_nonpos (D z : ℂ) (hz : ‖z‖ ≤ 1) : (conj D * z).re - ‖D‖ ≤ 0 := by
  have h1 : (conj D * z).re ≤ ‖conj D * z‖ := Complex.re_le_norm _
  rw [norm_mul, Complex.norm_conj] at h1
  nlinarith [norm_nonneg D]

/-- Equality in `eq:relax-descent-app` holds exactly when `z = u(D)` (for `D ≠ 0`). -/
-- [1] prop:relax-lyapunov
theorem A_relax_descent_eq_iff {D z : ℂ} (hD : D ≠ 0) (hz : ‖z‖ ≤ 1) :
    (conj D * z).re - ‖D‖ = 0 ↔ z = uproj D := by
  constructor
  · intro h
    have hre : (conj D * z).re = ‖D‖ := by linarith
    have hn : ‖conj D * z‖ ≤ ‖D‖ := by
      rw [norm_mul, Complex.norm_conj]; nlinarith [norm_nonneg D]
    -- `w := conj D * z` has real part `|D|` and norm at most `|D|`, so `w = |D|`.
    have hw : conj D * z = (‖D‖ : ℂ) := by
      have hsq := Complex.sq_norm (conj D * z)
      rw [Complex.normSq_apply, hre] at hsq
      have him : (conj D * z).im = 0 := by
        have : ‖conj D * z‖ ^ 2 ≤ ‖D‖ ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hn 2
        nlinarith [sq_nonneg (conj D * z).im]
      apply Complex.ext
      · simp [hre]
      · simp [him]
    have hDc : conj D ≠ 0 := by simpa using hD
    unfold uproj
    have hn0 : (‖D‖ : ℂ) ≠ 0 := by exact_mod_cast norm_ne_zero_iff.mpr hD
    rw [eq_div_iff hn0]
    have hmul : D * conj D = (‖D‖ : ℂ) ^ 2 := by
      rw [Complex.mul_conj, Complex.normSq_eq_norm_sq]; push_cast; ring
    have h3 : z = (‖D‖ : ℂ) / conj D := by
      rw [eq_div_iff hDc, mul_comm]; exact hw
    rw [h3, div_mul_eq_mul_div, div_eq_iff hDc, hmul]
    ring
  · intro h
    rw [h]
    have := A_relax_descent_identity D (uproj D)
    -- `Re(conj D · u(D)) = |D|`
    unfold uproj
    have hn0 : (‖D‖ : ℂ) ≠ 0 := by exact_mod_cast norm_ne_zero_iff.mpr hD
    rw [mul_div_assoc', mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]
    have : ((‖D‖ ^ 2 : ℝ) : ℂ) / (‖D‖ : ℂ) = (‖D‖ : ℂ) := by
      push_cast; field_simp
    rw [this, Complex.ofReal_re, sub_self]

/-- Forward invariance of the polydisc for the relaxation flow, pointwise:
`d|z|²/dt = 2 Re( z̄ (−z + u) ) ≤ 2 (−|z|² + |z|)`, which is `≤ 0` on `|z| = 1`. -/
-- [1] prop:relax-lyapunov
theorem A_radial (z u : ℂ) (hu : ‖u‖ ≤ 1) : (conj z * (-z + u)).re ≤ -‖z‖ ^ 2 + ‖z‖ := by
  rw [mul_add, Complex.add_re, mul_neg, Complex.neg_re, mul_comm, Complex.mul_conj,
    Complex.normSq_eq_norm_sq, Complex.ofReal_re]
  have h1 : (conj z * u).re ≤ ‖conj z * u‖ := Complex.re_le_norm _
  rw [norm_mul, Complex.norm_conj] at h1
  nlinarith [norm_nonneg z]

-- [1] prop:relax-lyapunov
theorem A_radial_boundary (z u : ℂ) (hu : ‖u‖ ≤ 1) (hz : ‖z‖ = 1) :
    (conj z * (-z + u)).re ≤ 0 := by
  have := A_radial z u hu
  rw [hz] at this; linarith

/-! ### `prop:lyapunov` (the pointwise projector identities) -/

/-- The tangent projector `Π_z(v) = v − Re(z̄ v) z` of `eq:tangent-app`, one coordinate. -/
noncomputable def tproj (z v : ℂ) : ℂ := v - (((conj z * v).re : ℝ) : ℂ) * z

/-- `Π_z(z) = 0` on the torus: the decay term is normal. -/
-- [1] prop:lyapunov
theorem tproj_self {z : ℂ} (hz : ‖z‖ = 1) : tproj z z = 0 := by
  unfold tproj
  have hzz : conj z * z = 1 := by
    rw [mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq, hz]; simp
  rw [hzz]
  simp

/-- `Π_z(−γ z + D) = Π_z(D)`: the projection removes the ambient decay. -/
-- [1] prop:lyapunov
theorem tproj_decay {z : ℂ} (hz : ‖z‖ = 1) (γ : ℝ) (D : ℂ) :
    tproj z (-(γ : ℂ) * z + D) = tproj z D := by
  unfold tproj
  have hzz : conj z * z = 1 := by
    rw [mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq, hz]; simp
  have : conj z * (-(γ : ℂ) * z + D) = -(γ : ℂ) + conj z * D := by
    calc conj z * (-(γ : ℂ) * z + D) = -(γ : ℂ) * (conj z * z) + conj z * D := by ring
      _ = -(γ : ℂ) + conj z * D := by rw [hzz, mul_one]
  rw [this, Complex.add_re, Complex.neg_re, Complex.ofReal_re]
  push_cast
  ring

/-- `Re⟨D, Π_z D⟩ = ‖Π_z D‖²`: the identity behind `dΦ/dt = −Σ‖Π_z(D)‖²` in `prop:lyapunov`. -/
-- [1] prop:lyapunov
theorem tproj_inner {z : ℂ} (hz : ‖z‖ = 1) (D : ℂ) :
    (conj D * tproj z D).re = ‖tproj z D‖ ^ 2 := by
  have hz' : z.re ^ 2 + z.im ^ 2 = 1 := by
    have := Complex.sq_norm z
    rw [hz, Complex.normSq_apply] at this
    nlinarith
  simp only [tproj, Complex.sq_norm, Complex.normSq_apply, Complex.mul_re, Complex.mul_im,
    Complex.sub_re, Complex.sub_im, Complex.conj_re, Complex.conj_im, Complex.ofReal_re,
    Complex.ofReal_im]
  linear_combination (-(z.re * D.re + z.im * D.im) ^ 2) * hz'

/-- `Π_z(D) = 0` iff `D` is a real multiple of `z` (the "critical point" reading before
`eq:fixed-point-app`). -/
-- [1] prop:lyapunov
theorem tproj_eq_zero_iff {z : ℂ} (hz : ‖z‖ = 1) (D : ℂ) :
    tproj z D = 0 ↔ ∃ r : ℝ, D = (r : ℂ) * z := by
  constructor
  · intro h
    refine ⟨(conj z * D).re, ?_⟩
    unfold tproj at h
    exact (sub_eq_zero.mp h)
  · rintro ⟨r, hr⟩
    unfold tproj
    rw [hr]
    have hzz : conj z * z = 1 := by
      rw [mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq, hz]; simp
    have : conj z * ((r : ℂ) * z) = (r : ℂ) := by
      calc conj z * ((r : ℂ) * z) = (r : ℂ) * (conj z * z) := by ring
        _ = (r : ℂ) := by rw [hzz, mul_one]
    rw [this, Complex.ofReal_re, sub_self]

/-- The one-coordinate energy `−|D| cos(θ − θ_D)` is minimised at alignment and maximised at
anti-alignment (the paragraph before `eq:fixed-point-app`). -/
-- [1] eq:fixed-point-app
theorem A_aligned_extrema {R : ℝ} (hR : 0 ≤ R) (θ θD : ℝ) :
    -R * Real.cos (θD - θD) ≤ -R * Real.cos (θ - θD) ∧
    -R * Real.cos (θ - θD) ≤ -R * Real.cos (θD + Real.pi - θD) := by
  constructor
  · rw [sub_self, Real.cos_zero]
    nlinarith [Real.cos_le_one (θ - θD)]
  · rw [show θD + Real.pi - θD = Real.pi by ring, Real.cos_pi]
    nlinarith [Real.neg_one_le_cos (θ - θD)]

/-! ### `eq:step-bound-app` (the two inequalities it rests on) -/

/-- `‖v‖² ≤ 2 (1 − |z| cos α)` for `v = −z + u`, `|u| = 1`, `|z| ≤ 1` (`rem:convergence-caveat`). -/
-- [1] rem:convergence-caveat
theorem A_step_v_bound (z u : ℂ) (hz : ‖z‖ ≤ 1) (hu : ‖u‖ = 1) :
    ‖-z + u‖ ^ 2 ≤ 2 * (1 - (conj z * u).re) := by
  rw [norm_add_sq_real, norm_neg, hu, Complex.inner]
  have : (u * conj (-z)).re = -((conj z * u).re) := by
    rw [map_neg, mul_neg, Complex.neg_re, mul_comm]
  rw [this]
  nlinarith [norm_nonneg z]

/-- The descent of the exact quadratic Taylor expansion under `Δt ≤ δ/M` (`eq:step-bound-app`):
with `a_j = 1 − |z_j| cos α_j ≥ 0`, `|D_j| ≥ δ`, and `M ‖v‖² ≤ 2 M Σ a_j`,
`Δt ⟨∇Φ, v⟩ + (Δt²/2) ⟨v, ∇²Φ v⟩ ≤ −Δt Σ |D_j| a_j + Δt² M Σ a_j ≤ 0`. -/
-- [1] rem:convergence-caveat
theorem A_step_descent {ι : Type*} [Fintype ι] (d a : ι → ℝ) (δ M dt : ℝ)
    (hδ : ∀ i, δ ≤ d i) (ha : ∀ i, 0 ≤ a i) (hdt : 0 ≤ dt) (hM : 0 ≤ M) (h : dt * M ≤ δ) :
    -dt * ∑ i, d i * a i + dt ^ 2 / 2 * (M * (2 * ∑ i, a i)) ≤ 0 := by
  have h1 : ∑ i, δ * a i ≤ ∑ i, d i * a i :=
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hδ i) (ha i)
  have h2 : 0 ≤ ∑ i, a i := Finset.sum_nonneg fun i _ => ha i
  rw [← Finset.mul_sum] at h1
  have : dt ^ 2 / 2 * (M * (2 * ∑ i, a i)) = dt * ((dt * M) * ∑ i, a i) := by ring
  rw [this]
  nlinarith [mul_le_mul_of_nonneg_right h h2, mul_le_mul_of_nonneg_left h1 hdt]

/-! ### `prop:frame` -/

/-- `prop:frame`: one step of the laboratory-frame update `eq:lab-update-app`, with a drive that
is covariant under a common rotation (as the real-weight drive `eq:drive-app` is), equals the
rotation of one co-rotating step `eq:settle-app`. Hence `ζ⁽ᵏ⁾ = e^{iωkΔt} z⁽ᵏ⁾` for every `k`, by
induction, for every `Δt`. -/
-- [1] prop:frame
theorem A_frame_step {α : Type*} (D : (α → ℂ) → (α → ℂ))
    (hD : ∀ (w : ℂ) (z : α → ℂ), ‖w‖ = 1 → D (fun i => w * z i) = fun i => w * D z i)
    (ω dt : ℝ) (k : ℕ) (z : α → ℂ) :
    let w : ℂ := Complex.exp ((ω * k * dt : ℝ) * I)
    let w1 : ℂ := Complex.exp ((ω * dt : ℝ) * I)
    (fun i => w1 * (((1 - dt : ℝ) : ℂ) * (w * z i) + (dt : ℂ) * uproj (D (fun j => w * z j) i)))
      = fun i => Complex.exp ((ω * (k + 1) * dt : ℝ) * I)
          * (((1 - dt : ℝ) : ℂ) * z i + (dt : ℂ) * uproj (D z i)) := by
  intro w w1
  have hw : ‖w‖ = 1 := Complex.norm_exp_ofReal_mul_I _
  funext i
  rw [hD w z hw]
  simp only []
  rw [uproj_rot hw]
  have : Complex.exp ((ω * (k + 1) * dt : ℝ) * I) = w1 * w := by
    simp only [w, w1]
    rw [← Complex.exp_add]
    congr 1
    push_cast
    ring
  rw [this]
  ring

/-- `prop:frame`: the Hebbian `z_i conj(z'_j)` is invariant under a common unit rotation. -/
-- [1] prop:frame
theorem A_frame_hebbian {w : ℂ} (hw : ‖w‖ = 1) (zi zj : ℂ) :
    (w * zi) * conj (w * zj) = zi * conj zj := by
  have hww : w * conj w = 1 := by
    rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, hw]; simp
  calc (w * zi) * conj (w * zj) = (w * conj w) * (zi * conj zj) := by rw [map_mul]; ring
    _ = zi * conj zj := by rw [hww, one_mul]

/-- `rem:init`: at `z = 0` the drive of a hidden layer, `W_ℓ z_{ℓ-1} + W_{ℓ+1}ᵀ z_{ℓ+1}`, vanishes;
`u(0) = 0` here by convention, which is exactly the "preferred phase" the remark warns about. -/
-- [1] rem:init
theorem A_init_zero_drive {α β γ : Type*} [Fintype α] [Fintype γ]
    (W : β → α → ℝ) (Wn : γ → β → ℝ) (i : β) :
    (∑ j, (W i j : ℂ) * (0 : ℂ)) + (∑ j, (Wn j i : ℂ) * (0 : ℂ)) = 0 ∧ uproj 0 = 0 := by
  simp

/-! ### `prop:fixed-points` (iii) -/

/-- `prop:fixed-points` (iii): a unit-magnitude oscillator that is not aligned with its drive is moved
strictly inside the disc by the damped update, for `0 < Δt < 1`. (Added 2026-11-10 when the TeX
proposition was split into (i)–(iii) and the converse made explicit.) -/
-- [1] prop:fixed-points
theorem A_torus_strict {dt : ℝ} (h0 : 0 < dt) (h1 : dt < 1) {z u : ℂ} (hz : ‖z‖ = 1) (hu : ‖u‖ = 1)
    (hne : z ≠ u) : ‖((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u‖ < 1 := by
  have hid := A_modulus_identity dt z u hu
  have hn : ‖conj z * u‖ = 1 := by rw [norm_mul, Complex.norm_conj, hz, hu, one_mul]
  have hre : (conj z * u).re < 1 := by
    have hle : (conj z * u).re ≤ 1 := hn ▸ Complex.re_le_norm _
    rcases lt_or_eq_of_le hle with h | h
    · exact h
    · exfalso
      have h2 : ‖conj z * u‖ ^ 2 = (conj z * u).re ^ 2 + (conj z * u).im ^ 2 := by
        rw [Complex.sq_norm, Complex.normSq_apply]; ring
      rw [hn, h] at h2
      have him : (conj z * u).im = 0 := by nlinarith
      have hw : conj z * u = 1 := Complex.ext (by simp [h]) (by simp [him])
      have hzz : z * conj z = 1 := by
        rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, hz]; norm_num
      apply hne
      calc z = z * (conj z * u) := by rw [hw, mul_one]
        _ = (z * conj z) * u := by ring
        _ = u := by rw [hzz, one_mul]
  have hsq : ‖((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u‖ ^ 2 < 1 := by
    rw [hid, hz]; nlinarith [mul_pos h0 (sub_pos.mpr h1)]
  by_contra hcon
  nlinarith [not_lt.mp hcon, norm_nonneg (((1 - dt : ℝ) : ℂ) * z + (dt : ℂ) * u)]

end Liep
