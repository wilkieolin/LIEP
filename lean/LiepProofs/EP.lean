import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.ContDiff.Operations
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Tactic

/-!
# LIEP-LEAN — equilibrium propagation on the torus (`prop:ep`)

The abstract content of `prop:ep`: for a nudged energy `Φ(W, β, z) = E(W, z) + β C(z)` and a
`C²` branch of equilibria `z*(W, β)` along which the `z`-gradient of `Φ` annihilates the
variations of the branch (the paper's "the variations are tangent to the torus and the
tangential gradient vanishes at an aligned equilibrium"), the loss gradient
`∂_W C(z*(W, 0))` equals `∂_β [∂_W E(W, z*(W, β))]` at `β = 0`.

The torus enters the paper only as the reason the stationarity hypothesis holds; here that
hypothesis is stated as such, and the theorem is the symmetry of mixed second derivatives of
`F(W, β) = Φ(W, β, z*(W, β))`, which is what the written proof invokes. One weight direction
`W ∈ ℝ` suffices, since `∂/∂W_ℓ` is a directional derivative.
-/

namespace Liep

open ContinuousLinearMap

variable {Z : Type*} [NormedAddCommGroup Z] [NormedSpace ℝ Z]

/-- The nudged energy at fixed parameters, as a function of the state. -/
def Phi (E : ℝ × Z → ℝ) (C : Z → ℝ) (p : ℝ × ℝ) (z : Z) : ℝ := E (p.1, z) + p.2 * C z

/-- `F(W, β) = Φ(W, β, z*(W, β))`. -/
def Fval (E : ℝ × Z → ℝ) (C : Z → ℝ) (zs : ℝ × ℝ → Z) (p : ℝ × ℝ) : ℝ := Phi E C p (zs p)

/-- Derivative of `Φ(p, ·)` in `z`: `D_z E (p.1, z) (0, w) + p.2 · D C z w`. -/
theorem hasFDerivAt_Phi (E : ℝ × Z → ℝ) (C : Z → ℝ) (hE : ContDiff ℝ 2 E) (hC : ContDiff ℝ 2 C)
    (p : ℝ × ℝ) (z : Z) :
    HasFDerivAt (Phi E C p)
      ((fderiv ℝ E (p.1, z)).comp ((0 : Z →L[ℝ] ℝ).prod (ContinuousLinearMap.id ℝ Z))
        + p.2 • fderiv ℝ C z) z := by
  have hE' : HasFDerivAt (fun z : Z => E (p.1, z))
      ((fderiv ℝ E (p.1, z)).comp ((0 : Z →L[ℝ] ℝ).prod (ContinuousLinearMap.id ℝ Z))) z := by
    have hpair : HasFDerivAt (fun z : Z => (p.1, z))
        ((0 : Z →L[ℝ] ℝ).prod (ContinuousLinearMap.id ℝ Z)) z :=
      (hasFDerivAt_const p.1 z).prodMk (hasFDerivAt_id z)
    exact ((hE.differentiable (by norm_num)) (p.1, z)).hasFDerivAt.comp z hpair
  have hC' : HasFDerivAt (fun z : Z => p.2 * C z) (p.2 • fderiv ℝ C z) z :=
    ((hC.differentiable (by norm_num)) z).hasFDerivAt.const_mul p.2
  exact hE'.add hC'

/-- Derivative of `F` in the parameters. -/
theorem hasFDerivAt_Fval (E : ℝ × Z → ℝ) (C : Z → ℝ) (zs : ℝ × ℝ → Z)
    (hE : ContDiff ℝ 2 E) (hC : ContDiff ℝ 2 C) (hz : ContDiff ℝ 2 zs) (p : ℝ × ℝ) :
    HasFDerivAt (Fval E C zs)
      ((fderiv ℝ E (p.1, zs p)).comp ((fst ℝ ℝ ℝ).prod (fderiv ℝ zs p))
        + (p.2 • ((fderiv ℝ C (zs p)).comp (fderiv ℝ zs p))
            + C (zs p) • snd ℝ ℝ ℝ)) p := by
  have hzs : HasFDerivAt zs (fderiv ℝ zs p) p := ((hz.differentiable (by norm_num)) p).hasFDerivAt
  have hpair : HasFDerivAt (fun p : ℝ × ℝ => (p.1, zs p)) ((fst ℝ ℝ ℝ).prod (fderiv ℝ zs p)) p :=
    hasFDerivAt_fst.prodMk hzs
  have hE' : HasFDerivAt (fun p : ℝ × ℝ => E (p.1, zs p))
      ((fderiv ℝ E (p.1, zs p)).comp ((fst ℝ ℝ ℝ).prod (fderiv ℝ zs p))) p :=
    ((hE.differentiable (by norm_num)) (p.1, zs p)).hasFDerivAt.comp p hpair
  have hCz : HasFDerivAt (fun p : ℝ × ℝ => C (zs p)) ((fderiv ℝ C (zs p)).comp (fderiv ℝ zs p)) p :=
    ((hC.differentiable (by norm_num)) (zs p)).hasFDerivAt.comp p hzs
  have hsnd : HasFDerivAt (fun p : ℝ × ℝ => p.2) (snd ℝ ℝ ℝ) p := hasFDerivAt_snd
  have hprod : HasFDerivAt (fun p : ℝ × ℝ => p.2 * C (zs p))
      (p.2 • ((fderiv ℝ C (zs p)).comp (fderiv ℝ zs p)) + C (zs p) • snd ℝ ℝ ℝ) p :=
    hsnd.mul hCz
  exact hE'.add hprod

/-- `prop:ep`, step one: `∂F/∂β = C(z*)` at every parameter value, by stationarity. -/
theorem Fval_deriv_beta (E : ℝ × Z → ℝ) (C : Z → ℝ) (zs : ℝ × ℝ → Z)
    (hE : ContDiff ℝ 2 E) (hC : ContDiff ℝ 2 C) (hz : ContDiff ℝ 2 zs)
    (hstat : ∀ p v, fderiv ℝ (Phi E C p) (zs p) (fderiv ℝ zs p v) = 0) (p : ℝ × ℝ) :
    fderiv ℝ (Fval E C zs) p (0, 1) = C (zs p) := by
  rw [(hasFDerivAt_Fval E C zs hE hC hz p).fderiv]
  have hs := hstat p (0, 1)
  rw [(hasFDerivAt_Phi E C hE hC p (zs p)).fderiv] at hs
  simp only [add_apply, ContinuousLinearMap.comp_apply, ContinuousLinearMap.prod_apply,
    ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd', smul_apply, zero_apply,
    ContinuousLinearMap.id_apply, smul_eq_mul] at hs ⊢
  simp only [mul_one]
  linarith

/-- `prop:ep`, step two: `∂F/∂W = (∂_W E)(W, z*)`, the partial derivative of the energy in the
weight direction with the state frozen (the Hebbian `−H_ℓ` of `eq:hebbian-app`). -/
theorem Fval_deriv_W (E : ℝ × Z → ℝ) (C : Z → ℝ) (zs : ℝ × ℝ → Z)
    (hE : ContDiff ℝ 2 E) (hC : ContDiff ℝ 2 C) (hz : ContDiff ℝ 2 zs)
    (hstat : ∀ p v, fderiv ℝ (Phi E C p) (zs p) (fderiv ℝ zs p v) = 0) (p : ℝ × ℝ) :
    fderiv ℝ (Fval E C zs) p (1, 0) = fderiv ℝ E (p.1, zs p) (1, 0) := by
  rw [(hasFDerivAt_Fval E C zs hE hC hz p).fderiv]
  have hs := hstat p (1, 0)
  rw [(hasFDerivAt_Phi E C hE hC p (zs p)).fderiv] at hs
  simp only [add_apply, ContinuousLinearMap.comp_apply, ContinuousLinearMap.prod_apply,
    ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd', smul_apply, zero_apply,
    ContinuousLinearMap.id_apply, smul_eq_mul] at hs ⊢
  have hsplit : fderiv ℝ E (p.1, zs p) (1, fderiv ℝ zs p (1, 0))
      = fderiv ℝ E (p.1, zs p) (1, 0) + fderiv ℝ E (p.1, zs p) (0, fderiv ℝ zs p (1, 0)) := by
    rw [← map_add]; congr 1; simp
  rw [hsplit]
  simp only [mul_zero, add_zero] at hs ⊢
  linarith

/-- `F` is `C²` when `E`, `C` and the branch are. -/
theorem Fval_contDiff (E : ℝ × Z → ℝ) (C : Z → ℝ) (zs : ℝ × ℝ → Z)
    (hE : ContDiff ℝ 2 E) (hC : ContDiff ℝ 2 C) (hz : ContDiff ℝ 2 zs) :
    ContDiff ℝ 2 (Fval E C zs) := by
  unfold Fval Phi
  exact (hE.comp (contDiff_fst.prodMk hz)).add (contDiff_snd.mul (hC.comp hz))

/-- A partial derivative of a first derivative of a `C²` function on `ℝ × ℝ` is the second
derivative applied to the coordinate direction. -/
theorem deriv_fderiv_apply_left (G : ℝ × ℝ → ℝ) (hG : ContDiff ℝ 2 G) (W0 β : ℝ) (v : ℝ × ℝ) :
    deriv (fun W => fderiv ℝ G (W, β) v) W0 = fderiv ℝ (fderiv ℝ G) (W0, β) (1, 0) v := by
  have hD : HasFDerivAt (fderiv ℝ G) (fderiv ℝ (fderiv ℝ G) (W0, β)) (W0, β) :=
    (((hG.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)) (W0, β)).hasFDerivAt
  have hline : HasDerivAt (fun W : ℝ => (W, β)) ((1 : ℝ), (0 : ℝ)) W0 :=
    (hasDerivAt_id W0).prodMk (hasDerivAt_const W0 β)
  have hcomp : HasDerivAt (fun W : ℝ => fderiv ℝ G (W, β)) (fderiv ℝ (fderiv ℝ G) (W0, β) (1, 0)) W0 :=
    hD.comp_hasDerivAt W0 hline
  have := hcomp.clm_apply (hasDerivAt_const W0 v)
  simp only [map_zero, add_zero] at this
  exact this.deriv

theorem deriv_fderiv_apply_right (G : ℝ × ℝ → ℝ) (hG : ContDiff ℝ 2 G) (W0 β0 : ℝ) (v : ℝ × ℝ) :
    deriv (fun β => fderiv ℝ G (W0, β) v) β0 = fderiv ℝ (fderiv ℝ G) (W0, β0) (0, 1) v := by
  have hD : HasFDerivAt (fderiv ℝ G) (fderiv ℝ (fderiv ℝ G) (W0, β0)) (W0, β0) :=
    (((hG.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)) (W0, β0)).hasFDerivAt
  have hline : HasDerivAt (fun β : ℝ => (W0, β)) ((0 : ℝ), (1 : ℝ)) β0 :=
    (hasDerivAt_const β0 W0).prodMk (hasDerivAt_id β0)
  have hcomp : HasDerivAt (fun β : ℝ => fderiv ℝ G (W0, β)) (fderiv ℝ (fderiv ℝ G) (W0, β0) (0, 1)) β0 :=
    hD.comp_hasDerivAt β0 hline
  have := hcomp.clm_apply (hasDerivAt_const β0 v)
  simp only [map_zero, add_zero] at this
  exact this.deriv

/-- `prop:ep`, `eq:ep-theorem-app`: `∂𝓛/∂W = d/dβ [∂E/∂W (z*(β))]` at `β = 0`, from the
symmetry of the mixed second derivatives of `F`. -/
-- [2] prop:ep
theorem A_ep (E : ℝ × Z → ℝ) (C : Z → ℝ) (zs : ℝ × ℝ → Z)
    (hE : ContDiff ℝ 2 E) (hC : ContDiff ℝ 2 C) (hz : ContDiff ℝ 2 zs)
    (hstat : ∀ p v, fderiv ℝ (Phi E C p) (zs p) (fderiv ℝ zs p v) = 0) (W0 : ℝ) :
    deriv (fun W => C (zs (W, 0))) W0
      = deriv (fun β => fderiv ℝ E (W0, zs (W0, β)) (1, 0)) 0 := by
  have hF := Fval_contDiff E C zs hE hC hz
  have hsymm : IsSymmSndFDerivAt ℝ (Fval E C zs) (W0, 0) :=
    hF.contDiffAt.isSymmSndFDerivAt (by simp)
  have hβ : (fun W => C (zs (W, 0))) = fun W => fderiv ℝ (Fval E C zs) (W, 0) (0, 1) := by
    funext W; rw [Fval_deriv_beta E C zs hE hC hz hstat]
  have hW : (fun β => fderiv ℝ E (W0, zs (W0, β)) (1, 0))
      = fun β => fderiv ℝ (Fval E C zs) (W0, β) (1, 0) := by
    funext β; rw [Fval_deriv_W E C zs hE hC hz hstat]
  rw [hβ, hW, deriv_fderiv_apply_left _ hF, deriv_fderiv_apply_right _ hF]
  exact hsymm.eq (1, 0) (0, 1)

/-- `eq:ep-gradient-app`: the derivative of the Hebbian `Re(z_ℓ z̄_{ℓ−1})` along the branch is the
product rule `Re(u_ℓ z̄°_{ℓ−1} + z°_ℓ ū_{ℓ−1})`, one entry. -/
-- [1] eq:ep-gradient-app
theorem A_hebbian_derivative (z w : ℝ → ℂ) (u v : ℂ) (β0 : ℝ)
    (hz : HasDerivAt z u β0) (hw : HasDerivAt w v β0) :
    HasDerivAt (fun β => (z β * (starRingEnd ℂ) (w β)).re)
      ((u * (starRingEnd ℂ) (w β0) + z β0 * (starRingEnd ℂ) v).re) β0 := by
  have hzr := Complex.reCLM.hasFDerivAt.comp_hasDerivAt β0 hz
  have hzi := Complex.imCLM.hasFDerivAt.comp_hasDerivAt β0 hz
  have hwr := Complex.reCLM.hasFDerivAt.comp_hasDerivAt β0 hw
  have hwi := Complex.imCLM.hasFDerivAt.comp_hasDerivAt β0 hw
  have h := (hzr.mul hwr).add (hzi.mul hwi)
  convert h using 2
  · simp [Complex.mul_re, Function.comp]
  · simp [Complex.mul_re, Complex.add_re]; ring

end Liep

namespace Liep

/-- `eq:hebbian-app`: the energy `−Re⟨W z', z⟩ = −Re Σᵢⱼ Wᵢⱼ zᵢ z̄'ⱼ` is affine in each real weight
`Wᵢⱼ` with slope `−Re(zᵢ z̄'ⱼ) = −(H)ᵢⱼ`, the Hebbian entry. One entry: `w ↦ −Re(w k + c)` with
`k = zᵢ conj z'ⱼ` and `c` the rest of the sum. -/
-- [1] eq:hebbian-app
theorem A_hebbian_weight_derivative (zi zj c : ℂ) (w0 : ℝ) :
    HasDerivAt (fun w : ℝ => -(((w : ℂ) * (zi * (starRingEnd ℂ) zj) + c).re))
      (-((zi * (starRingEnd ℂ) zj).re)) w0 := by
  have hfun : (fun w : ℝ => -(((w : ℂ) * (zi * (starRingEnd ℂ) zj) + c).re))
      = fun w : ℝ => -(w * (zi * (starRingEnd ℂ) zj).re) + -c.re := by
    funext w
    simp only [Complex.add_re, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul,
      sub_zero]
    ring
  rw [hfun]
  exact ((hasDerivAt_mul_const _).neg).add_const _

end Liep
