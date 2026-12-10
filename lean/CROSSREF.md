# LIEP-LEAN — equation-by-equation cross-reference

Every labelled statement and equation of Supplementary Proof A (`temp/LIEP_mats/A1_proof.tex`) and
Note B (formerly Proof B; `temp/ICRC-LIEP-manuscript/A2_bp_ep_transfer.tex`, revised 2026-12-01), in document order, against the Lean declaration,
hypothesis or definition that carries it. Unlabelled displayed equations are included where a Lean
declaration corresponds to them. Lean names are in namespace `Liep`; `grep -n "<name>" LiepProofs/*.lean`
finds each one. The tag line `-- [n] label` above each theorem is what `check.jl` counts.

**How to read the "Match" column**

| Match | Meaning |
|---|---|
| exact | the Lean statement is the TeX statement |
| one coordinate | proved for one oscillator / one entry; the TeX sums or stacks over layers and entries |
| model | proved for the explicit polynomial or Fourier model the TeX expands to; the `O(·)` remainder is not represented |
| hypothesis | the TeX derives or cites it; the Lean theorem takes it as a named hypothesis |
| definition | a Lean `def` or an expression inside a statement; nothing to prove |
| proof step | handled inside a Lean proof (tactic script), not a separate theorem |
| composition | the TeX statement is the combination of several Lean theorems and was not restated as one |
| not formalised | no Lean counterpart; tagged `[3]` in `NotFormalised.lean` if it is a claim, untagged if narrative |

A file key: `P` = `Projection.lean`, `S` = `Settle.lean`, `Pr` = `Probe.lean`, `E` = `EP.lean`,
`T` = `Transfer.lean`, `N` = `NotFormalised.lean`.

**Locators.** Every Lean name carries `[File.lean:line]`, the line of its `theorem`/`def` keyword in
`LiepProofs/` (the statement runs from there to `:= by`; hypotheses named in the table are on those lines). Tags in
`NotFormalised.lean` carry their line too. Each TeX label carries `(A1:line)` or `(A2:line)`, the line of its `\label`
in `temp/LIEP_mats/A1_proof.tex` as of 2026-11-09 and in `temp/ICRC-LIEP-manuscript/A2_bp_ep_transfer.tex` as of 2026-12-01 (the TeX is untracked, so those drift
with edits; the labels do not). Lean lines are exact for the committed sources.

---

## Proof A — `A1_proof.tex`

### §A.1 Setting and notation (`app:setting`)

| TeX | Says | Lean | Match | Comment |
|---|---|---|---|---|
| `eq:torus-app` (A1:23) | torus `\|z_j\| = 1` | no type; the hypothesis `hz : ‖z‖ = 1` (S: `tproj_*` [Settle.lean:180,184,193,207,221], `A_radial_boundary` [Settle.lean:172]) and `hc : ∀ i, ‖c i‖ = 1` (T) | definition | the definition of the state $z$ on the torus
| `eq:energy-app` (A1:31) | `E = −Σ Re⟨W z_{ℓ−1}, z_ℓ⟩` | abstract `E : ℝ × Z → ℝ` (E); one weight entry's contribution `−Re(w · z_i conj z'_j + c)` in `A_hebbian_weight_derivative` [EP.lean:181] (E) | definition / one coordinate | the definition of the network energy function using states on the torus
| `eq:cost-app` (A1:36) | `C = 1 − Re⟨z_L, y⟩/d ∈ [0,2]` | abstract `C : Z → ℝ` (E); the range `[0,2]` not stated | definition | the cost energy defined using the output state and the desired output $y$
| `eq:total-energy-app` (A1:41) | `Φ = E + βC`, `𝓛 = C(z°_L)` | `Phi E C p z := E (p.1, z) + p.2 * C z` (E); `𝓛` is `fun W => C (zs (W, 0))` in `A_ep` [EP.lean:141] | exact | the nudged total energy, network plus $\beta$ times cost; and the loss, defined as the cost of the free ($\beta$ = 0) equilibrium.
| `rem:xy` (A1:53) | XY/Kuramoto form; angle coordinates | not formalised. Note: the Lean check works in complex coordinates, not the angle coordinates the remark recommends for machine checking | not formalised | connection to XY and Kuramoto models. angle coordinates suit the on-torus statements only - the settling update, the soft projection and the drive floors all involve moduli.
| remark "Real weights", "Other costs" | narrative | — | not formalised | real weights are a premise; their payoff is global phase invariance of the energy (§A.8). We may also substitute any other real-differentiable cost for $C$. 

### §A.2 Wirtinger derivatives and the drive (`app:wirtinger`)

| TeX | Says | Lean | Match | Comment |
|---|---|---|---|---|
| unlabelled: `∂/∂z̄` of the layer terms | Wirtinger calculus | not formalised; `∇_z Φ = −D` is taken as the meaning of `D` (docstring of `A_relax_descent_identity` [Settle.lean:98], S) | not formalised | Wirtinger calculus turns the real-valued nudged energy into a complex gradient; the drive is its negative. The LEAN artifacts never derive $D$: it is a free complex number per oscillator, so every "Settle" result holds for *any* drive.
| `eq:grad-hidden-app` (A1:75), `eq:grad-output-app` | `∂Φ/∂z̄_ℓ = −½(W z_{ℓ−1} + Wᵀ z_{ℓ+1})`, output with `β y/d` | not formalised; `D` is a free variable `D : ℂ` throughout S | not formalised | the Wirtinger derivatives of $\Phi$: a hidden layer is driven from below and above, the output layer from below and by the nudge $\beta$ y / d. Checked by hand, not in LEAN.
| `eq:drive-app` (A1:79) | `D_ℓ = W_ℓ z_{ℓ−1} + W_{ℓ+1}ᵀ z_{ℓ+1}` | shape appears in `A_init_zero_drive` [Settle.lean:319] (S: `Σ W i j · z + Σ Wn j i · z`) and `B_drive_diff` [Transfer.lean:24] (T: `W z₀ + Wt z₂ + b`); its rotation covariance is the hypothesis `hD` of `A_frame_step` [Settle.lean:284] (S) | definition / hypothesis | defines the drive as the negative real gradient of $\Phi$: feedforward coupling from below plus feedback from above, with the nudge represented as an unrealized layer "above" the output. It is the argument of the projection in every settling update.
| remark "Scale of the drive" | `u(cD) = u(D)`, `c > 0` | `uproj_mul_pos` [Projection.lean:123] (P) | exact | because the projection ignores a positive scale, only the relative weight of coupling and nudge terms inside D matters; an overall positive factor changes neither the equilibria nor the gradient estimate. Proven via LEAN.

### §A.3 Constrained gradient flow (`app:flow`)

| TeX | Says | Lean | Match | Comment | 
|---|---|---|---|---|
| `eq:tangent-app` (A1:92) | `Π_z(v) = v − Re(z̄ v) z` | `tproj z v := v − ((conj z * v).re : ℂ) * z` (S) | one coordinate | an update step on the gradient of steepest descent doesn't converge onto the unit torus. we define a tangent space at $z$ and projection function of $v$ onto that tangent space.
| sentence after it: `Π_z(z) = 0`, `Π_z(−γz + D) = Π_z(D)` | decay is normal, removed by `Π` | `tproj_self` [Settle.lean:184], `tproj_decay` [Settle.lean:193] (S) | one coordinate | the projection of $z$ onto its own tangent space is 0. therefore, the projection of the update step only is dependant on $D$.
| `eq:riemannian-flow-app` (A1:98) | `ż = Π_z(D)` | the ODE is not formalised; its right-hand side is `tproj z D` | not formalised |
| `prop:lyapunov` (A1:102), identity | `dΦ/dt = −Σ ‖Π_z D‖²` | `tproj_inner` [Settle.lean:207] (S): `Re(D̄ · Π_z D) = ‖Π_z D‖²`; the chain rule and the sum over oscillators are not formalised | one coordinate |
| `prop:lyapunov` (A1:102), equality case | `= 0` iff `Π_z D = 0 ∀ℓ` | `tproj_eq_zero_iff` [Settle.lean:221] (S): `Π_z D = 0 ↔ ∃ r : ℝ, D = r z` | one coordinate |
| `prop:lyapunov` (A1:102), convergence | LaSalle → critical set | `N` tag `[3] prop:lyapunov` [NotFormalised.lean:17] | not formalised |
| `rem:lojasiewicz` (A1:110) | convergence to one point | `N` tag `[3] rem:lojasiewicz` [NotFormalised.lean:21] | not formalised |
| remark "Symmetric feedback" | gradient only with `Wᵀ` feedback | — (it is the shape assumed in `B_drive_diff` [Transfer.lean:24]) | not formalised |
| paragraph before `eq:fixed-point-app`: `Π_z D = 0 ⇔ D ∈ ℝ z` | aligned or anti-aligned | `tproj_eq_zero_iff` [Settle.lean:221] (S) | one coordinate |
| same paragraph: `−\|D\| cos(θ − θ_D)` min at alignment, max at anti-alignment | | `A_aligned_extrema` [Settle.lean:241] (S) | exact |
| same paragraph: anti-aligned point is not Lyapunov stable | | not formalised | not formalised |
| `eq:fixed-point-app` (A1:119) | `z* = u(D(z*))` entrywise | `uproj_aligned` [Projection.lean:138] (P): `‖u D‖ = 1 ∧ D = ‖D‖ · u D ∧ 0 < ‖D‖` | one coordinate |

### §A.4 Discrete settling update (`app:discrete`)

| TeX | Says | Lean | Match |
|---|---|---|---|
| `eq:settle-app` (A1:126) | `z ← (1−Δt) z + Δt u(D)` | the expression `((1 − dt : ℝ) : ℂ) * z + (dt : ℂ) * u` in `A_fixed_points_iff` [Settle.lean:22], `A_polydisc` [Settle.lean:35], `A_modulus_*` [Settle.lean:49,61,68,81] (S); vector form `(1 − dt) • z + dt • F z` in `B_finite_*` [Transfer.lean:326,355] (T) | definition |
| `prop:fixed-points` (A1:137) (i) | fixed point iff `z = u(D)` | `A_fixed_points_iff` [Settle.lean:22] (S), for any value `u` and `dt ≠ 0` | one coordinate |
| `prop:fixed-points` (A1:137), "such a `z` has unit modulus and is a positive multiple of its drive" | | `uproj_aligned` [Projection.lean:138] (P) | one coordinate |
| `prop:fixed-points` (A1:137) (ii) | polydisc forward invariant | `A_polydisc` [Settle.lean:35] (S): `‖z‖ ≤ 1 → ‖u‖ ≤ 1 → ‖(1−dt) z + dt u‖ ≤ 1` | one coordinate |
| `eq:relax-flow-app` (A1:149) | `ż = −z + u(D)` | the ODE is not formalised; the vector field `−z + uproj D` appears in `A_relax_descent_identity` [Settle.lean:98], `A_radial` [Settle.lean:164] (S) | not formalised |
| `eq:relax-descent-app` (A1:153), first equality | `dΦ/dt = Σ [Re(D̄ z) − \|D\|]` | `A_relax_descent_identity` [Settle.lean:98] (S): `Re(conj(−D) · (−z + u D)) = Re(D̄ z) − ‖D‖` | one coordinate |
| `eq:relax-descent-app` (A1:153), second form | `= −Σ \|D\| (1 − \|z\| cos α)` | not restated; Lean keeps `Re(conj D * z)` instead of `\|D\|\|z\| cos α` | not formalised |
| `eq:relax-descent-app` (A1:153), `≤ 0` | on the polydisc | `A_relax_descent_nonpos` [Settle.lean:116] (S) | one coordinate |
| `prop:relax-lyapunov` (A1:147), equality case | iff `z = u(D)` | `A_relax_descent_eq_iff` [Settle.lean:123] (S), needs `D ≠ 0`, `‖z‖ ≤ 1` | one coordinate |
| `prop:relax-lyapunov` (A1:147), forward invariance | `d\|z\|/dt = −\|z\| + cos α ≤ 0` on `\|z\| = 1` | `A_radial` [Settle.lean:164] (S): `Re(z̄(−z + u)) ≤ −‖z‖² + ‖z‖`; `A_radial_boundary` [Settle.lean:172]: `≤ 0` when `‖z‖ = 1` (stated for `d\|z\|²/dt`) | one coordinate |
| `prop:relax-lyapunov` (A1:147), convergence | LaSalle on the polydisc | `N` tag `[3] prop:relax-lyapunov` [NotFormalised.lean:24] | not formalised |
| `rem:modulus` (A1:170), triangle inequality gives `1 − \|z'\| ≥ (1−Δt)(1 − \|z\|)` | opposite of contraction | `A_modulus_deficit_lower` [Settle.lean:68] (S) | one coordinate |
| `eq:modulus-identity-app` (A1:172) | `\|z'\|² = (1−Δt)²\|z\|² + Δt² + 2Δt(1−Δt)\|z\| cos α` | `A_modulus_identity` [Settle.lean:49] (S), with `\|z\| cos α` written `Re(conj z * u)` | one coordinate |
| `rem:modulus` (A1:170), example `Δt = ½, z = 1, u = −1 ⇒ z' = 0` | | `A_modulus_counterexample` [Settle.lean:61] (S) | exact |
| `rem:modulus` (A1:170), `α = 0 ⇒ 1 − \|z'\| = (1−Δt)(1 − \|z\|)` | exact rate at alignment | `A_modulus_aligned` [Settle.lean:81] (S), alignment as `Re(conj z * u) = ‖z‖` | one coordinate |
| `rem:modulus` (A1:170), rate `1 − Δt + O(α²)` by continuity | | not formalised | not formalised |
| `rem:init` (A1:180) | zero init kills hidden drives; `u(0)` undefined | `A_init_zero_drive` [Settle.lean:319] (S): drive at `z = 0` is `0` and `uproj 0 = 0` (Lean's convention, the "preferred phase" of the remark); the `D_L = (β/d) y` clause not stated | one coordinate |
| `rem:integrators` (A1:184), "leaves the torus" | convex combination | consequence of `A_modulus_identity` [Settle.lean:49]/`A_polydisc` [Settle.lean:35]; not restated | proof step |
| `rem:integrators` (A1:184), projected Euler fixed points, Hessian `Λ(I − J)`, stability comparison | | `N` tag `[3] rem:integrators` [NotFormalised.lean:28] | not formalised |
| `rem:convergence-caveat` (A1:190), exact quadratic expansion of `Φ` | `Φ(z + Δt v) = Φ + Δt⟨∇Φ, v⟩ + ½Δt²⟨v, ∇²Φ v⟩` | taken as the shape of the expression in `A_step_descent` [Settle.lean:266] (S) | hypothesis |
| `rem:convergence-caveat` (A1:190), `‖v‖² ≤ 2 Σ (1 − \|z\| cos α)` | | `A_step_v_bound` [Settle.lean:254] (S) | one coordinate |
| `rem:convergence-caveat` (A1:190), `−⟨∇Φ, v⟩ = Σ \|D\| (1 − \|z\| cos α)` | | `A_relax_descent_identity` [Settle.lean:98] (S) | one coordinate |
| `eq:step-bound-app` (A1:192) | `Δt ≤ δ/M ⇒ Φ(z^{k+1}) ≤ Φ(z^k)` | `A_step_descent` [Settle.lean:266] (S): `dt · M ≤ δ`, `δ ≤ \|D_i\|`, `a_i ≥ 0` ⇒ `−dt Σ d_i a_i + (dt²/2)(M · 2Σ a_i) ≤ 0`; `M = ‖∇²Φ‖` is an abstract constant | exact on the abstracted inequality |
| `rem:convergence-caveat` (A1:190), discrete LaSalle | convergence of the iteration | `N` tag `[3] rem:convergence-caveat` [NotFormalised.lean:32] | not formalised |
| `rem:no-decay-inside` (A1:198) | the scheme `u(−z + D)` needs `\|D\| > 1` | — | not formalised (untagged) |
| `eq:soft-project-app` (A1:204) | `u_ε(g) = g/√(\|g\|² + ε²)` | `usoft ε g := g / √(‖g‖² + ε²)` (P) | exact |
| `rem:soft` (A1:202), equivariance `u_ε(e^{iφ} g) = e^{iφ} u_ε(g)` | | `usoft_rot` [Projection.lean:242] (P) | exact |
| `rem:soft` (A1:202), `u_ε(0) = 0` continuous | | `usoft_zero` [Projection.lean:238] (P) | exact |
| `rem:soft` (A1:202), softened fixed points have `\|z\| < 1` | | `usoft_norm_lt` [Projection.lean:229] (P; its `prop:B-soft` tag was cut with that proposition on 2026-12-01) | exact |
| `rem:soft` (A1:202), `prop:ep` not established for `ε > 0` | negative statement | — | not formalised |

### §A.5 The fixed-point map and its probes (`app:nudged`)

| TeX | Says | Lean | Match |
|---|---|---|---|
| `eq:real-expansion-app` (A1:216) | `z*(β) = z° + β u₁ + β² u₂ + β³ u₃ + O(β⁴)` | the cubic polynomial `z0 + β*u1 + β^2*u2 + β^3*u3` is the model in `A_centered_difference` [Probe.lean:23], `A_onesided_difference` [Probe.lean:31], `A_centered_average` [Probe.lean:62] (Pr); the `O(β⁴)` tail and the IFT smoothness are not represented (`N` tag `[3] prop:regime` [NotFormalised.lean:36]) | model |
| "Static estimators", one-sided difference `= u₁ + β u₂ + O(β²)` | | `A_onesided_difference` [Probe.lean:31] (Pr): `= u1 + β u2 + β² u3` on the cubic model | model |
| `eq:centered-app` (A1:223) | `(z*(β) − z*(−β))/2β = u₁ + β² u₃ + O(β⁴)` | `A_centered_difference` [Probe.lean:23] (Pr): `= u1 + β² u3` on the cubic model | model |
| "From two phases to a continuous probe" (square wave) | | — | not formalised |
| `eq:centered-average-app` (A1:232), weight form `∫ w(β) (…) dβ`, `∫ w = 1` | | `N` tag `[3] prop:centered-average` [NotFormalised.lean:40] | not formalised |
| `prop:centered-average` (A1:230), consequence `(2/ε)⟨z cos⟩ = u₁ + ¾ε² u₃ + O(ε⁴)` | | `A_centered_average` [Probe.lean:62] (Pr): `∫₀^{2π} z*(ε cos φ) cos φ dφ = π(ε u1 + ¾ ε³ u3)`; `A_centered_average_normalised` [Probe.lean:91]: `(2/ε)(1/2π)∫ … = u1 + ¾ ε² u3`, one real coordinate, cubic model | model |
| proof: `⟨cos²⟩ = ½`, `⟨cos⁴⟩ = ⅜` | | `integral_cos_sq_zero_two_pi` [Probe.lean:41] (`= π`), `integral_cos_fourth_zero_two_pi` [Probe.lean:51] (`= 3π/4`), with `integral_cos_zero_two_pi` [Probe.lean:38], `integral_cos_cube_zero_two_pi` [Probe.lean:45] (`= 0`) (Pr) | exact |
| `eq:cosine-response-app` (A1:252) | `z − z° ≈ ε u₁ cos` | the `β u1` term of the model above; not stated separately | model |

#### §A.5.1 Complex nudges (`app:nonholo`)

| TeX | Says | Lean | Match |
|---|---|---|---|
| `eq:linearized-map-app` (A1:260) | `z* = z° + aβ + b β̄ + O(\|β\|²)` | the linear model `z0 + a*β + b*conj β` in `A_ab` [Probe.lean:106], `A_contour` [Probe.lean:144], `A_contour_discrete` [Probe.lean:194] (Pr); remainder not represented | model |
| `eq:real-derivative-app` (A1:267) | `u₁ = a + b` | not stated (for real `β`, `aβ + bβ̄ = (a+b)β` is definitional); `a + b` is the quantity `A_ab` [Probe.lean:106] evaluates | definition |
| `rem:maxmod` (A1:271) | maximum modulus argument | — | not formalised (untagged) |
| `prop:ab` (A1:275) | `b = −(z°)² ā`, `\|b\| = \|a\|`, `a + b = 2i z° Im(z̄° a)` | `A_ab` [Probe.lean:106] (Pr), hypothesis `htan : ∀ β, Re(conj z0 · (aβ + b conj β)) = 0` is the "first variation is tangent" sentence of the proof | exact (one oscillator) |
| `prop:contour` (A1:282), Cauchy form | `(1/2πi)∮ f β⁻² dβ = a + O(r)` | `A_contour` [Probe.lean:144] (Pr): `= a` exactly on the linear model | model |
| proof: `∮β⁻² = 0`, `∮β·β⁻² = 2πi`, `∮β̄ β⁻² = r²∮β⁻³ = 0` | | inside `A_contour` [Probe.lean:144]'s proof (`circleIntegral.integral_sub_zpow_of_ne`, `integral_sub_inv_of_mem_ball`) | proof step |
| `prop:contour` (A1:282), N-point form `(1/Nr) Σ f(r e^{iφₙ}) e^{−iφₙ}` | | `A_contour_discrete` [Probe.lean:194] (Pr): `= a` for `N ≥ 3` (finding: fails at `N = 2`) | model, hypothesis `3 ≤ N` added |
| `eq:complex-probe-app` (A1:290), `tab:probes-app` | sidebands at `±ω_p` | — | not formalised |

### §A.6 Loss gradient via lock-in (`app:lockin`)

| TeX | Says | Lean | Match |
|---|---|---|---|
| `prop:ep` (A1:313) hypothesis "smooth family of aligned equilibria on the torus" | | `hz : ContDiff ℝ 2 zs` and `hstat : ∀ p v, fderiv ℝ (Phi E C p) (zs p) (fderiv ℝ zs p v) = 0` (E). `hstat` is the proof's sentence "both inner products vanish"; the torus is the paper's reason for it and does not appear in Lean | hypothesis |
| `eq:ep-theorem-app` (A1:315), first equality | `∂𝓛/∂W = d/dβ ∂E/∂W(z*(β))` at `0` | `A_ep` [EP.lean:141] (E): `deriv (fun W => C (zs (W,0))) W0 = deriv (fun β => fderiv ℝ E (W0, zs (W0,β)) (1,0)) 0`; note the right side is the **frozen-state** partial `∂_W E` (finding 5) | exact, one weight direction |
| `eq:ep-theorem-app` (A1:315), limit form | difference quotient | definition of `deriv`; not restated | definition |
| proof: `∂F/∂β = C(z*) + ⟨∇Φ, ∂z*/∂β⟩` → `= C(z*)` | | `hasFDerivAt_Fval` [EP.lean:52], `Fval_deriv_beta` [EP.lean:73] (E) | proof step / exact |
| proof: `∂F/∂W = ∂E/∂W(z*) + ⟨∇Φ, ∂z*/∂W⟩` → `= ∂E/∂W(z*)` | | `Fval_deriv_W` [EP.lean:88] (E) | exact |
| proof: `F` is `C²`, mixed partials commute | | `Fval_contDiff` [EP.lean:106], `deriv_fderiv_apply_left/right` (E), Mathlib `ContDiffAt.isSymmSndFDerivAt` | exact |
| `eq:hebbian-app` (A1:326) | `∂E/∂W_ℓ = −Re(z_ℓ z_{ℓ−1}ᴴ) = −H_ℓ` | `A_hebbian_weight_derivative` [EP.lean:181] (E): slope of `w ↦ −Re(w · z_i conj z'_j + c)` is `−Re(z_i conj z'_j)` | one coordinate |
| `eq:hebbian-app` (A1:326), `(H_ℓ)_{ij} = cos(θ_i − θ_j)` | | not stated | not formalised |
| `eq:ep-gradient-app` (A1:331) | `∂𝓛/∂W = −Re(u₁ z°ᴴ + z° u₁ᴴ)` | `A_hebbian_derivative` [EP.lean:160] (E): `d/dβ Re(z(β) conj w(β)) = Re(u conj w + z conj v)`; the assembly with `A_ep` [EP.lean:141] and the sign, and `a₀ = b₀ = 0`, are not restated | one coordinate / composition |
| `eq:time-average-app` (A1:338) | `⟨f⟩_T = (1/T)∫₀ᵀ f`, `T = 2πn/ω` | the prefactor and bounds of `A_lockin_average` [Probe.lean:246] (Pr) | definition |
| `eq:hebbian-oscillation-app` (A1:342) | `H = H° + ε H′ cos + ε² R(t) + O(ε³)`, `R` at DC and `2ω` | the model `H0 + ε H1 cos(ωt) + ε²(R0 + R2 cos(2ωt))` in `A_lockin_average` [Probe.lean:246] (Pr); `O(ε³)` not represented | model |
| `eq:lockin-average-app` (A1:346) | `⟨H cos⟩_T = (ε/2) H′ + O(ε³)` | `A_lockin_average` [Probe.lean:246] (Pr): `= ε H1 / 2` over `n ≥ 1` periods | model |
| `eq:lockin-gradient-app` (A1:350) (boxed) | `∂𝓛/∂W = −(2/ε)⟨Re(z zᴴ) cos⟩ + O(ε²) + O((ω/κ)²)` | composition of `A_ep` [EP.lean:141], `A_hebbian_derivative` [EP.lean:160], `A_lockin_average` [Probe.lean:246]; the two error terms are outside the models | composition |
| remarks "Other parameters", "Locality" | | — | not formalised |

### §A.7 Hypotheses and operating regime (`app:regime`)

| TeX | Says | Lean | Match |
|---|---|---|---|
| `prop:regime` (A1:369) | validity with error `O(ε²) + O((ω/κ)²)` under (H1)–(H5) | `N` tag `[3] prop:regime` [NotFormalised.lean:36] (IFT for H2, Tikhonov/Grönwall for H4) | not formalised |
| (H1) symmetric feedback | | the `Wᵀ` shape in `B_drive_diff` [Transfer.lean:24] (T) | definition |
| (H2) non-degenerate equilibrium, IFT | | not formalised; `hz : ContDiff ℝ 2 zs` in `A_ep` [EP.lean:141] is what it would deliver | hypothesis |
| (H3) one basin, no drive crosses zero | | — | not formalised |
| (H4) adiabatic, `z = z*(β(t)) + O(εω/κ)` | | not formalised | not formalised |
| (H5) integer periods, warm-up, DC subtracted | | integer periods = `n : ℕ`, `0 < n` in `A_lockin_average` [Probe.lean:246] (Pr) | hypothesis |
| proof sketch / paragraph "Adiabaticity (H4)": `χ(ω) = χ(0)/(1 + iω/κ)`, in-phase `χ(0)/(1 + (ω/κ)²)`, lag in quadrature | | `A_single_mode` [Probe.lean:297] (Pr): real and imaginary parts of `χ0 / (1 + x i)` with `x = ω/κ` | exact |
| `prop:regime` proof sketch, tracking step (formerly `rem:tracking-status`; folded in 2026-11-12) | single-mode computation shows the lag is in quadrature | `A_single_mode` [Probe.lean:297] (Pr) | exact |
| paragraphs (H2), (H3), (H5) | failure modes | — | not formalised |

### §A.8 Rotating frame (`app:frame`)

| TeX | Says | Lean | Match |
|---|---|---|---|
| `eq:lab-update-app` (A1:402) | `ζ^{k+1} = e^{iωΔt}[(1−Δt) ζ^k + Δt u(D(ζ^k; x_k, y_k))]` | the left side of `A_frame_step` [Settle.lean:284] (S): `w1 * ((1−dt)(w z_i) + dt · uproj (D (w z) i))`, `w = e^{iωkΔt}`, `w1 = e^{iωΔt}`; rotated input/target are inside `D (fun j => w * z j)` | exact |
| proof: drive covariant under common rotation "because `W` is real" | | hypothesis `hD` of `A_frame_step` [Settle.lean:284]; not derived from `W` real | hypothesis |
| proof: projector equivariant `u(e^{iφ} g) = e^{iφ} u(g)` | | `uproj_rot` [Projection.lean:131] (P) | exact |
| `prop:frame` (A1:407), `ζ^{(k)} = e^{iωkΔt} z^{(k)}` obeys `eq:settle-app` | | `A_frame_step` [Settle.lean:284] (S): one step; the induction over `k` is immediate and not restated | exact (one step) |
| `prop:frame` (A1:407), Hebbian identical in both frames | `Re(ζ ζ′ᴴ) = Re(z z′ᴴ)` | `A_frame_hebbian` [Settle.lean:309] (S): `(w z_i) conj(w z_j) = z_i conj z_j` for `\|w\| = 1` | one coordinate |
| detuning paragraph, remark "Per-oscillator dynamics" | | — | not formalised |

---

## Note B — `A2_bp_ep_transfer.tex` (revised 2026-12-01)

Supplementary Proof B was cut to Supplementary Note B on 2026-12-01 (framing note:
`temp/ICRC-LIEP-manuscript/revision/2026-12-01_proofB_framing.md`). This section follows the revised note; the
table after it lists the statements that were removed and what became of their Lean declarations. `(A2:line)` is the
line of the `\label` in `temp/ICRC-LIEP-manuscript/A2_bp_ep_transfer.tex` as of 2026-12-01 (snapshot:
`tex/A2_bp_ep_transfer.tex`; the pre-revision text is `tex/A2_bp_ep_transfer_v1_2026-11-30.tex`).

### §B.1 Setup

| TeX | Says | Lean | Match |
|---|---|---|---|
| `eq:B-ff` (A2:141) | `z₀ = x`, `z_ℓ = u(W_ℓ z_{ℓ−1} + b_ℓ)` | `ffState` [Projection.lean:187] (P): `\| 0 => x \| ℓ+1 => fun i => uproj (f ℓ (ffState …) i)`, `f ℓ` any map (the affine `W z + b` is a special case) | exact (generalised) |
| `eq:B-settle` (A2:153) | `F(z)_ℓ = u(g_ℓ)`, `g_ℓ = W z_{ℓ−1} + Wᵀ z_{ℓ+1} + b` | `g` as `W z₀ + Wt z₂ + b` with bounded linear `W`, `Wt` in `B_drive_diff` [Transfer.lean:24] (T); the projection step is `uproj (gs i)` in `B_recursion_step` [Transfer.lean:95] | definition |
| damped iteration has the fixed points of `F`; zero initial state | | — (Proof A, `prop:fixed-points`; the vector form `B_finite_fixed_points` [Transfer.lean:326] is no longer tagged for Note B) | not formalised here |
| `eq:B-delta` (A2:173) | `δ_ℓ`, `e_ℓ = ‖δ_ℓ‖`, `δ̂_ℓ = e_ℓ/√d_ℓ` | the expression `√(Σ‖z′ i − z i‖²)/√d` in `B_margin_shift_codebook` [Transfer.lean:430], `B_margin_shift` [Transfer.lean:242]; `e1 e2` in `B_perturbation_two` [Transfer.lean:121]; range `[0,2]` and the cosine-similarity identity not stated | definition |
| `eq:B-margin` (A2:187), logit | `logit_j = Re⟨c_j, z⟩/d_L` | `logit` [Transfer.lean:180] (T): `(Σ i, conj (c i) * z i).re / d` | exact |
| `eq:B-margin` (A2:187), margin | `γ = logit_y − max_{j≠y} logit_j` | `margin` [Transfer.lean:220] (T): `logit (c y) z − S.sup' hS (fun j => logit (c j) z)`, `S` the nonempty competitor set | exact |
| "correct iff `γ > 0`" | | the filter `0 < γ i` in `B_acc_at_risk` [Transfer.lean:497], `B_lost_le_at_risk` [Transfer.lean:484] (T) | definition |

### §B.2 Measurements

| TeX | Says | Lean | Match |
|---|---|---|---|
| `tab:B-constants` (A2:222) and the three facts read from it | measurements | — | not formalised (measurement) |

### §B.3 A margin criterion

| TeX | Says | Lean | Match |
|---|---|---|---|
| `eq:B-pairshift` (A2:284) | `\|Re⟨c_y − c_j, z′ − z⟩\|/d_L ≤ (‖c_y − c_j‖/√d_L)·δ̂` | `B_pair_shift` [Transfer.lean:402] (T) for any vector `a` in place of `c_y − c_j`; `logit_sub` [Transfer.lean:390] identifies `logit (c_y − c_j)` with the difference of the two logits | exact |
| `lem:B-margin-shift` (A2:270), general `χ` | margin moves by `≤ χ δ̂` when `‖c_y − c_j‖ ≤ χ√d_L` for all competitors | `B_margin_shift_codebook` [Transfer.lean:430] (T), hypothesis `hχ : ∀ j ∈ S, √(Σ‖c y i − c j i‖²) ≤ χ * √d`; no hypothesis on the states | exact |
| `lem:B-margin-shift` (A2:270), "`χ = 2` is always admissible" | | `B_code_dist_le_two` [Transfer.lean:465] (T): unit-modulus entries ⇒ `√(Σ‖c i − c′ i‖²) ≤ 2√d` | exact |
| `eq:B-logitshift` (A2:296) | each logit moves by `≤ δ̂` | `B_logit_shift` [Transfer.lean:185] (T), hypothesis `hc : ∀ i, ‖c i‖ = 1`; the resulting constant-2 lemma is `B_margin_shift` [Transfer.lean:242] via `sup'_sub_sup'_le` [Transfer.lean:225] | exact |
| `rem:B-codebook` (A2:303) | `χ² = 2 + (√5 − 1)/128` for the codebook of the measurements | `N` tag `[3] rem:B-codebook` [NotFormalised.lean:47] | not formalised |
| `prop:B-acc-exact` (A2:323), lost samples | a sample correct under `z^ff` and not under `z*` has `0 < γ_i ≤ χ δ̂_i` | `B_lost_le_at_risk` [Transfer.lean:484] (T): cardinality form, with an abstract per-sample displacement bound `t i` and `h : \|γs i − γ i\| ≤ t i` (which `B_margin_shift_codebook` [Transfer.lean:430] supplies with `t i = χ δ̂_i`; not composed) | exact (given `h`) |
| `eq:B-accexact` (A2:329) | `acc_EP ≥ acc_BP − (1/N)#{0 < γ_i ≤ χ δ̂_i}` | `B_acc_at_risk` [Transfer.lean:497] (T), same `t i`; the case `t i = 2 δ̂_i` is `B_acc_exact` [Transfer.lean:284] with `B_acc_exact_count` [Transfer.lean:265] as its integer form | exact (given `h`) |
| `rem:B-why` (A2:343) | what the count is; numbers | — | not formalised (narrative, measurement) |

### §B.4 What the weights control

| TeX | Says | Lean | Match |
|---|---|---|---|
| proof, first line `u(cg) = u(g)` | | `uproj_mul_pos` [Projection.lean:123] (P) | exact |
| `prop:B-scale` (A2:378) (i) | `z^ff` unchanged under per-layer `c_ℓ > 0` | `B_scale_ff` [Projection.lean:194] (P): `ffState (fun ℓ z i => c ℓ * f ℓ z i) x = ffState f x` | exact |
| `eq:B-ratio` (A2:385) / (ii) | drive depends on `c_{ℓ+1}/c_ℓ` only | `B_scale_settle` [Projection.lean:209] (P): `u(c x + c′ y) = u(x + (c′/c) y)`; `B_scale_settle_eq` [Projection.lean:218]: equal `c` ⇒ `u(x + y)` | exact (one entry) |
| `prop:B-scale` (A2:378) (iii)(a), (b) | common rescaling leaves the deviation unchanged; `c_ℓ = η^{ℓ−1}` multiplies every feedback term by `η` | (a) is (i) with `B_scale_settle_eq` [Projection.lean:218]; (b) is (i) with `B_scale_settle` [Projection.lean:209] at `c′/c = η`; not restated | composition |
| `rem:B-knob` (A2:410) | narrative | — | not formalised |

### §B.5 Bounds on the state deviation

| TeX | Says | Lean | Match |
|---|---|---|---|
| `eq:B-sharp` (A2:435) | `\|u(a) − u(b)\| ≤ 2\|a − b\|/(\|a\| + \|b\|)` | `B_unit` [Projection.lean:147] (P) on `ℂ`; `B_unit_general` [Projection.lean:48] (P) on any real inner product space, multiplied-out form | exact |
| `lem:B-unit` (A2:433), `\|a\|,\|b\| ≥ μ ⇒ ≤ \|a − b\|/μ` | | `B_unit_mu` [Projection.lean:153], `B_unit_general_mu` [Projection.lean:88] (P) | exact |
| `eq:B-vec` (A2:442) | `‖u(a) − u(b)‖₂ ≤ ‖a − b‖₂/μ` | `B_unit_vec` [Projection.lean:164] (P), squared: `Σ‖·‖² ≤ Σ‖a_i − b_i‖²/μ²` | exact (squared) |
| proof via the angle `θ` | | replaced inside `B_unit_general` [Projection.lean:48]'s proof by the identity `4‖a−b‖² − (‖a‖+‖b‖)²‖u(a)−u(b)‖² = 2(‖a‖‖b‖ + ⟨a,b⟩)(‖a‖−‖b‖)²`; no angle is used | proof step |
| (in Lean, no longer stated in the note) equality at `\|a\| = \|b\|`, the bound by `2`, `2√d` | | `B_unit_general_eq` [Projection.lean:71], `B_unit_two` [Projection.lean:158], `B_unit_general_two` [Projection.lean:98], `B_unit_vec_two` [Projection.lean:175] (P); still tagged `lem:B-unit` | exact |
| `eq:B-mu` (A2:463) | `μ_ℓ = min_j min(\|g^ff\|, \|g*\|)` | hypotheses `hgs`, `hgff` of `B_recursion_step` [Transfer.lean:95] (T) | hypothesis |
| `eq:B-loopgain` (A2:467) | `G = [[0, ρ₂/μ₁],[ρ₂/μ₂, 0]]`, `ρ(G) = √(G₁₂G₂₁)` | `B_loopgain_charpoly` [Transfer.lean:134] (charpoly `X² − ab`), `B_loopgain_eigen` [Transfer.lean:142] (`λ² = ab`), `B_loopgain_eigenvector` [Transfer.lean:166] (eigenvector `(√a, √b)` at `√(ab)`) (T) | exact |
| `eq:B-argdiff` (A2:491) | `g₁* − g₁^ff = W₂ᵀδ₂ + W₂ᵀz₂^ff`, `g₂* − g₂^ff = W₂δ₁`, biases cancel | `B_drive_diff` [Transfer.lean:24] (T) is the norm bound of such a difference, `b` on both sides; the split of `W₂ᵀ z₂*` is not restated | proof step |
| `eq:B-recursion` (A2:477) | `e₁ ≤ G₁₂ e₂ + s₁`, `e₂ ≤ G₂₁ e₁` | first step `e_ℓ ≤ ‖g* − g^ff‖/μ_ℓ`: `B_recursion_step` [Transfer.lean:95] (T, squared); the triangle inequality: `B_drive_diff` [Transfer.lean:24]; the two inequalities enter `B_perturbation_two` [Transfer.lean:121] as `h1`, `h2` (assembly in words) | composition |
| `eq:B-mainbound` (A2:481) / `thm:B-perturbation` (A2:474) | `ρ(G) < 1 ⇒ e₁ ≤ s₁/(1 − ρ(G)²)`, `e₂ ≤ G₂₁s₁/(1 − ρ(G)²)` | `B_perturbation_two` [Transfer.lean:121] (T): from `h1 : e1 ≤ g12 * e2 + s1`, `h2 : e2 ≤ g21 * e1 + s2`, `hρ : g12 * g21 < 1`; the note is the case `s2 = 0`, `ρ(G)² = g12 * g21` | exact (`s₂ = 0`) |
| `rem:B-verdict` (A2:505) | `ρ(G) = 359`; a posteriori; scale | — | not formalised (measurement, narrative) |
| `eq:B-atten-consts` (A2:531) | `m₁`, `m₂`, `ν`, `r` | the reals `m`, `ν`, `r` of `B_atten_hidden` [Transfer.lean:532], `B_atten_output` [Transfer.lean:558] with their defining inequalities as hypotheses | hypothesis |
| `eq:B-atten-hidden` (A2:542), first bound (Step 1) | `ην < m₁ ⇒ e₁ ≤ ηρ₂√d₂/(m₁ − ην)` | `B_atten_hidden` [Transfer.lean:532] (T), squared, with `f = W₂ᵀz₂*`: `hm : m ≤ ‖g i‖`, `hf : ‖f i‖ ≤ ν`, `hΦ : Σ‖f i‖² ≤ Φ²` (`Φ = ρ₂√d₂`), `hsmall : η * ν < m`; built on `B_unit_vec_floor` [Transfer.lean:512] | hypothesis (the two bounds on `f`) |
| `eq:B-atten-hidden` (A2:542), second bound (Step 2) | `rE₁ < m₂ ⇒ e₂ ≤ ρ₂E₁/(m₂ − rE₁)` | `B_atten_output` [Transfer.lean:558] (T), squared, with `h = W₂δ₁`: `hh : ‖h k‖ ≤ r * E`, `hρ : Σ‖h k‖² ≤ (ρ * E)²`, `hsmall : r * E < m`; the factor `η` is removed by `uproj_mul_pos` [Projection.lean:123] | hypothesis (the two bounds on `h`) |
| `prop:B-atten` (A2:538), chaining and Step 3 | Step 1's bound is the `E` of Step 2; both conditions hold for small `η` | `N` tag `[3] prop:B-atten` [NotFormalised.lean:51] | not formalised |
| `rem:B-atten` (A2:572), `tab:B-atten` (A2:595) | narrative, measurement | — | not formalised |

### §B.6–B.7 Depth and width; summary

| TeX | Says | Lean | Match |
|---|---|---|---|
| `tab:B-scaling` (A2:633), `rem:B-depthscale` (A2:654), `rem:B-widthscale` (A2:671) | measurements | — | not formalised |
| `sec:B-summary` (A2:684) | | — | — |

### Removed from the note on 2026-12-01

The statements below are no longer in `A2_bp_ep_transfer.tex`. Their Lean declarations still build; the status tag of
each was replaced in place by `-- [cut 2026-12-01] <label>`, so `check.jl` no longer counts them, and no line of
`Transfer.lean` or `Projection.lean` moved (Proof A's locators are unchanged).

| Removed TeX statement | Lean declaration | Now |
|---|---|---|
| `lem:B-contraction` (contraction on a drive-separated set), `eq:B-percomp`, `eq:B-kappaF` | `B_sum_sq_mono` [Transfer.lean:38], `B_contraction_banach` [Transfer.lean:47] | cut marker. `B_drive_diff` [Transfer.lean:24], formerly tagged `lem:B-contraction`, is retagged `thm:B-perturbation`, which uses it |
| `eq:B-chain`, `rem:B-depth` (chain matrix) | `B_chain_eigen` [Transfer.lean:76], `B_depth_values` [Transfer.lean:63] | cut marker; the `[3] eq:B-chain` entry of `NotFormalised.lean` removed |
| `thm:B-perturbation` at general depth (`eq:B-G`, Neumann step) | `B_perturbation_linear` [Transfer.lean:104] | cut marker; the `[3] thm:B-perturbation` entry removed (the two-layer theorem has no unformalised step) |
| `cor:B-scalar`, `rem:B-scaling`, `rem:B-bias`, `rem:B-diff` | — (never formalised, or covered by `B_drive_diff`) | the `[3] cor:B-scalar` entry removed |
| (A4), `thm:B-accuracy`, `rem:B-markov`, `rem:B-persample` | `B_accuracy` [Transfer.lean:300] | cut marker |
| `lem:B-finite`, `rem:B-finite-set`, `rem:B-nodiscr` | `B_finite_fixed_points` [Transfer.lean:326], `B_finite_rate` [Transfer.lean:355] | cut marker; both are still cited from Proof A (`eq:settle-app`, "vector form") and are listed below among the declarations without a label of their own |
| `prop:B-soft`, `rem:B-softcaution`, `eq:B-softproj` | `usoft_norm_lt` [Projection.lean:229], `usoft_lipschitz` [Projection.lean:260], `usoft_sharp` [Projection.lean:299], `usoft_sharp_limit` [Projection.lean:307] | cut marker; `usoft_norm_lt` is still cited from Proof A (`rem:soft`) |
| `rem:B-nodepth`, `rem:B-diagnostic`, `rem:B-sweepcaveat`, figures `fig:B-projection`, `fig:B-chain` | — | — |

---

## Lean declarations without a TeX label of their own

Helper lemmas the tagged theorems use; worth reading only to confirm the definitions.

| Lean | File | Role |
|---|---|---|
| `unitProj` [Projection.lean:33], `unitProj_norm` [Projection.lean:35], `unitProj_norm_le` [Projection.lean:38] | P | `g ↦ ‖g‖⁻¹ • g` on any real inner product space; unit norm for `g ≠ 0`, `0 ↦ 0` |
| `uproj_eq_unitProj` [Projection.lean:109], `uproj_norm` [Projection.lean:112], `uproj_norm_le` [Projection.lean:115] | P | the complex `u` is the inner-product-space one |
| `usoft_eq_unitProj_fst` [Projection.lean:249] | P | `u_ε(g) = (unitProj (g, ε)).1` in `WithLp 2 (ℂ × ℝ)` |
| `integral_cos_zero_two_pi` [Probe.lean:38], `_sq_`, `_cube_`, `_fourth_` | Pr | `∫₀^{2π} cosⁿ = 0, π, 0, 3π/4` |
| `hasFDerivAt_Phi` [EP.lean:36], `hasFDerivAt_Fval` [EP.lean:52], `Fval_deriv_beta` [EP.lean:73], `Fval_deriv_W` [EP.lean:88], `Fval_contDiff` [EP.lean:106], `deriv_fderiv_apply_left` [EP.lean:114], `deriv_fderiv_apply_right` [EP.lean:126] | E | the steps of `prop:ep`'s proof |
| `sup'_sub_sup'_le` [Transfer.lean:225] | T | a finite max moves by at most the largest pointwise move |
| `logit_sub` [Transfer.lean:390] | T | the logit is additive in the code; used by `B_margin_shift_codebook` |
| `B_finite_fixed_points` [Transfer.lean:326], `B_finite_rate` [Transfer.lean:355] | T | fixed points and rate of the damped map on a normed space; tagged `lem:B-finite` until that lemma was cut from Note B (2026-12-01); cited from Proof A's `eq:settle-app` as the vector form |
| `usoft_norm_lt` [Projection.lean:229] | P | `\|u_ε\| < 1`; tagged `prop:B-soft` until it was cut from Note B (2026-12-01); cited from Proof A's `rem:soft` |

## Where to look first

The rows whose Match is **hypothesis** or **model** are where the Lean statement and the TeX differ by design. In order of weight:

1. `prop:B-atten`: the three norm inequalities for `W₂` are hypotheses of `B_atten_hidden` [Transfer.lean:532] and `B_atten_output` [Transfer.lean:558], and the two steps are chained in the text, not in Lean.
2. `eq:B-recursion`: the two inequalities are hypotheses `h1`, `h2` of `B_perturbation_two` [Transfer.lean:121], assembled in words from `B_recursion_step` [Transfer.lean:95] and `B_drive_diff` [Transfer.lean:24].
3. `prop:ep`'s stationarity `hstat`: the torus argument of the written proof is replaced by the hypothesis it establishes.
4. `rem:B-codebook`: the codebook constant `χ = 1.4176…` is derived in the text only; Lean has `χ ≤ 2`.
5. `A_frame_step` [Settle.lean:284]'s `hD`: the drive's rotation covariance is assumed, not derived from `W` real.
6. The Taylor/Fourier models in `Probe.lean`: every `O(·)` remainder of §A.5–A.6 is absent; the identities are exact on the truncated model.
