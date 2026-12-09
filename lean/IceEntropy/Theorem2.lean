import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic

/-!
# Theorem 2 (2A & 2B): 3D-to-2D Bilayer Schur Reduction and Convex-Dual Upper Bound

This file formally verifies both stages of Theorem 2B (and Theorem 2A as a special case):
1. **Stage 1 (Exact 3D → 2D Schur Reduction)**: Under `M y x = M (P x) (P y)` with `P`
   involutive, any strictly positive `P`-even vector `v` (`v (P x) = v x > 0`, e.g.,
   `v(σ) = exp(H_eff(σ))`) with row-sum bound `∑_y M x y * v y ≤ B * v x` certifies the
   full ℓ² operator-norm bound `‖M‖₂ ≤ B` (and spectral radius `ρ(M) ≤ B`).
2. **Stage 2 (Arbitrary-`σ_bot` Infinite-Volume Convex-Dual Upper Bound)**:
   - Exact torus telescoping `∑_{r : G} (ψ(r) - ψ(r + t)) = 0` on any finite additive group `G`,
     preserved under arbitrary group automorphisms (pure-translation shifts and `G`-conjugates).
   - Chain-rule normalization: any sequential product of normalized local conditional
     distributions along any ordering of sites defines a normalized global distribution (`∑ q = 1`).
   - Free-energy / Gibbs convex-dual upper bound: for any convex combination of normalized
     distributions `q_k` and any zero-sum identity `Φ`, a pointwise upper bound `M` on
     `-∑_k α_k log q_k(ω) + E(ω) + Φ(ω)` certifies `log(∑_ω exp(E(ω))) ≤ M`.
-/

open Finset BigOperators

namespace IceEntropy.Theorem2

/-! ## Stage 1: Exact 3D → 2D Schur Spectral Reduction -/

section Stage1

variable {α : Type*} [Fintype α]

/-- **Stage 1 (Schur Spectral Test)**: If `M ≥ 0` satisfies `M y x = M (P x) (P y)` for an
involution `P`, and `v > 0` is `P`-even (`v (P x) = v x`) with `(M v)(x) ≤ B * v(x)` for all `x`
(`B ≥ 0`), then `‖M u‖₂² ≤ B² ‖u‖₂²` for every vector `u : α → ℝ`. -/
theorem thm2_schur_spectral_bound
    (M : α → α → ℝ) (P : α → α) (v : α → ℝ) (B : ℝ)
    (hM : ∀ x y, 0 ≤ M x y)
    (hP : Function.Involutive P)
    (hAdj : ∀ x y, M y x = M (P x) (P y))
    (hv_pos : ∀ x, 0 < v x)
    (hv_even : ∀ x, v (P x) = v x)
    (hB : 0 ≤ B)
    (hRow : ∀ x, ∑ y : α, M x y * v y ≤ B * v x) :
    ∀ u : α → ℝ, ∑ x : α, (∑ y : α, M x y * u y) ^ 2 ≤ B ^ 2 * ∑ y : α, (u y) ^ 2 := by
  -- First deduce the transposed bound: (Mᵀ v)(y) ≤ B * v(y)
  have hCol : ∀ y, ∑ x : α, M x y * v x ≤ B * v y := by
    intro y
    calc
      ∑ x : α, M x y * v x
          = ∑ x : α, M (P y) (P x) * v (P x) := by
            refine Finset.sum_congr rfl fun x _ => ?_
            rw [hAdj y x, hv_even x]
      _ = ∑ x : α, M (P y) x * v x :=
            Equiv.sum_comp hP.toPerm (fun x => M (P y) x * v x)
      _ ≤ B * v (P y) := hRow (P y)
      _ = B * v y := by rw [hv_even y]
  intro u
  -- Pointwise Cauchy–Schwarz in y with split √(M x y * v y) * (√(M x y / v y) * u y)
  have hCS : ∀ x : α, (∑ y : α, M x y * u y) ^ 2 ≤
      (∑ y : α, M x y * v y) * (∑ y : α, (M x y / v y) * (u y) ^ 2) := by
    intro x
    let a : α → ℝ := fun y => Real.sqrt (M x y * v y)
    let b : α → ℝ := fun y => Real.sqrt (M x y / v y) * u y
    have hprod : ∀ y : α, a y * b y = M x y * u y := by
      intro y
      dsimp only [a, b]
      have h1 : Real.sqrt (M x y * v y) * Real.sqrt (M x y / v y) = M x y := by
        rw [← Real.sqrt_mul (mul_nonneg (hM x y) (hv_pos y).le)]
        have hmul : (M x y * v y) * (M x y / v y) = M x y * M x y := by
          field_simp [(hv_pos y).ne']
        rw [hmul, Real.sqrt_mul_self (hM x y)]
      calc
        Real.sqrt (M x y * v y) * (Real.sqrt (M x y / v y) * u y)
            = (Real.sqrt (M x y * v y) * Real.sqrt (M x y / v y)) * u y := by ring
        _ = M x y * u y := by rw [h1]
    have ha2 : ∀ y : α, (a y) ^ 2 = M x y * v y := fun y =>
      Real.sq_sqrt (mul_nonneg (hM x y) (hv_pos y).le)
    have hb2 : ∀ y : α, (b y) ^ 2 = (M x y / v y) * (u y) ^ 2 := by
      intro y
      dsimp only [b]
      rw [mul_pow, Real.sq_sqrt (div_nonneg (hM x y) (hv_pos y).le)]
    have hraw := Finset.sum_mul_sq_le_sq_mul_sq (s := Finset.univ) a b
    simpa [hprod, ha2, hb2] using hraw
  -- Apply hRow to the first factor for each x, then swap sums and apply hCol
  have hStep1 : ∑ x : α, (∑ y : α, M x y * u y) ^ 2 ≤
      ∑ x : α, (B * v x) * (∑ y : α, (M x y / v y) * (u y) ^ 2) := by
    refine Finset.sum_le_sum fun x _ => ?_
    refine le_trans (hCS x) ?_
    refine mul_le_mul_of_nonneg_right (hRow x) ?_
    exact Finset.sum_nonneg fun y _ =>
      mul_nonneg (div_nonneg (hM x y) (hv_pos y).le) (sq_nonneg _)
  have hSwap : ∑ x : α, (B * v x) * (∑ y : α, (M x y / v y) * (u y) ^ 2) =
      B * ∑ y : α, ((u y) ^ 2 / v y) * (∑ x : α, M x y * v x) := by
    rw [Finset.mul_sum]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun y _ => Finset.sum_congr rfl fun x _ => ?_
    field_simp [(hv_pos y).ne']
  have hStep2 : B * ∑ y : α, ((u y) ^ 2 / v y) * (∑ x : α, M x y * v x) ≤
      B ^ 2 * ∑ y : α, (u y) ^ 2 := by
    have hinner : ∑ y : α, ((u y) ^ 2 / v y) * (∑ x : α, M x y * v x) ≤
        B * ∑ y : α, (u y) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun y _ => ?_
      have hmul := mul_le_mul_of_nonneg_left (hCol y)
        (div_nonneg (sq_nonneg (u y)) (hv_pos y).le)
      calc
        (u y) ^ 2 / v y * ∑ x : α, M x y * v x
            ≤ (u y) ^ 2 / v y * (B * v y) := hmul
        _ = B * (u y) ^ 2 := by field_simp [(hv_pos y).ne']
    calc
      B * ∑ y : α, ((u y) ^ 2 / v y) * (∑ x : α, M x y * v x)
          ≤ B * (B * ∑ y : α, (u y) ^ 2) := mul_le_mul_of_nonneg_left hinner hB
      _ = B ^ 2 * ∑ y : α, (u y) ^ 2 := by ring
  linarith

/-- **Stage 1 (Exponential Schur Potential Form)**: Setting `v(σ) = exp(H_eff(σ))` with
`P`-even `H_eff`, the tilted 2D bilayer partition function
`Z_2D(x) = ∑_y M x y * exp(H_eff(y) - H_eff(x))` equals `(M v)(x) / v(x)`, so
`B = max_x Z_2D(x)` certifies `‖M‖₂ ≤ B` and `ρ(M) ≤ B`. -/
theorem thm2_schur_exp_potential
    (M : α → α → ℝ) (P : α → α) (H_eff : α → ℝ) (B : ℝ)
    (hM : ∀ x y, 0 ≤ M x y)
    (hP : Function.Involutive P)
    (hAdj : ∀ x y, M y x = M (P x) (P y))
    (hHeven : ∀ x, H_eff (P x) = H_eff x)
    (hB : 0 ≤ B)
    (hZ : ∀ x, ∑ y : α, M x y * Real.exp (H_eff y - H_eff x) ≤ B) :
    ∀ u : α → ℝ, ∑ x : α, (∑ y : α, M x y * u y) ^ 2 ≤ B ^ 2 * ∑ y : α, (u y) ^ 2 := by
  let v : α → ℝ := fun x => Real.exp (H_eff x)
  have hv_pos : ∀ x, 0 < v x := fun x => Real.exp_pos _
  have hv_even : ∀ x, v (P x) = v x := fun x => by dsimp only [v]; rw [hHeven x]
  have hRow : ∀ x, ∑ y : α, M x y * v y ≤ B * v x := by
    intro x
    have hrewrite : ∑ y : α, M x y * v y =
        (∑ y : α, M x y * Real.exp (H_eff y - H_eff x)) * v x := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun y _ => ?_
      dsimp only [v]
      rw [mul_assoc, ← Real.exp_add, sub_add_cancel]
    rw [hrewrite]
    exact mul_le_mul_of_nonneg_right (hZ x) (hv_pos x).le
  exact thm2_schur_spectral_bound M P v B hM hP hAdj hv_pos hv_even hB hRow

/-- **Corollary (Spectral Radius Bound `ρ(M) ≤ B`)**: Any non-negative eigenvalue `ρ`
with a nonzero eigenvector `w` of `M` satisfies `ρ ≤ ‖M‖₂ ≤ B`. -/
theorem thm2_spectral_radius_le_norm
    (M : α → α → ℝ) (w : α → ℝ) (ρ B : ℝ)
    (hB : 0 ≤ B)
    (hw_nz : ∃ x, w x ≠ 0)
    (hEig : ∀ x, ∑ y : α, M x y * w y = ρ * w x)
    (hNorm : ∀ u : α → ℝ, ∑ x : α, (∑ y : α, M x y * u y) ^ 2 ≤ B ^ 2 * ∑ y : α, (u y) ^ 2) :
    ρ ≤ B := by
  have hN := hNorm w
  have hLHS : ∑ x : α, (∑ y : α, M x y * w y) ^ 2 = ρ ^ 2 * ∑ x : α, (w x) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [hEig x, mul_pow]
  rw [hLHS] at hN
  have hWpos : 0 < ∑ x : α, (w x) ^ 2 := by
    rcases hw_nz with ⟨x₀, hx₀⟩
    have hterm : 0 < (w x₀) ^ 2 := sq_pos_of_ne_zero hx₀
    have hnn : ∀ x ∈ (Finset.univ : Finset α), 0 ≤ (w x) ^ 2 := fun x _ => sq_nonneg _
    exact lt_of_lt_of_le hterm (Finset.single_le_sum hnn (Finset.mem_univ x₀))
  have hsq : ρ ^ 2 ≤ B ^ 2 := by
    nlinarith
  nlinarith

end Stage1

/-! ## Stage 2: Torus Telescoping, Chain-Rule Normalization, and Convex-Dual Upper Bound -/

section Stage2

/-- **Stage 2 Identity (ii) — Exact Torus Telescoping**: On any finite additive commutative
group `G` (e.g., the periodic `L_x × L_y` triangular torus `ZMod L_x × ZMod L_y`), every
pure-translation difference `ψ(r) - ψ(r + t)` sums identically to zero for EVERY configuration
(without assuming translation invariance of the probability measure or boundary spins). -/
theorem thm2_torus_telescoping
    {G : Type*} [AddCommGroup G] [Fintype G] (ψ : G → ℝ) (t : G) :
    ∑ r : G, (ψ r - ψ (r + t)) = 0 := by
  rw [Finset.sum_sub_distrib]
  have hshift : ∑ r : G, ψ (r + t) = ∑ r : G, ψ r :=
    Equiv.sum_comp (Equiv.addRight t) ψ
  rw [hshift, sub_self]

/-- **Stage 2 Identity (ii) — Group-Conjugated Shift Cancellation**: For any symmetry
automorphism `g : G ≃+ G` (such as `D_3` rotations/reflections of the triangular torus),
the `g`-conjugated translation difference `ψ(g(r)) - ψ(g(r) + g(t))` still telescopes
identically to zero over `G`. -/
theorem thm2_group_conjugated_telescoping
    {G : Type*} [AddCommGroup G] [Fintype G] (g : G ≃+ G) (ψ : G → ℝ) (t : G) :
    ∑ r : G, (ψ (g r) - ψ (g (r + t))) = 0 := by
  have h := thm2_torus_telescoping (fun r => ψ (g r)) t
  exact h

/-- **Stage 2 Identity (i) — Sequential Chain-Rule Normalization**: Let `β` be a finite
local state space and let `n` sites be ordered `0, 1, ..., n - 1`. Any sequential product
`q(ω) = ∏_{i : Fin n} q_i(ω_i | ω_{<i})` of normalized conditional probability distributions
(`∑_{b : β} q_i(prefix, b) = 1`) defines a globally normalized distribution over `Fin n → β`
(`∑ ω, q(ω) = 1`). -/
theorem thm2_chain_rule_normalized
    {β : Type*} [Fintype β] :
    ∀ (n : ℕ) (cond : (i : Fin n) → (Fin i.val → β) → β → ℝ),
      (∀ (i : Fin n) (pref : Fin i.val → β), ∑ b : β, cond i pref b = 1) →
      ∑ ω : Fin n → β, ∏ i : Fin n, cond i (fun j => ω ⟨j.val, lt_trans j.isLt i.isLt⟩) (ω i) = 1 := by
  intro n
  induction n with
  | zero =>
    intro _ _
    simp
  | succ m ih =>
    intro cond hnorm
    -- Decompose `ω : Fin (m + 1) → β` into its prefix `ω' : Fin m → β` and last coordinate `b : β`
    let mk : (Fin m → β) × β → (Fin (m + 1) → β) :=
      fun p i => if h : i.val < m then p.1 ⟨i.val, h⟩ else p.2
    let e : (Fin m → β) × β ≃ (Fin (m + 1) → β) :=
      { toFun := mk
        invFun := fun ω => (fun i => ω i.castSucc, ω (Fin.last m))
        left_inv := fun ⟨ω', b⟩ => by
          apply Prod.ext
          · funext i
            simp [mk, i.isLt]
          · simp [mk]
        right_inv := fun ω => by
          funext i
          dsimp only [mk]
          split_ifs with h
          · rfl
          · have hi : i = Fin.last m := Fin.ext (by have := i.isLt; simp only [Fin.val_last]; omega)
            rw [hi] }
    rw [← Equiv.sum_comp e]
    rw [Fintype.sum_prod_type]
    have hsplit : ∀ (ω' : Fin m → β) (b : β),
        (∏ i : Fin (m + 1), cond i (fun j => e (ω', b) ⟨j.val, lt_trans j.isLt i.isLt⟩) (e (ω', b) i)) =
        (∏ i : Fin m, cond i.castSucc (fun j => ω' ⟨j.val, lt_trans j.isLt i.isLt⟩) (ω' i)) *
          cond (Fin.last m) ω' b := by
      intro ω' b
      rw [Fin.prod_univ_castSucc]
      congr 1
      · refine Finset.prod_congr rfl fun i _ => ?_
        have h1 : e (ω', b) i.castSucc = ω' i := by
          simp [e, mk, i.isLt]
        have h2 : (fun j : Fin i.castSucc.val =>
            e (ω', b) ⟨j.val, lt_trans j.isLt i.castSucc.isLt⟩) =
            (fun j : Fin i.val => ω' ⟨j.val, lt_trans j.isLt i.isLt⟩) := by
          funext j
          have hj : j.val < m := lt_trans j.isLt i.isLt
          simp [e, mk, hj]
        exact congrArg₂ (cond i.castSucc) h2 h1
      · have hlast : e (ω', b) (Fin.last m) = b := by
          simp [e, mk]
        have hpref : (fun j : Fin (Fin.last m).val =>
            e (ω', b) ⟨j.val, lt_trans j.isLt (Fin.last m).isLt⟩) = ω' := by
          funext j
          have hj : j.val < m := j.isLt
          simp [e, mk, hj]
        exact congrArg₂ (cond (Fin.last m)) hpref hlast
    simp_rw [hsplit]
    have hsum_b : ∀ ω' : Fin m → β,
        ∑ b : β, (∏ i : Fin m, cond i.castSucc (fun j => ω' ⟨j.val, lt_trans j.isLt i.isLt⟩) (ω' i)) *
            cond (Fin.last m) ω' b =
          ∏ i : Fin m, cond i.castSucc (fun j => ω' ⟨j.val, lt_trans j.isLt i.isLt⟩) (ω' i) := by
      intro ω'
      rw [← Finset.mul_sum, hnorm (Fin.last m) ω', mul_one]
    simp_rw [hsum_b]
    exact ih (fun i pref b => cond i.castSucc pref b) (fun i pref => hnorm i.castSucc pref)

/-- **Stage 2 (Gibbs / Convex-Dual Log-Partition Upper Bound)**:
For any finite nonempty configuration space `Ω`, energy `E : Ω → ℝ`, convex combination of
strictly positive normalized distributions `q_k` (`∑_k α_k = 1`, `α_k ≥ 0`, `∑_ω q_k(ω) = 1`),
and any identically-zero function `Φ` (such as a torus-telescoped translation difference sum):
if `-∑_k α_k log(q_k(ω)) + E(ω) + Φ(ω) ≤ M` holds pointwise for every `ω ∈ Ω`, then
`log(∑_ω exp(E(ω))) ≤ M`. -/
theorem thm2_log_partition_gibbs_upper
    {Ω K : Type*} [Fintype Ω] [Nonempty Ω] [Fintype K]
    (E Φ : Ω → ℝ) (α : K → ℝ) (q : K → Ω → ℝ) (M : ℝ)
    (hα_nonneg : ∀ k, 0 ≤ α k)
    (hα_sum : ∑ k : K, α k = 1)
    (hq_pos : ∀ k ω, 0 < q k ω)
    (hq_sum : ∀ k, ∑ ω : Ω, q k ω = 1)
    (hΦ_zero : ∀ ω, Φ ω = 0)
    (hBound : ∀ ω : Ω, -(∑ k : K, α k * Real.log (q k ω)) + E ω + Φ ω ≤ M) :
    Real.log (∑ ω : Ω, Real.exp (E ω)) ≤ M := by
  set Z : ℝ := ∑ ω : Ω, Real.exp (E ω)
  have hZ_pos : 0 < Z := by
    obtain ⟨ω₀⟩ := ‹Nonempty Ω›
    have hterm : 0 < Real.exp (E ω₀) := Real.exp_pos _
    have hnn : ∀ ω ∈ (Finset.univ : Finset Ω), 0 ≤ Real.exp (E ω) := fun ω _ => (Real.exp_pos _).le
    exact lt_of_lt_of_le hterm (Finset.single_le_sum hnn (Finset.mem_univ ω₀))
  let π : Ω → ℝ := fun ω => Real.exp (E ω) / Z
  have hπ_pos : ∀ ω, 0 < π ω := fun ω => div_pos (Real.exp_pos _) hZ_pos
  have hπ_sum : ∑ ω : Ω, π ω = 1 := by
    dsimp only [π]
    rw [← Finset.sum_div, div_self hZ_pos.ne']
  -- For each k, Gibbs' inequality: ∑ ω, π ω * log(q k ω / π ω) ≤ 0
  have hGibbs : ∀ k : K, ∑ ω : Ω, π ω * Real.log (q k ω / π ω) ≤ 0 := by
    intro k
    have hpt : ∀ ω : Ω, π ω * Real.log (q k ω / π ω) ≤ q k ω - π ω := by
      intro ω
      have harg : 0 < q k ω / π ω := div_pos (hq_pos k ω) (hπ_pos ω)
      have hlog := Real.log_le_sub_one_of_pos harg
      have hmul := mul_le_mul_of_nonneg_left hlog (hπ_pos ω).le
      calc
        π ω * Real.log (q k ω / π ω)
            ≤ π ω * (q k ω / π ω - 1) := hmul
        _ = q k ω - π ω := by field_simp [(hπ_pos ω).ne']
    calc
      ∑ ω : Ω, π ω * Real.log (q k ω / π ω)
          ≤ ∑ ω : Ω, (q k ω - π ω) := Finset.sum_le_sum fun ω _ => hpt ω
      _ = (∑ ω : Ω, q k ω) - (∑ ω : Ω, π ω) := Finset.sum_sub_distrib _ _
      _ = 1 - 1 := by rw [hq_sum k, hπ_sum]
      _ = 0 := sub_self 1
  -- Exact identity: log Z = ∑ ω, π ω * (E ω - log(π ω))
  have hLogZ_eq : Real.log Z = ∑ ω : Ω, π ω * (E ω - Real.log (π ω)) := by
    have hterm : ∀ ω : Ω, π ω * (E ω - Real.log (π ω)) = π ω * Real.log Z := by
      intro ω
      dsimp only [π]
      rw [Real.log_div (Real.exp_pos _).ne' hZ_pos.ne', Real.log_exp]
      ring
    simp_rw [hterm]
    rw [← Finset.sum_mul, hπ_sum, one_mul]
  -- Convex combination of Gibbs inequalities:
  -- ∑ ω, π ω * (-log(π ω)) ≤ ∑ ω, π ω * (-∑ k, α k * log(q k ω))
  have hEnt : ∑ ω : Ω, π ω * (-Real.log (π ω)) ≤
      ∑ ω : Ω, π ω * (-(∑ k : K, α k * Real.log (q k ω))) := by
    have hnonpos : ∑ k : K, α k * (∑ ω : Ω, π ω * Real.log (q k ω / π ω)) ≤ 0 :=
      Finset.sum_nonpos fun k _ => mul_nonpos_of_nonneg_of_nonpos (hα_nonneg k) (hGibbs k)
    have hexpand : ∑ k : K, α k * (∑ ω : Ω, π ω * Real.log (q k ω / π ω)) =
        (∑ ω : Ω, π ω * (∑ k : K, α k * Real.log (q k ω))) -
          (∑ ω : Ω, π ω * Real.log (π ω)) := by
      have hinner : ∀ k : K,
          α k * (∑ ω : Ω, π ω * Real.log (q k ω / π ω)) =
            (∑ ω : Ω, π ω * (α k * Real.log (q k ω))) -
              α k * (∑ ω : Ω, π ω * Real.log (π ω)) := by
        intro k
        have hrew : ∀ ω : Ω, π ω * Real.log (q k ω / π ω) =
            π ω * Real.log (q k ω) - π ω * Real.log (π ω) := fun ω => by
          rw [Real.log_div (hq_pos k ω).ne' (hπ_pos ω).ne']
          ring
        simp_rw [hrew]
        rw [Finset.sum_sub_distrib, mul_sub, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl fun ω _ => by ring
      simp_rw [hinner]
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hα_sum, one_mul]
      congr 1
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun ω _ => ?_
      rw [Finset.mul_sum]
    have hdiff : (∑ ω : Ω, π ω * (∑ k : K, α k * Real.log (q k ω))) ≤
        ∑ ω : Ω, π ω * Real.log (π ω) := by linarith
    calc
      ∑ ω : Ω, π ω * (-Real.log (π ω))
          = -(∑ ω : Ω, π ω * Real.log (π ω)) := by
            simp_rw [mul_neg]
            exact Finset.sum_neg_distrib _
      _ ≤ -(∑ ω : Ω, π ω * (∑ k : K, α k * Real.log (q k ω))) := neg_le_neg hdiff
      _ = ∑ ω : Ω, π ω * (-(∑ k : K, α k * Real.log (q k ω))) := by
            simp_rw [mul_neg]
            exact (Finset.sum_neg_distrib _).symm
  -- Combine with pointwise upper bound M
  calc
    Real.log Z
        = ∑ ω : Ω, π ω * (E ω - Real.log (π ω)) := hLogZ_eq
    _ = (∑ ω : Ω, π ω * E ω) + (∑ ω : Ω, π ω * (-Real.log (π ω))) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun ω _ => by ring
    _ ≤ (∑ ω : Ω, π ω * E ω) + (∑ ω : Ω, π ω * (-(∑ k : K, α k * Real.log (q k ω)))) :=
          add_le_add le_rfl hEnt
    _ = ∑ ω : Ω, π ω * (-(∑ k : K, α k * Real.log (q k ω)) + E ω + Φ ω) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun ω _ => ?_
          rw [hΦ_zero ω]
          ring
    _ ≤ ∑ ω : Ω, π ω * M :=
          Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hBound ω) (hπ_pos ω).le
    _ = M := by rw [← Finset.sum_mul, hπ_sum, one_mul]

end Stage2

end IceEntropy.Theorem2
