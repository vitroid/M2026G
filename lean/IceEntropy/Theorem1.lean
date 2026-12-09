import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Lemma 1 and Theorem 1: Variational Lower Bounds from Spatial-Inversion Asymmetry

This file formally verifies the exact algebraic and variational core of Lemma 1,
Theorem 1A (Rényi-2 and Donsker–Varadhan bounds), Theorem 1B (Two-Cut Rayleigh–Ritz
bound), and the exact bulk Ice Ic zero-control remark from the paper.

Every theorem is proved over an arbitrary finite state space `α` (e.g., the zero-flux
sector of vertical spins `{±1}^A` on an `L_x × L_y` periodic bilayer cross-section)
with zero `sorry` and no custom axioms.
-/

open Finset BigOperators

namespace IceEntropy.Theorem1

variable {α : Type*} [Fintype α]

/-- Helper: reindexing a finite sum by an involution `P` leaves the sum invariant. -/
lemma sum_comp_involutive (P : α → α) (hP : Function.Involutive P) (f : α → ℝ) :
    ∑ x : α, f (P x) = ∑ x : α, f x :=
  Equiv.sum_comp hP.toPerm f

/-- **Lemma 1 (Part 1)**: If `M` satisfies the spatial-inversion adjoint identity
`M y x = M (P x) (P y)` for an involution `P`, and `vR` is a right eigenvector of `M`
with eigenvalue `ρ`, then `vL(x) = vR(P x)` is a left eigenvector of `M`
(equivalently, a right eigenvector of `Mᵀ`) with the same eigenvalue `ρ`. -/
theorem lemma1_left_eigenvector
    (M : α → α → ℝ) (P : α → α) (vR : α → ℝ) (ρ : ℝ)
    (hP : Function.Involutive P)
    (hAdj : ∀ x y, M y x = M (P x) (P y))
    (hEig : ∀ x, ∑ y : α, M x y * vR y = ρ * vR x) :
    ∀ x, ∑ y : α, M y x * vR (P y) = ρ * vR (P x) := by
  intro x
  calc
    ∑ y : α, M y x * vR (P y)
        = ∑ y : α, M (P x) (P y) * vR (P y) := by
          refine Finset.sum_congr rfl fun y _ => ?_
          rw [hAdj x y]
    _ = ∑ y : α, M (P x) y * vR y := by
          exact sum_comp_involutive P hP (fun y => M (P x) y * vR y)
    _ = ρ * vR (P x) := hEig (P x)

/-- **Lemma 1 (Part 2)**: Under `M y x = M (P x) (P y)` with `P` involutive,
any ℓ² operator-norm bound `‖M u‖₂² ≤ σ_max² ‖u‖₂²` automatically implies the identical
bound for the transpose `Mᵀ`: `‖Mᵀ u‖₂² ≤ σ_max² ‖u‖₂²`. -/
theorem lemma1_transpose_op_norm
    (M : α → α → ℝ) (P : α → α) (σ_max : ℝ)
    (hP : Function.Involutive P)
    (hAdj : ∀ x y, M y x = M (P x) (P y))
    (hNorm : ∀ u : α → ℝ, ∑ x : α, (∑ y : α, M x y * u y) ^ 2 ≤ σ_max ^ 2 * ∑ y : α, (u y) ^ 2) :
    ∀ u : α → ℝ, ∑ x : α, (∑ y : α, M y x * u y) ^ 2 ≤ σ_max ^ 2 * ∑ y : α, (u y) ^ 2 := by
  intro u
  have hL : ∑ x : α, (∑ y : α, M y x * u y) ^ 2 =
      ∑ x : α, (∑ y : α, M x y * u (P y)) ^ 2 := by
    calc
      ∑ x : α, (∑ y : α, M y x * u y) ^ 2
          = ∑ x : α, (∑ y : α, M (P x) (P y) * u y) ^ 2 := by
            refine Finset.sum_congr rfl fun x _ => ?_
            congr 1
            refine Finset.sum_congr rfl fun y _ => ?_
            rw [hAdj x y]
      _ = ∑ x : α, (∑ y : α, M (P x) y * u (P y)) ^ 2 := by
            refine Finset.sum_congr rfl fun x _ => ?_
            congr 1
            have hinner : ∑ y : α, M (P x) (P y) * u (P (P y)) =
                ∑ y : α, M (P x) y * u (P y) :=
              sum_comp_involutive P hP (fun y => M (P x) y * u (P y))
            simpa [hP _] using hinner
      _ = ∑ x : α, (∑ y : α, M x y * u (P y)) ^ 2 :=
            sum_comp_involutive P hP (fun x => (∑ y : α, M x y * u (P y)) ^ 2)
  have hR : ∑ y : α, (u (P y)) ^ 2 = ∑ y : α, (u y) ^ 2 :=
    sum_comp_involutive P hP (fun y => (u y) ^ 2)
  rw [hL, ← hR]
  exact hNorm (fun y => u (P y))

/-- Diagonal distribution `μ_diag(σ) = vR(σ)²`. -/
def muDiag (vR : α → ℝ) (x : α) : ℝ := (vR x) ^ 2

/-- Transition distribution `μ_trans(σ) = vR(σ) * (Mᵀ vR)(σ) / ρ`. -/
noncomputable def muTrans (M : α → α → ℝ) (vR : α → ℝ) (ρ : ℝ) (x : α) : ℝ :=
  vR x * (∑ y : α, M y x * vR y) / ρ

/-- Exact normalization of `μ_trans`: `∑_σ μ_trans(σ) = 1`. -/
theorem mu_trans_sum_one
    (M : α → α → ℝ) (vR : α → ℝ) (ρ : ℝ)
    (hρ : ρ ≠ 0)
    (hUnit : ∑ x : α, (vR x) ^ 2 = 1)
    (hEig : ∀ x, ∑ y : α, M x y * vR y = ρ * vR x) :
    ∑ x : α, muTrans M vR ρ x = 1 := by
  unfold muTrans
  rw [← Finset.sum_div]
  have hSwap : ∑ x : α, vR x * (∑ y : α, M y x * vR y) =
      ∑ y : α, vR y * (∑ x : α, M y x * vR x) := by
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun y _ => Finset.sum_congr rfl fun x _ => ?_
    ring
  rw [hSwap]
  have hEval : ∑ y : α, vR y * (∑ x : α, M y x * vR x) = ρ * ∑ y : α, (vR y) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [hEig y]
    ring
  rw [hEval, hUnit, mul_one, div_self hρ]

/-- **Theorem 1A (Identity)**: `‖Mᵀ vR‖₂² = ρ² ∑_σ μ_trans(σ)² / μ_diag(σ)`. -/
theorem thm1a_renyi2_identity
    (M : α → α → ℝ) (vR : α → ℝ) (ρ : ℝ)
    (hρ : ρ ≠ 0)
    (hv : ∀ x, vR x ≠ 0) :
    ∑ x : α, (∑ y : α, M y x * vR y) ^ 2 =
      ρ ^ 2 * ∑ x : α, (muTrans M vR ρ x) ^ 2 / muDiag vR x := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun x _ => ?_
  unfold muTrans muDiag
  have hvx : vR x ≠ 0 := hv x
  field_simp [hρ, hvx]

/-- **Theorem 1A (Rényi-2 Spectral Bound)**:
`∑_σ μ_trans(σ)² / μ_diag(σ) ≤ σ_max² / ρ²`. -/
theorem thm1a_renyi2_le_ratio
    (M : α → α → ℝ) (P : α → α) (vR : α → ℝ) (ρ σ_max : ℝ)
    (hP : Function.Involutive P)
    (hAdj : ∀ x y, M y x = M (P x) (P y))
    (hρ : 0 < ρ)
    (hv : ∀ x, 0 < vR x)
    (hUnit : ∑ x : α, (vR x) ^ 2 = 1)
    (hNorm : ∀ u : α → ℝ, ∑ x : α, (∑ y : α, M x y * u y) ^ 2 ≤ σ_max ^ 2 * ∑ y : α, (u y) ^ 2) :
    ∑ x : α, (muTrans M vR ρ x) ^ 2 / muDiag vR x ≤ (σ_max / ρ) ^ 2 := by
  have hMT := lemma1_transpose_op_norm M P σ_max hP hAdj hNorm vR
  rw [hUnit, mul_one] at hMT
  rw [thm1a_renyi2_identity M vR ρ hρ.ne' (fun x => (hv x).ne')] at hMT
  have hρ2 : 0 < ρ ^ 2 := sq_pos_of_pos hρ
  rw [div_pow, le_div_iff₀ hρ2]
  linarith

/-- **Rényi-2 ≥ KL Monotonicity**: For any probability distributions `μ, ν` with `μ > 0`
and `ν ≥ 0` (using Lean's convention `0 * log 0 = 0`),
`D_KL(ν ‖ μ) ≤ D_2(ν ‖ μ) = log(∑ ν² / μ)`. -/
theorem kl_le_renyi2
    (μ ν : α → ℝ)
    (hμ : ∀ x, 0 < μ x)
    (hν_nonneg : ∀ x, 0 ≤ ν x)
    (hν_sum : ∑ x : α, ν x = 1) :
    ∑ x : α, ν x * Real.log (ν x / μ x) ≤ Real.log (∑ x : α, (ν x) ^ 2 / μ x) := by
  set S : ℝ := ∑ x : α, (ν x) ^ 2 / μ x
  have hS_pos : 0 < S := by
    have hex : ∃ x₀ : α, 0 < ν x₀ := by
      by_contra hall
      push Not at hall
      have hzero : ∑ x : α, ν x ≤ 0 := Finset.sum_nonpos fun x _ => hall x
      linarith
    rcases hex with ⟨x₀, hx₀⟩
    have hterm : 0 < (ν x₀) ^ 2 / μ x₀ := div_pos (sq_pos_of_pos hx₀) (hμ x₀)
    have hnonneg : ∀ x ∈ (Finset.univ : Finset α), 0 ≤ (ν x) ^ 2 / μ x := fun x _ =>
      div_nonneg (sq_nonneg _) (hμ x).le
    exact lt_of_lt_of_le hterm (Finset.single_le_sum hnonneg (Finset.mem_univ x₀))
  have hstep : ∀ x : α,
      ν x * Real.log (ν x / μ x) - ν x * Real.log S ≤ (ν x) ^ 2 / (μ x * S) - ν x := by
    intro x
    by_cases hx : ν x = 0
    · simp [hx]
    · have hx_pos : 0 < ν x := lt_of_le_of_ne (hν_nonneg x) (Ne.symm hx)
      have harg_pos : 0 < (ν x / μ x) / S := div_pos (div_pos hx_pos (hμ x)) hS_pos
      have hlog := Real.log_le_sub_one_of_pos harg_pos
      have hsplit : Real.log ((ν x / μ x) / S) = Real.log (ν x / μ x) - Real.log S :=
        Real.log_div (div_pos hx_pos (hμ x)).ne' hS_pos.ne'
      rw [hsplit] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog hx_pos.le
      calc
        ν x * Real.log (ν x / μ x) - ν x * Real.log S
            = ν x * (Real.log (ν x / μ x) - Real.log S) := by ring
        _ ≤ ν x * ((ν x / μ x) / S - 1) := hmul
        _ = (ν x) ^ 2 / (μ x * S) - ν x := by
            field_simp [(hμ x).ne', hS_pos.ne']
  have hsum := Finset.sum_le_sum (s := Finset.univ) (fun x _ => hstep x)
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, hν_sum, one_mul] at hsum
  have hdiv : ∑ x : α, (ν x) ^ 2 / (μ x * S) = 1 := by
    have hrew : ∀ x : α, (ν x) ^ 2 / (μ x * S) = ((ν x) ^ 2 / μ x) / S := fun x => by
      field_simp [(hμ x).ne', hS_pos.ne']
    simp_rw [hrew]
    rw [← Finset.sum_div, div_self hS_pos.ne']
  rw [hdiv] at hsum
  linarith

/-- **Donsker–Varadhan Variational Inequality**: For any probability distributions `μ > 0`,
`ν ≥ 0` (`∑ μ = 1`, `∑ ν = 1`) and any observable `f : α → ℝ`,
`E_ν[f] - log E_μ[exp(f)] ≤ D_KL(ν ‖ μ)`. -/
theorem donsker_varadhan
    (μ ν f : α → ℝ)
    (hμ : ∀ x, 0 < μ x)
    (hμ_sum : ∑ x : α, μ x = 1)
    (hν_nonneg : ∀ x, 0 ≤ ν x)
    (hν_sum : ∑ x : α, ν x = 1) :
    (∑ x : α, ν x * f x) - Real.log (∑ x : α, μ x * Real.exp (f x)) ≤
      ∑ x : α, ν x * Real.log (ν x / μ x) := by
  set Z : ℝ := ∑ x : α, μ x * Real.exp (f x)
  have hZ_pos : 0 < Z := by
    have hex : ∃ x₀ : α, 0 < μ x₀ := by
      by_contra hall
      push Not at hall
      have hzero : ∑ x : α, μ x ≤ 0 := Finset.sum_nonpos fun x _ => hall x
      linarith
    rcases hex with ⟨x₀, hx₀⟩
    have hterm : 0 < μ x₀ * Real.exp (f x₀) := mul_pos hx₀ (Real.exp_pos _)
    have hnonneg : ∀ x ∈ (Finset.univ : Finset α), 0 ≤ μ x * Real.exp (f x) := fun x _ =>
      mul_nonneg (hμ x).le (Real.exp_pos _).le
    exact lt_of_lt_of_le hterm (Finset.single_le_sum hnonneg (Finset.mem_univ x₀))
  have hstep : ∀ x : α,
      ν x * f x - ν x * Real.log Z - ν x * Real.log (ν x / μ x) ≤
        μ x * Real.exp (f x) / Z - ν x := by
    intro x
    by_cases hx : ν x = 0
    · simp only [hx, zero_mul, sub_zero, sub_self]
      exact div_nonneg (mul_nonneg (hμ x).le (Real.exp_pos _).le) hZ_pos.le
    · have hx_pos : 0 < ν x := lt_of_le_of_ne (hν_nonneg x) (Ne.symm hx)
      have harg_pos : 0 < (μ x * Real.exp (f x)) / (Z * ν x) :=
        div_pos (mul_pos (hμ x) (Real.exp_pos _)) (mul_pos hZ_pos hx_pos)
      have hlog := Real.log_le_sub_one_of_pos harg_pos
      have hsplit : Real.log ((μ x * Real.exp (f x)) / (Z * ν x)) =
          f x - Real.log Z - Real.log (ν x / μ x) := by
        rw [Real.log_div (mul_pos (hμ x) (Real.exp_pos _)).ne' (mul_pos hZ_pos hx_pos).ne',
            Real.log_mul (hμ x).ne' (Real.exp_pos _).ne',
            Real.log_mul hZ_pos.ne' hx_pos.ne',
            Real.log_exp,
            Real.log_div hx_pos.ne' (hμ x).ne']
        ring
      rw [hsplit] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog hx_pos.le
      calc
        ν x * f x - ν x * Real.log Z - ν x * Real.log (ν x / μ x)
            = ν x * (f x - Real.log Z - Real.log (ν x / μ x)) := by ring
        _ ≤ ν x * ((μ x * Real.exp (f x)) / (Z * ν x) - 1) := hmul
        _ = μ x * Real.exp (f x) / Z - ν x := by
            field_simp [hZ_pos.ne', hx_pos.ne']
  have hsum := Finset.sum_le_sum (s := Finset.univ) (fun x _ => hstep x)
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
      ← Finset.sum_mul, ← Finset.sum_div, hν_sum, one_mul, div_self hZ_pos.ne'] at hsum
  linarith

/-- **Theorem 1A (Full Chain)**: Combining Rényi-2 spectral bound, `D_KL ≤ D_2`, and
Donsker–Varadhan, for any observable `O : α → ℝ` and tilt `λ : ℝ`:
`λ E_{μ_trans}[O] - log E_{μ_diag}[exp(λ O)] ≤ D_KL ≤ D_2 ≤ 2 log(σ_max / ρ)`. -/
theorem thm1a_full_bound
    (M : α → α → ℝ) (P : α → α) (vR O : α → ℝ) (ρ σ_max lam : ℝ)
    (hM : ∀ x y, 0 ≤ M x y)
    (hP : Function.Involutive P)
    (hAdj : ∀ x y, M y x = M (P x) (P y))
    (hρ : 0 < ρ)
    (hv : ∀ x, 0 < vR x)
    (hUnit : ∑ x : α, (vR x) ^ 2 = 1)
    (hEig : ∀ x, ∑ y : α, M x y * vR y = ρ * vR x)
    (hNorm : ∀ u : α → ℝ, ∑ x : α, (∑ y : α, M x y * u y) ^ 2 ≤ σ_max ^ 2 * ∑ y : α, (u y) ^ 2) :
    (∑ x : α, muTrans M vR ρ x * (lam * O x)) -
        Real.log (∑ x : α, muDiag vR x * Real.exp (lam * O x)) ≤
      2 * Real.log (σ_max / ρ) := by
  have hμ_pos : ∀ x, 0 < muDiag vR x := fun x => sq_pos_of_pos (hv x)
  have hμ_sum : ∑ x : α, muDiag vR x = 1 := hUnit
  have hν_nonneg : ∀ x, 0 ≤ muTrans M vR ρ x := fun x => by
    unfold muTrans
    refine div_nonneg (mul_nonneg (hv x).le ?_) hρ.le
    exact Finset.sum_nonneg fun y _ => mul_nonneg (hM y x) (hv y).le
  have hν_sum : ∑ x : α, muTrans M vR ρ x = 1 := mu_trans_sum_one M vR ρ hρ.ne' hUnit hEig
  have hDV := donsker_varadhan (muDiag vR) (muTrans M vR ρ) (fun x => lam * O x)
    hμ_pos hμ_sum hν_nonneg hν_sum
  have hKL := kl_le_renyi2 (muDiag vR) (muTrans M vR ρ) hμ_pos hν_nonneg hν_sum
  have hR2 := thm1a_renyi2_le_ratio M P vR ρ σ_max hP hAdj hρ hv hUnit hNorm
  have hS_pos : 0 < ∑ x : α, (muTrans M vR ρ x) ^ 2 / muDiag vR x := by
    have hex : ∃ x₀ : α, 0 < muTrans M vR ρ x₀ := by
      by_contra hall
      push Not at hall
      have hzero : ∑ x : α, muTrans M vR ρ x ≤ 0 := Finset.sum_nonpos fun x _ => hall x
      linarith
    rcases hex with ⟨x₀, hx₀⟩
    have hterm : 0 < (muTrans M vR ρ x₀) ^ 2 / muDiag vR x₀ :=
      div_pos (sq_pos_of_pos hx₀) (hμ_pos x₀)
    have hnn : ∀ x ∈ (Finset.univ : Finset α), 0 ≤ (muTrans M vR ρ x) ^ 2 / muDiag vR x :=
      fun x _ => div_nonneg (sq_nonneg _) (hμ_pos x).le
    exact lt_of_lt_of_le hterm (Finset.single_le_sum hnn (Finset.mem_univ x₀))
  have hLogR2 : Real.log (∑ x : α, (muTrans M vR ρ x) ^ 2 / muDiag vR x) ≤
      2 * Real.log (σ_max / ρ) := by
    have h := Real.log_le_log hS_pos hR2
    rw [Real.log_pow] at h
    simpa using h
  linarith

/-- Exact joint distribution across the three cuts `(σ_l, σ_m, σ_r)` surrounding a
cubic-ice twin boundary: `P_Twin(l, m, r) = vR(l) M(m, l) Mᵀ(r, m) vR(r) / ρ²`. -/
noncomputable def pTwin (M : α → α → ℝ) (vR : α → ℝ) (ρ : ℝ) (l m r : α) : ℝ :=
  vR l * M m l * M m r * vR r / ρ ^ 2

/-- **Theorem 1B (Mirror-Cut Marginal)**: Summing `P_Twin` over flanking cuts `(l, r)`
gives `μ_diag(m) = vR(m)²` identically. -/
theorem thm1b_marginal_mirror
    (M : α → α → ℝ) (vR : α → ℝ) (ρ : ℝ)
    (hρ : ρ ≠ 0)
    (hEig : ∀ x, ∑ y : α, M x y * vR y = ρ * vR x) :
    ∀ m : α, ∑ l : α, ∑ r : α, pTwin M vR ρ l m r = muDiag vR m := by
  intro m
  unfold pTwin muDiag
  have hfact : ∑ l : α, ∑ r : α, vR l * M m l * M m r * vR r / ρ ^ 2 =
      ((∑ l : α, M m l * vR l) * (∑ r : α, M m r * vR r)) / ρ ^ 2 := by
    simp_rw [← Finset.sum_div]
    congr 1
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    ring
  rw [hfact, hEig m]
  field_simp [hρ]

/-- **Theorem 1B (Left Flanking-Cut Marginal)**: Summing `P_Twin` over `(m, r)`
gives `μ_trans(l)` identically. -/
theorem thm1b_marginal_left
    (M : α → α → ℝ) (vR : α → ℝ) (ρ : ℝ)
    (hρ : ρ ≠ 0)
    (hEig : ∀ x, ∑ y : α, M x y * vR y = ρ * vR x) :
    ∀ l : α, ∑ m : α, ∑ r : α, pTwin M vR ρ l m r = muTrans M vR ρ l := by
  intro l
  unfold pTwin muTrans
  have hinner : ∀ m : α, ∑ r : α, vR l * M m l * M m r * vR r / ρ ^ 2 =
      vR l * M m l * (ρ * vR m) / ρ ^ 2 := by
    intro m
    rw [← Finset.sum_div]
    congr 1
    have hpull : ∑ r : α, vR l * M m l * M m r * vR r =
        vR l * M m l * (∑ r : α, M m r * vR r) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun r _ => ?_
      ring
    rw [hpull, hEig m]
  simp_rw [hinner]
  rw [← Finset.sum_div]
  have hpull2 : ∑ m : α, vR l * M m l * (ρ * vR m) =
      ρ * (vR l * ∑ m : α, M m l * vR m) := by
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    ring
  rw [hpull2]
  field_simp [hρ]

/-- **Theorem 1B (Right Flanking-Cut Marginal)**: Summing `P_Twin` over `(l, m)`
gives `μ_trans(r)` identically. -/
theorem thm1b_marginal_right
    (M : α → α → ℝ) (vR : α → ℝ) (ρ : ℝ)
    (hρ : ρ ≠ 0)
    (hEig : ∀ x, ∑ y : α, M x y * vR y = ρ * vR x) :
    ∀ r : α, ∑ l : α, ∑ m : α, pTwin M vR ρ l m r = muTrans M vR ρ r := by
  intro r
  have hsym : ∀ l m, pTwin M vR ρ l m r = pTwin M vR ρ r m l := by
    intro l m
    unfold pTwin
    ring
  calc
    ∑ l : α, ∑ m : α, pTwin M vR ρ l m r
        = ∑ m : α, ∑ l : α, pTwin M vR ρ r m l := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun m _ => Finset.sum_congr rfl fun l _ => hsym l m
    _ = muTrans M vR ρ r := thm1b_marginal_left M vR ρ hρ hEig r

/-- **Theorem 1B (Two-Cut Rayleigh–Ritz Bound)**: For every observable `O : α → ℝ`
and every tilt parameter `η : ℝ`,
`log E_{Twin}[exp(η (O(σ_l) + O(σ_r)))] - log E_{μ_diag}[exp(2η O(σ_m))] ≤ 2 log(σ_max / ρ)`. -/
theorem thm1b_rayleigh_ritz_two_cut
    (M : α → α → ℝ) (vR O : α → ℝ) (ρ σ_max η : ℝ)
    (hρ : 0 < ρ)
    (hv : ∀ x, 0 < vR x)
    (hNorm : ∀ u : α → ℝ, ∑ x : α, (∑ y : α, M x y * u y) ^ 2 ≤ σ_max ^ 2 * ∑ y : α, (u y) ^ 2)
    (hPosNum : 0 < ∑ l : α, ∑ m : α, ∑ r : α, pTwin M vR ρ l m r * Real.exp (η * (O l + O r))) :
    Real.log (∑ l : α, ∑ m : α, ∑ r : α, pTwin M vR ρ l m r * Real.exp (η * (O l + O r))) -
        Real.log (∑ m : α, muDiag vR m * Real.exp (2 * η * O m)) ≤
      2 * Real.log (σ_max / ρ) := by
  let u : α → ℝ := fun x => Real.exp (η * O x) * vR x
  have hRay := hNorm u
  -- Denominator: ∑ m, (u m)^2 = ∑ m, muDiag vR m * exp(2 η O m)
  have hDenEq : ∑ m : α, (u m) ^ 2 = ∑ m : α, muDiag vR m * Real.exp (2 * η * O m) := by
    refine Finset.sum_congr rfl fun m _ => ?_
    dsimp only [u, muDiag]
    rw [mul_pow, ← Real.exp_nat_mul]
    have h2 : (2 : ℕ) * (η * O m) = 2 * η * O m := by push_cast; ring
    rw [h2]
    ring
  -- Numerator: ∑ m, (∑ l, M m l * u l)^2 = ρ^2 * E_Twin[exp(η (O l + O r))]
  have hNumEq : ∑ m : α, (∑ l : α, M m l * u l) ^ 2 =
      ρ ^ 2 * ∑ l : α, ∑ m : α, ∑ r : α, pTwin M vR ρ l m r * Real.exp (η * (O l + O r)) := by
    have hsq : ∀ m : α, (∑ l : α, M m l * u l) ^ 2 =
        ∑ l : α, ∑ r : α, (M m l * u l) * (M m r * u r) := by
      intro m
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [Finset.mul_sum]
    simp_rw [hsq]
    rw [Finset.sum_comm]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    dsimp only [u, pTwin]
    have hexp : Real.exp (η * (O l + O r)) = Real.exp (η * O l) * Real.exp (η * O r) := by
      rw [mul_add, Real.exp_add]
    rw [hexp]
    field_simp [hρ.ne']
  rw [hNumEq, hDenEq] at hRay
  have hDenPos : 0 < ∑ m : α, muDiag vR m * Real.exp (2 * η * O m) := by
    have hne : Nonempty α := by
      by_contra hempty
      have : IsEmpty α := not_nonempty_iff.mp hempty
      simp at hPosNum
    rcases hne with ⟨m₀⟩
    have hterm : 0 < muDiag vR m₀ * Real.exp (2 * η * O m₀) :=
      mul_pos (sq_pos_of_pos (hv m₀)) (Real.exp_pos _)
    have hnn : ∀ m ∈ (Finset.univ : Finset α), 0 ≤ muDiag vR m * Real.exp (2 * η * O m) :=
      fun m _ => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le
    exact lt_of_lt_of_le hterm (Finset.single_le_sum hnn (Finset.mem_univ m₀))
  have hρ2 : 0 < ρ ^ 2 := sq_pos_of_pos hρ
  have hRatio : (∑ l : α, ∑ m : α, ∑ r : α, pTwin M vR ρ l m r * Real.exp (η * (O l + O r))) /
      (∑ m : α, muDiag vR m * Real.exp (2 * η * O m)) ≤ (σ_max / ρ) ^ 2 := by
    rw [div_pow, div_le_div_iff₀ hDenPos hρ2]
    linarith
  have hLog := Real.log_le_log (div_pos hPosNum hDenPos) hRatio
  rw [Real.log_div hPosNum.ne' hDenPos.ne', Real.log_pow] at hLog
  simpa using hLog

/-- **Remark (Exact Bulk Ice Ic Zero Control)**: For any strictly `P`-odd observable
(`O (P σ) = -O σ`), the bulk Ice Ic expectation `⟨v_L | O | v_R⟩ = ∑ σ, vR(P σ) O(σ) vR(σ)`
vanishes identically. -/
theorem remark_bulk_Ic_P_odd_zero
    (P : α → α) (vR O : α → ℝ)
    (hP : Function.Involutive P)
    (hOdd : ∀ x, O (P x) = -O x) :
    ∑ x : α, vR (P x) * O x * vR x = 0 := by
  have hneg : ∑ x : α, vR (P x) * O x * vR x = -(∑ x : α, vR (P x) * O x * vR x) := by
    calc
      ∑ x : α, vR (P x) * O x * vR x
          = ∑ x : α, vR (P (P x)) * O (P x) * vR (P x) :=
            (sum_comp_involutive P hP (fun x => vR (P x) * O x * vR x)).symm
      _ = ∑ x : α, -(vR (P x) * O x * vR x) := by
            refine Finset.sum_congr rfl fun x _ => ?_
            rw [hP x, hOdd x]
            ring
      _ = -(∑ x : α, vR (P x) * O x * vR x) := Finset.sum_neg_distrib _
  linarith

end IceEntropy.Theorem1
