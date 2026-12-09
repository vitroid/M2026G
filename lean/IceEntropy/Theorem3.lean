import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic

/-!
# Theorem 3 (Theorem 2D in Paper): Nagle-Dual Open-Tube Supermultiplicativity and Collatz–Wielandt Bounds

This file formally verifies the two mathematical pillars behind our deterministic lower bounds:
1. **Nagle-Dual Vertex Weights & Open-Tube Supermultiplicativity**:
   - Nagle's vertex weight `w(0) = 1`, `w(2) = 1/3`, `w(4) = 1` is strictly positive on `{0, 2, 4}`
     and satisfies `w(0) = 1` (zero boundary penalty for setting inter-tube dual bonds to `0`).
   - Restricting a strictly positive partition sum over Eulerian subgraphs `S_all` to the
     factorized product of `K` vertex-disjoint open tubes immediately yields
     `Z_open^K ≤ Z_all`.
2. **Collatz–Wielandt Min-Ratio Lower Bounds (Eliminating All Iterative Eigenvalue Error)**:
   - For any non-negative matrix `D`, positive test vector `v > 0`, and min-ratio `c` with
     `c * v(x) ≤ (D v)(x)` for all `x`:
     (a) Every non-negative nonzero left eigenvector with eigenvalue `ρ` satisfies `c ≤ ρ`
         (Ice Ic lower bound).
     (b) For every integer power `L_z ≥ 0`, `(D^{L_z} v)(x) ≥ c^{L_z} v(x)` entrywise.
     (c) For the symmetric product `Dᵀ D`, `c * v(x) ≤ (Dᵀ D v)(x)` directly certifies
         `c ≤ ‖D‖₂²` (Ice Ih lower bound) with no eigenvector assumption whatsoever!
-/

open Finset BigOperators

namespace IceEntropy.Theorem3

/-! ## Part 1: Nagle-Dual Vertex Weights and Open-Tube Supermultiplicativity -/

/-- Nagle's Eulerian vertex weight on a 4-regular ice graph: `w(0)=1`, `w(2)=1/3`, `w(4)=1`. -/
noncomputable def nagleWeight (d : ℕ) : ℝ :=
  match d with
  | 0 => 1
  | 2 => 1 / 3
  | 4 => 1
  | _ => 0

/-- Nagle's vertex weights are strictly positive on all even degrees `d ∈ {0, 2, 4}`,
and `w(0) = 1` (zero penalty for omitting inter-tube bonds). -/
theorem nagleWeight_pos_even (d : ℕ) (hd : d = 0 ∨ d = 2 ∨ d = 4) : 0 < nagleWeight d := by
  rcases hd with rfl | rfl | rfl <;> norm_num [nagleWeight]

theorem nagleWeight_zero_eq_one : nagleWeight 0 = 1 := rfl

theorem nagleWeight_four_gt_sq_two : nagleWeight 2 ^ 2 < nagleWeight 4 := by
  norm_num [nagleWeight]

/-- **Nagle-Dual Open-Tube Supermultiplicativity**:
Let `S_all` be the finite set of all valid Eulerian subgraphs of a 3D crystal with
non-negative Nagle weight `W : γ → ℝ`, and let `embed : (Fin K → β) ↪ γ` embed `K`
independent open-tube Eulerian subgraphs into `S_all` (by taking their disjoint union
with zero inter-tube edges) so that `W (embed h) = ∏ i, W_tube (h i)`. Then
`(∑ b : β, W_tube b) ^ K ≤ ∑ h ∈ S_all, W h`. -/
theorem thm3_nagle_supermultiplicativity
    {β γ : Type*} [Fintype β] [DecidableEq γ]
    (K : ℕ)
    (S_all : Finset γ)
    (W : γ → ℝ)
    (W_tube : β → ℝ)
    (embed : (Fin K → β) ↪ γ)
    (hW_nonneg : ∀ g ∈ S_all, 0 ≤ W g)
    (hSub : ∀ h : Fin K → β, embed h ∈ S_all)
    (hFact : ∀ h : Fin K → β, W (embed h) = ∏ i : Fin K, W_tube (h i)) :
    (∑ b : β, W_tube b) ^ K ≤ ∑ g ∈ S_all, W g := by
  have hPow : (∑ b : β, W_tube b) ^ K = ∑ h : Fin K → β, ∏ i : Fin K, W_tube (h i) := by
    calc
      (∑ b : β, W_tube b) ^ K
          = ∏ _i : Fin K, ∑ b : β, W_tube b := by simp
      _ = ∑ h : Fin K → β, ∏ i : Fin K, W_tube (h i) := Fintype.prod_sum (fun _ b => W_tube b)
  rw [hPow]
  have hEq : ∑ h : Fin K → β, ∏ i : Fin K, W_tube (h i) =
      ∑ g ∈ (Finset.univ : Finset (Fin K → β)).map embed, W g := by
    rw [Finset.sum_map]
    refine Finset.sum_congr rfl fun h _ => (hFact h).symm
  rw [hEq]
  refine Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun g hg _ => hW_nonneg g hg)
  intro g hg
  rcases Finset.mem_map.mp hg with ⟨h, _, rfl⟩
  exact hSub h

/-! ## Part 2: Collatz–Wielandt Min-Ratio Lower Bounds -/

section CollatzWielandt

variable {α : Type*} [Fintype α]

/-- Matrix-vector action `(D v)(x) = ∑_y D(x, y) v(y)`. -/
def matVec (D : α → α → ℝ) (v : α → ℝ) (x : α) : ℝ :=
  ∑ y : α, D x y * v y

/-- Iterated matrix-vector action `(D^n v)`. -/
def matPowVec (D : α → α → ℝ) : ℕ → (α → ℝ) → (α → ℝ)
  | 0, v => v
  | n + 1, v => matVec D (matPowVec D n v)

/-- **Collatz–Wielandt Lower Bound (Ice Ic / Left Eigenvector Form)**:
If `D ≥ 0` and `v > 0` satisfies `c * v(x) ≤ (D v)(x)` for all `x`, then for any
non-negative nonzero left eigenvector `u` (`∑_x u(x) D(x, y) = ρ u(y)`), `c ≤ ρ`. -/
theorem thm3_collatz_wielandt_left_eig
    (D : α → α → ℝ) (v u : α → ℝ) (c ρ : ℝ)
    (hv_pos : ∀ x, 0 < v x)
    (hu_nonneg : ∀ x, 0 ≤ u x)
    (hu_pos_ex : ∃ x₀, 0 < u x₀)
    (hLeftEig : ∀ y, ∑ x : α, u x * D x y = ρ * u y)
    (hMinRatio : ∀ x, c * v x ≤ ∑ y : α, D x y * v y) :
    c ≤ ρ := by
  have hInnerPos : 0 < ∑ x : α, u x * v x := by
    rcases hu_pos_ex with ⟨x₀, hx₀⟩
    have hterm : 0 < u x₀ * v x₀ := mul_pos hx₀ (hv_pos x₀)
    have hnn : ∀ x ∈ (Finset.univ : Finset α), 0 ≤ u x * v x :=
      fun x _ => mul_nonneg (hu_nonneg x) (hv_pos x).le
    exact lt_of_lt_of_le hterm (Finset.single_le_sum hnn (Finset.mem_univ x₀))
  have hStep : c * ∑ x : α, u x * v x ≤ ρ * ∑ x : α, u x * v x := by
    calc
      c * ∑ x : α, u x * v x
          = ∑ x : α, u x * (c * v x) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun x _ => by ring
      _ ≤ ∑ x : α, u x * (∑ y : α, D x y * v y) :=
            Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (hMinRatio x) (hu_nonneg x)
      _ = ∑ y : α, (∑ x : α, u x * D x y) * v y := by
            simp_rw [Finset.mul_sum, Finset.sum_mul]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun y _ => Finset.sum_congr rfl fun x _ => by ring
      _ = ∑ y : α, (ρ * u y) * v y := by
            refine Finset.sum_congr rfl fun y _ => by rw [hLeftEig y]
      _ = ρ * ∑ y : α, u y * v y := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun y _ => by ring
  nlinarith

/-- **Collatz–Wielandt Power-Growth Bound (No Eigenvector Assumption)**:
If `D ≥ 0`, `c ≥ 0`, and `∀ x, c * v(x) ≤ (D v)(x)`, then for every number of bilayers `L : ℕ`,
`c^L * v(x) ≤ (D^L v)(x)` holds entrywise for every `x`. -/
theorem thm3_collatz_wielandt_power_growth
    (D : α → α → ℝ) (v : α → ℝ) (c : ℝ)
    (hD : ∀ x y, 0 ≤ D x y)
    (hc : 0 ≤ c)
    (hMinRatio : ∀ x, c * v x ≤ matVec D v x) :
    ∀ (L : ℕ) (x : α), c ^ L * v x ≤ matPowVec D L v x := by
  intro L
  induction L with
  | zero =>
    intro x
    simp [matPowVec]
  | succ n ih =>
    intro x
    have hmono : ∑ y : α, D x y * (c ^ n * v y) ≤ ∑ y : α, D x y * matPowVec D n v y :=
      Finset.sum_le_sum fun y _ => mul_le_mul_of_nonneg_left (ih y) (hD x y)
    have hpull : ∑ y : α, D x y * (c ^ n * v y) = c ^ n * matVec D v x := by
      unfold matVec
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun y _ => by ring
    calc
      c ^ (n + 1) * v x
          = c ^ n * (c * v x) := by rw [pow_succ]; ring
      _ ≤ c ^ n * matVec D v x := mul_le_mul_of_nonneg_left (hMinRatio x) (pow_nonneg hc n)
      _ = ∑ y : α, D x y * (c ^ n * v y) := hpull.symm
      _ ≤ matPowVec D (n + 1) v x := hmono

/-- Symmetric bilayer product `(Dᵀ D)(x, y) = ∑_z D(z, x) D(z, y)`. -/
def gramMat (D : α → α → ℝ) (x y : α) : ℝ :=
  ∑ z : α, D z x * D z y

/-- **Collatz–Wielandt Lower Bound (Ice Ih / Symmetric `Dᵀ D` Form, Zero Eigenvector Assumption)**:
If `v > 0` satisfies `c * v(x) ≤ ((Dᵀ D) v)(x)` for all `x`, then ANY ℓ² operator-norm upper
bound `σ` (`∀ w, ‖D w‖₂² ≤ σ² ‖w‖₂²`) satisfies `c ≤ σ²`!
Taking `(1 / (4A))`-th powers and multiplying by `3/2` yields the certified Ice Ih lower bound
in Theorem 2D directly. -/
theorem thm3_collatz_wielandt_sym_op_norm
    (D : α → α → ℝ) (v : α → ℝ) (c σ : ℝ)
    (hne : Nonempty α)
    (hv_pos : ∀ x, 0 < v x)
    (hMinRatio : ∀ x, c * v x ≤ ∑ y : α, gramMat D x y * v y)
    (hNorm : ∀ w : α → ℝ, ∑ z : α, (∑ x : α, D z x * w x) ^ 2 ≤ σ ^ 2 * ∑ x : α, (w x) ^ 2) :
    c ≤ σ ^ 2 := by
  have hV2Pos : 0 < ∑ x : α, (v x) ^ 2 := by
    obtain ⟨x₀⟩ := hne
    have hterm : 0 < (v x₀) ^ 2 := sq_pos_of_pos (hv_pos x₀)
    have hnn : ∀ x ∈ (Finset.univ : Finset α), 0 ≤ (v x) ^ 2 := fun x _ => sq_nonneg _
    exact lt_of_lt_of_le hterm (Finset.single_le_sum hnn (Finset.mem_univ x₀))
  -- Identify ⟨v, (Dᵀ D) v⟩ = ‖D v‖₂²
  have hQuad : ∑ x : α, v x * (∑ y : α, gramMat D x y * v y) =
      ∑ z : α, (∑ x : α, D z x * v x) ^ 2 := by
    have hRHS : ∀ z : α, (∑ x : α, D z x * v x) ^ 2 =
        ∑ x : α, ∑ y : α, v x * (D z x * D z y * v y) := by
      intro z
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun y _ => by ring
    simp_rw [hRHS]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun x _ => ?_
    unfold gramMat
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
  have hLower : c * ∑ x : α, (v x) ^ 2 ≤ ∑ x : α, v x * (∑ y : α, gramMat D x y * v y) := by
    calc
      c * ∑ x : α, (v x) ^ 2
          = ∑ x : α, v x * (c * v x) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun x _ => by ring
      _ ≤ ∑ x : α, v x * (∑ y : α, gramMat D x y * v y) :=
            Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (hMinRatio x) (hv_pos x).le
  have hUpper := hNorm v
  rw [hQuad] at hLower
  nlinarith

end CollatzWielandt

end IceEntropy.Theorem3
