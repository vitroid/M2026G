import IceEntropy.Theorem1
import IceEntropy.Theorem2
import IceEntropy.Theorem3

/-!
# IceEntropy: Machine-Checked Formalization of Core Theorems (M2026G)

This top-level module imports all formal proofs for the paper
*"Hexagonal Ice Has Strictly Higher Residual Entropy than Cubic Ice"*:

- `IceEntropy.Theorem1`: Lemma 1 (Spatial-Inversion Adjoint Identity),
  Theorem 1A (Rényi-2 & Donsker–Varadhan variational lower bounds),
  Theorem 1B (exact twin-boundary marginals & Two-Cut Rayleigh–Ritz lower bound),
  and the exact bulk Ice Ic `P`-odd zero-control identity.
- `IceEntropy.Theorem2`: Theorem 2B Stage 1 (3D-to-2D Schur spectral reduction
  with `P`-even interlayer potential) and Stage 2 (exact torus telescoping,
  group-conjugated shift cancellation, chain-rule normalization, and Gibbs /
  convex-dual log-partition upper bound).
- `IceEntropy.Theorem3`: Theorem 2D (Nagle-dual vertex weights, open-tube
  supermultiplicativity, and Collatz–Wielandt min-ratio lower bounds for both
  Ice Ic and Ice Ih).

Running `lake build` verifies all theorems with zero `sorry` and prints the
exact axiom dependencies of every headline theorem below.
-/

#print axioms IceEntropy.Theorem1.lemma1_left_eigenvector
#print axioms IceEntropy.Theorem1.lemma1_transpose_op_norm
#print axioms IceEntropy.Theorem1.thm1a_full_bound
#print axioms IceEntropy.Theorem1.thm1b_marginal_mirror
#print axioms IceEntropy.Theorem1.thm1b_marginal_left
#print axioms IceEntropy.Theorem1.thm1b_marginal_right
#print axioms IceEntropy.Theorem1.thm1b_rayleigh_ritz_two_cut
#print axioms IceEntropy.Theorem1.remark_bulk_Ic_P_odd_zero

#print axioms IceEntropy.Theorem2.thm2_schur_spectral_bound
#print axioms IceEntropy.Theorem2.thm2_schur_exp_potential
#print axioms IceEntropy.Theorem2.thm2_spectral_radius_le_norm
#print axioms IceEntropy.Theorem2.thm2_torus_telescoping
#print axioms IceEntropy.Theorem2.thm2_group_conjugated_telescoping
#print axioms IceEntropy.Theorem2.thm2_chain_rule_normalized
#print axioms IceEntropy.Theorem2.thm2_log_partition_gibbs_upper

#print axioms IceEntropy.Theorem3.nagleWeight_pos_even
#print axioms IceEntropy.Theorem3.thm3_nagle_supermultiplicativity
#print axioms IceEntropy.Theorem3.thm3_collatz_wielandt_left_eig
#print axioms IceEntropy.Theorem3.thm3_collatz_wielandt_power_growth
#print axioms IceEntropy.Theorem3.thm3_collatz_wielandt_sym_op_norm
