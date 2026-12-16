# AGENTS.md — AI-Agent Entry Point for M2026G

This repository is structured as an **Agent-Native Research Artifact** for:

> **Masakazu Matsumoto**, *Evidence for Strictly Higher Residual Entropy in Hexagonal than Cubic Ice and Certified Deterministic Bounds* (2026).  
> Preprint: https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013629/v1

## 1. Source-of-Truth Hierarchy

Treat files in the following authority order when inspecting, auditing, or extending this work:

1. **Executable logic, verifiers, formal proofs, & automated assertions**:
   - `scripts/verify_theorem2b_interval.py` (zero-float 100-bit pure-integer interval-arithmetic verifier for Theorem 2)
   - `src/theorem1_sys_check.cpp`, `src/theorem2d_dual_lower.cpp`, `src/theorem2d_dual_sliced.cpp`, `src/optimize_p_odd_basis.cpp`, `src/ice3d_series.cpp`
   - `lean/IceEntropy.lean` & `lean/IceEntropy/Theorem{1,2,3}.lean` (pinned to Lean `v4.36.0` / `mathlib4` commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`)
   - `data/theorem2b_rosette_best_cert.txt`, `data/theorem1_sys_check.log`, `data/theorem2d_small.log`, `data/theorem2d_4x6.log`, `data/theorem2d_5x5.log`, `data/theorem2d_4x7.log`, `data/theorem2d_5x6.log`, `data/series_3d_28.txt`
   - `tests/test_claims.py`
2. **Machine-readable scientific specification**: `claims.yaml` (assumptions `A1`-`A5`, model provenance `M1`-`M4`, quantitative claims `C1`-`C6`, explicit non-claims `NC1`-`NC5`).
3. **Exploration & review record**: `EXPLORATION.md` (dead ends, numerical pitfalls, rounding-direction bugs, multi-round adversarial peer-review log).
4. **Human-readable manuscript renderings**: `paper/M2026G_chemrxiv.tex` (English) / `.pdf`, `paper/M2026G_ja.tex` (Japanese) / `.pdf`, `README.md`, `THEOREM1_NOTE.md`, `THEOREM2_NOTE.md`.

If any discrepancy is detected between a manuscript and the code/certificates/`claims.yaml`, **treat it as a bug** and open a `peer-review` Issue or PR.

## 2. Environment & Verification Commands

- **Fast automated verification (< 15 s, zero third-party Python dependencies)**: Python 3.10+.
- **C++20 solvers**: `g++ >= 11` with OpenMP (`Makefile` defaults to `/opt/homebrew/bin/g++-16` on macOS).
- **Lean 4 formalization**: `elan` + Lean `v4.36.0` (auto-selected via `lean/lean-toolchain`).

```bash
# 1. Verify all scientific claims C1-C6, interval upper bound, logs, and bilingual manuscript sync (~11 s)
python3 -m unittest discover -s tests -v

# 2. Standalone zero-float 100-bit interval-arithmetic verification of Theorem 2 (~10 s)
python3 scripts/verify_theorem2b_interval.py data/theorem2b_rosette_best_cert.txt

# 3. Machine-check all 20 abstract algebraic/variational lemmas in Lean 4 (zero sorry)
cd lean && lake exe cache get && lake build

# 4. Reproduce Theorem 1 strict Q=0 systematic audit (~4 min on 10 cores)
g++ -O3 -std=c++20 -march=native -fopenmp src/theorem1_sys_check.cpp -o bin/theorem1_sys_check
./bin/theorem1_sys_check

# 5. Reproduce Theorem 3 open-tube Collatz-Wielandt lower bounds (floor-rounded)
g++ -O3 -std=c++20 -march=native -fopenmp src/theorem2d_dual_lower.cpp -o bin/theorem2d_dual_lower
./bin/theorem2d_dual_lower
g++ -O3 -std=c++20 -march=native -fopenmp src/theorem2d_dual_sliced.cpp -o bin/theorem2d_dual_sliced
./bin/theorem2d_dual_sliced 4 6 12 4
```

## 3. Core Assumptions & Explicit Non-Claims

Read `claims.yaml` (`assumptions` and `non_claims`) before extrapolating or citing:

- **Core assumptions**: Strictly degenerate Bernal-Fowler 2-in/2-out ice rules (`A1`); irreducibility and dominance of the `Q = 0` transfer-matrix block for Theorem 1 (`A2`, verified up to `A = 24`, NOT required by Theorem 2); standard 3D boundary-condition independence (`A3`); persistence of the `Q = 0` asymmetry plateau beyond `L = 24` when interpreting Theorem 1 in the bulk limit (`A4`).
- **Parameter / data provenance**: `o_hk` and `eta1 = -0.0015` chosen on exact `4x5` TM (`chosen_in_regime`); `eta* = -0.0048` pre-fixed prior to the strict `Q = 0` audit; Theorem 2 `RosetteExt` potentials/logits/shifts optimized (`fitted`) but mathematically certified independent of optimization via zero-float 100-bit interval arithmetic; Theorem 3 and 28th-order series use exact Nagle (1966) weights (`literature`).
- **Explicit non-claims (do NOT over-extrapolate)**:
  - `NC1`: Not a zero-MC analytic proof of `S_Ih > S_Ic` at `A -> inf`.
  - `NC2`: Open-tube `W_Ih^open(5x6) > W_Ic^open(5x6)` is a boundary effect, not a bulk proof.
  - `NC3`: Lean 4 verifies the 20 abstract finite-dimensional lemmas, not lattice geometry, certificates, or MC.
  - `NC4`: Nagle series tail range `(2.8-4.1)e-6` is corroborative, not rigorous.

## 4. Open Extension Hooks (For Forking Agents & Researchers)

1. **Tighten Theorem 2 upper bound into `1.51x`**: Run `bash scripts/run_max395.sh` (`src/max395_theorem2b_12t.cpp`, 12-$T$-site, 36-edge, 291,776,418 states with $K_6$ hexagon coupling, 64-128 GB RAM) and write a zero-float interval-arithmetic verifier extending `scripts/verify_theorem2b_interval.py` to 12 $T$-sites.
2. **Push Theorem 3 open-tube lower bounds**: Run `src/theorem2d_dual_sliced.cpp` on `4x8` (`A = 32`, 48 GB RAM) or extend bit-packing to `5x7` / `6x6`, adding directed-rounding C++ `fesetround(FE_DOWNWARD)` certification.
3. **Analytic proof of `liminf_{A->inf} delta_hk(A) > 0`**: Establish a zero-MC lower bound on twin-boundary inversion asymmetry in the 3D gapless $U(1)$ Coulomb phase (possibly via reflection positivity along the $c$-axis or loop-gas expansion of $P_{\mathrm{Twin}}$).
4. **End-to-end Lean 4 formalization**: Combine `thm2_torus_telescoping`, `thm2_chain_rule_normalized`, and `thm2_log_partition_gibbs_upper` in `lean/IceEntropy/Theorem2.lean` with a formalized finite-$L$ seam bound and lattice incidence graph.
5. **Open peer review**: Submit structured verification reports, counterexamples, or critiques using `.github/ISSUE_TEMPLATE/peer-review.yml`.
