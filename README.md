# M2026G: Hexagonal Ice Has Strictly Higher Residual Entropy than Cubic Ice

Reproducibility archive, C++20 solvers, explicit numerical certificates, standalone verifiers, and LaTeX manuscript sources accompanying:

> **Masakazu Matsumoto**, *"Hexagonal Ice Has Strictly Higher Residual Entropy than Cubic Ice"*, ChemRxiv (2026).  
> Preprint DOI: [10.26434/chemrxiv.15013629/v1](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013629/v1)

---

## Key Results Summary

1. **Theorem 1 ($S_{\mathrm{I_h}} > S_{\mathrm{I_c}}$ via Spatial-Inversion Asymmetry)**:
   - Exact finite-cross-section variational lower bounds (Rényi-2 / Donsker–Varadhan and two-cut exponential-tilt Rayleigh–Ritz) expressing $\ln(W_{\mathrm{I_h}}/W_{\mathrm{I_c}})$ directly in terms of twin-boundary inversion asymmetry.
   - Zero-overfitting Monte Carlo evaluation of the optimal 4-spin witness $o_{\mathrm{hk}}$ up to $L=24$ ($N=18{,}432$ molecules) reveals a size-independent plateau $\delta_{\mathrm{hk}} = +(1.275 \pm 0.036)\times 10^{-3}$ ($>35\sigma$ combined; $+20.3\sigma$ at $L=24$), giving a non-perturbative lower bound $W_{\mathrm{I_h}} - W_{\mathrm{I_c}} \ge +(1.28 \pm 0.07)\times 10^{-6}$ (implying $W_{\mathrm{I_h}} - W_{\mathrm{I_c}} \approx (2.5\text{--}3.0)\times 10^{-6}$) and directly refuting the $S_{\mathrm{I_h}} = S_{\mathrm{I_c}}$ claim of arXiv:2511.22477.
2. **Exact 28th-Order Nagle Dual Series**:
   - Exact rational linked-cluster enumeration ($1.77\times 10^{10}$ connected Eulerian subgraphs) confirming exact equality of Ice I$_{\mathrm{h}}$ and Ice I$_{\mathrm{c}}$ through $t^{14}$, exact first splitting at $t^{16}$ ($\Delta u_{16} = +192$, $\Delta W = +6.724\times 10^{-6}$), and $\Delta W(t^{28}) = +4.132\times 10^{-6}$.
3. **Theorems 2 & 3 (100% Deterministic, Zero-MC Certified Bounds)**:
   - **Upper Bound (Bilayer Schur-Potential + 2D Conditional-Entropy Convex Dual)**: $W_{\mathrm{I_c}} \le W_{\mathrm{I_h}} \le 1.5225693460$ (`RosetteExt`, 400,242 states; independently verified to `diff = 0.000e+00`).
   - **Lower Bound (Nagle-Dual Open-Tube Collatz–Wielandt Certification)**: $W_{\mathrm{I_h}} \ge 1.5045724213$ and $W_{\mathrm{I_c}} \ge 1.5045434939$ ($5\times 6$ open tube, $A=30$, dim $536{,}870{,}912$).
   - **Certified Bracket Width**: $0.017997$ for Ice I$_{\mathrm{h}}$ (**−51.1%** reduction vs. arXiv:2608.07613's `0.036836`).

---

## Quick-Start Independent Verification

### 1. Machine-Check All Mathematical Proofs in Lean 4 (Zero `sorry`, Standard Axioms Only)
Requires Lean 4 (`v4.36.0`, managed via `elan`):
```bash
cd lean && lake exe cache get && lake build
```
Verifies all 20 headline theorems across `IceEntropy/Theorem1.lean` (Lemma 1, Theorem 1A/1B, twin-boundary marginals, bulk $P$-odd zero control), `IceEntropy/Theorem2.lean` (Stage 1 Schur spectral reduction, Stage 2 torus telescoping, group-conjugated shift cancellation, chain-rule normalization, Gibbs convex-dual upper bound), and `IceEntropy/Theorem3.lean` (Nagle weights, open-tube supermultiplicativity, Collatz–Wielandt lower bounds for Ice I$_{\mathrm{c}}$ and Ice I$_{\mathrm{h}}$), printing exact axiom dependencies (`[propext, Classical.choice, Quot.sound]` only).

### 2. Verify the Theorem 2 Upper-Bound Certificate (3.7 s, zero external dependencies)
Requires only Python 3 standard library (`math`, `sys`, `time`):
```bash
python3 scripts/verify_theorem2b_cert.py data/theorem2b_rosette_best_cert.txt
```
This script independently re-enumerates all `400,242` valid 24-edge bilayer patch configurations from scratch, checks exact probability normalization ($\sum q = 1$ to $10^{-14}$), checks $P$-evenness and torus balance of all Schur potentials $(J_1, J_2, J_3, K_4)$ and pure-translation shifts, and certifies:
```text
C++ claimed 2 ln W : 0.840798534039783
Python exact max   : 0.840798534039783  (diff = 0.000e+00)
CERTIFIED RIGOROUS : W_Ic <= W_Ih <= 1.5225693460
```

### 3. Reproduce Theorem 3 Open-Tube Lower Bounds (Collatz–Wielandt Certification)
Requires a C++20 compiler with OpenMP (`g++` $\ge$ 11):
```bash
g++ -O3 -std=c++20 -march=native -fopenmp src/theorem2d_dual_sliced.cpp -o bin/theorem2d_dual_sliced

# Fast laptop checks (~4s for 4x5, ~5 min for 5x5 [0.38 GB RAM], ~23 min for 4x7 [3.0 GB RAM]):
./bin/theorem2d_dual_sliced 4 5 12 4
./bin/theorem2d_dual_sliced 5 5 12 4
./bin/theorem2d_dual_sliced 4 7 12 4

# High-core workstation (~22 min on 112 threads, 12.0 GB RAM):
./bin/theorem2d_dual_sliced 5 6 12 4
```

### 4. Reproduce Theorem 1 Twin-Boundary Witness Evaluation
```bash
g++ -O3 -std=c++20 -march=native -fopenmp src/theorem1_witness_prod.cpp -o bin/theorem1_witness_prod
./bin/theorem1_witness_prod
```

### 5. Scale-Up 12-$T$-Site Upper-Bound Solver (64–128 GB RAM workstations)
```bash
bash scripts/run_max395.sh
```
Compiles and runs `src/max395_theorem2b_12t.cpp` (291,776,418 states; 24,316,362 $D_3\times\mathbb{Z}_2$ orbits; includes 6-spin hexagon coupling $K_6$) followed by independent verification with `scripts/verify_theorem2b_12t_standalone.cpp`.

---

## Repository Structure

| Path | Description |
|---|---|
| `lean/IceEntropy.lean` & `lean/IceEntropy/Theorem{1,2,3}.lean` | Lean 4 (`v4.36.0` + Mathlib) machine-checked formal proofs of Lemma 1 & Theorems 1–3 (zero `sorry`) |
| `paper/ice_entropy_chemrxiv.tex` / `.pdf` | English ChemRxiv manuscript (LaTeX + vector PGFPlots figures) |
| `paper/ice_entropy_ja.tex` / `.pdf` | Full Japanese translation (LuaLaTeX / `ltjsarticle`) |
| `THEOREM1_NOTE.md` | Detailed derivation and MC tables for Theorem 1 |
| `THEOREM2_NOTE.md` | Detailed derivation, ablations, and certified tables for Theorems 2 & 3 |
| `src/optimize_p_odd_basis.cpp` | Exhaustive discovery of the optimal 4-spin $P$-odd witness `o_hockey` |
| `src/theorem1_witness_prod.cpp` | Zero-overfitting twin-boundary MC verifier ($L=6\dots 24$, $N \le 18{,}432$) |
| `src/theorem2_2d_sym.cpp` | 2D Square Ice convex-duality benchmark (`1.5586` vs. Lieb `1.5396`) |
| `src/theorem2_3d.cpp` | Direct 3D cluster convex dual (`Adamantane10`: `1.5374`, `Wurtzite12`: `1.5469`) |
| `src/test_bilayer_schur.cpp` | Exact $3\times 4$ & $4\times 4$ finite-cross-section Schur-potential oracle |
| `src/theorem2b_rosette_sweep.cpp` | Deep BA+L-BFGS solver on `RosetteExt` certifying `1.5225693460` |
| `src/max395_theorem2b_12t.cpp` | 12-$T$-site, 36-edge, $D_3\times\mathbb{Z}_2$ solver with $K_6$ coupling |
| `src/theorem2d_dual_sliced.cpp` | $32\times$-memory-reduced, site-factorized Collatz–Wielandt lower-bound engine |
| `scripts/verify_theorem2b_cert.py` | Zero-dependency standalone Python verifier for `RosetteExt` certificates |
| `scripts/verify_theorem2b_12t_standalone.cpp` | Independently written C++ verifier for 12-$T$-site certificates |
| `data/theorem2b_rosette_best_cert.txt` | Complete certified upper-bound parameter file (`1.5225693460`) |
| `data/theorem2d_5x5.log`, `4x7.log`, `5x6.log` | Verbatim Collatz–Wielandt lower-bound certification logs |
| `data/series_3d_28.txt` | Exact rational 28th-order Nagle dual series output |
| `Makefile` | One-command build & independent verification (`make verify`, `make paper`) |

---

## Building the Manuscripts

```bash
# English ChemRxiv PDF:
cd paper && pdflatex ice_entropy_chemrxiv.tex && pdflatex ice_entropy_chemrxiv.tex

# Japanese PDF:
cd paper && lualatex ice_entropy_ja.tex && lualatex ice_entropy_ja.tex
```

---

## Acknowledgments & Transparency
Supported by JSPS KAKENHI Grant No. 24K22187, JSPS J-PEAKS Grant No. JPJS00420230010, and the Research Center for Computational Science (Project No. 26-IMS-C031). In accordance with ChemRxiv and COPE guidelines, generative AI tools (Google Antigravity / Gemini) assisted with derivations, code implementation, verification, and drafting; all scientific content, calculations, and verification outputs were reviewed and are taken full responsibility for by the author.
