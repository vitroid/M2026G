# M2026G: Evidence for Strictly Higher Residual Entropy in Hexagonal than Cubic Ice and Certified Deterministic Bounds

[![SWH](https://archive.softwareheritage.org/badge/swh:1:rel:7ab4badd3100fe4499404db8f1192c53b56f0718/)](https://archive.softwareheritage.org/swh:1:rel:7ab4badd3100fe4499404db8f1192c53b56f0718;origin=https://github.com/vitroid/M2026G;visit=swh:1:snp:c108c07487c5f921d86c566f2109e86262d250de)

Reproducibility archive, C++20 solvers, explicit numerical certificates, zero-float interval-arithmetic verifiers, Lean 4 formalization of abstract lemmas, and LaTeX manuscript sources accompanying:

> **Masakazu Matsumoto**, *"Evidence for Strictly Higher Residual Entropy in Hexagonal than Cubic Ice and Certified Deterministic Bounds"*, ChemRxiv (2026).  
> Preprint DOI: [10.26434/chemrxiv.15013629/v1](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013629/v1)

---

## Key Results & Methodological Scope

1. **Theorem 1 ($S_{\mathrm{I_h}} - S_{\mathrm{I_c}}$ Variational Lower Bounds + Strict $Q=0$ MC Evaluation)**:
   - Exact finite-cross-section variational lower bounds (Rényi-2 / Donsker–Varadhan and two-cut exponential-tilt Rayleigh–Ritz) expressing $\ln(W_{\mathrm{I_h}}/W_{\mathrm{I_c}})$ directly in terms of twin-boundary spatial-inversion asymmetry in the zero-flux sector $Q=0$.
   - Fixed-parameter out-of-sample strict $Q=0$ loop Monte Carlo evaluation of the 4-spin witness $o_{\mathrm{hk}}$ up to $L=24$ ($N=18{,}432$ molecules, 40 independent replicas per size, `data/theorem1_sys_check.log`) reveals a size-independent plateau $\delta_{\mathrm{hk}} = +(1.156 \pm 0.039)\times 10^{-3}$ ($+29.6\sigma$ pooled over $L=10\dots 24$, $\chi^2/\mathrm{dof} = 3.18/4$; $+15.7\sigma$ at $L=24$ alone), verified for ergodicity against full-$Q$ post-selection and converged across all $L_z \in \{8, 12, 16, 24, 32\}$.
   - Direct non-perturbative jackknife evaluation of Theorem 1B at pre-fixed tilt $\eta^* = -0.0048$ gives a strict $Q=0$ Monte Carlo lower bound $W_{\mathrm{I_h}}(A) - W_{\mathrm{I_c}}(A) \ge +(1.89 \pm 0.14)\times 10^{-6}$ ($\ln(W_{\mathrm{I_h}}(A)/W_{\mathrm{I_c}}(A)) \ge (1.256 \pm 0.094)\times 10^{-6}$, converted via certified $W_{\mathrm{I_c}} \ge 1.5045434938$) pooled across periodic tubes $A = 100\text{--}576$ ($+13.4\sigma$; $+(1.75 \pm 0.26)\times 10^{-6}$ at $L=24$ alone), providing strong statistical evidence against $S_{\mathrm{I_h}} = S_{\mathrm{I_c}}$ (arXiv:2511.22477). *(An analytic, zero-MC proof that $\liminf_{A\to\infty}\delta_{\mathrm{hk}}(A) > 0$ remains open.)*
2. **Exact 28th-Order Nagle Dual Series**:
   - Exact rational linked-cluster enumeration ($1.77\times 10^{10}$ connected Eulerian subgraphs) confirming equality through $t^{14}$, first splitting at $t^{16}$ ($\Delta u_{16} = +192$, $\Delta W = +6.724\times 10^{-6}$), partial sum $\Delta W(t^{28}) = +4.132\times 10^{-6}$, and Coulomb-phase tail-extrapolation range $\Delta W_{\mathrm{series}} \approx (2.8\text{--}4.1)\times 10^{-6}$.
3. **Theorems 2 & 3 (Computer-Assisted Deterministic, Zero-MC Certified Bounds)**:
   - **Upper Bound (Theorem 2 — Bilayer Schur-Potential + 2D Conditional-Entropy Convex Dual)**: $W_{\mathrm{I_c}} \le W_{\mathrm{I_h}} \le 1.5225693461$ (`RosetteExt`, 400,242 states; verified in **zero-float, 100-bit directed-rounding integer interval arithmetic** to $2\ln W \le 0.840798534039782670$, unrounded $W \le 1.522569346000588$, strictly ceiling-rounded).
   - **Lower Bound (Theorem 3 — Nagle-Dual Open-Tube Collatz–Wielandt Certification)**: $W_{\mathrm{I_h}} \ge 1.5045724212$ and $W_{\mathrm{I_c}} \ge 1.5045434938$ ($5\times 6$ open tube, $A=30$, dim $536{,}870{,}912$, protected by non-negative IEEE-754 forward-error bounds and strict floor rounding).
   - **Certified Bracket Width**: $0.017997$ for Ice I$_{\mathrm{h}}$ (**−51.1%** reduction vs. arXiv:2608.07613's `0.036836`).

### Verification Scope Summary

| Layer | What Is Verified | Method / Assumptions |
|---|---|---|
| **Lean 4 (`lean/IceEntropy/`)** | 20 abstract finite-dimensional algebraic, spectral, and variational lemmas for Lemma 1 and Theorems 1–3. | Lean `v4.36.0` + Mathlib (`lake build` passed), zero `sorry`, standard 3 axioms only. Takes lattice relations ($M_A^\top = P M_A P$, tube embedding, torus-summed $\Phi \equiv 0$) as hypotheses; does not verify numerical certificates. |
| **Theorem 2 Upper Bound** | $W_{\mathrm{I_c}} \le W_{\mathrm{I_h}} \le 1.5225693461$ over all 400,242 valid `RosetteExt` states. | Zero-float 100-bit pure-integer directed-rounding interval arithmetic (`scripts/verify_theorem2b_interval.py`, ~10s, strict ceil). |
| **Theorem 3 Lower Bounds** | $W_{\mathrm{I_h}} \ge 1.5045724212$, $W_{\mathrm{I_c}} \ge 1.5045434938$ (up to $5\times 6$). | Exact Collatz–Wielandt ratios + non-negative IEEE-754 forward-error safety factor $(1-10^{-11})$ + strict floor rounding. |
| **Theorem 1 Large-$L$ Evaluation** | Strict $Q=0$ $\delta_{\mathrm{hk}}$ plateau & direct $B_{\mathrm{RR}}(\eta^*)$ up to $N=18{,}432$. | Strict $Q=0$ Barkema–Newman loop MC (40 independent replicas, ergodicity cross-check, $L_z \le 32$ audit, jackknife). Statistical evidence, not an analytic $A\to\infty$ proof. |

---

## Agent-Native Research Artifact

This repository is packaged as an **Agent-Native Research Artifact** (dual-licensed: **MIT** for code/proofs/certificates/metadata, **CC-BY-4.0** for manuscripts/prose; see `LICENSE`):

- **`AGENTS.md`**: AI-agent entry point, Source-of-Truth Hierarchy, reproduction commands, and extension hooks.
- **`claims.yaml`**: Machine-readable scientific assumptions (`A1`–`A5`), model provenance (`M1`–`M4`), quantitative claims (`C1`–`C6`), and explicit non-claims (`NC1`–`NC5`).
- **`tests/test_claims.py`**: Zero-dependency `unittest` suite verifying all claims, interval-arithmetic certification, logs, and bilingual manuscript synchronization (`python3 -m unittest discover -s tests -v`, ~11 s).
- **`EXPLORATION.md`**: Dead ends, numerical pitfalls, rounding-direction bug fixes, and multi-round adversarial peer-review log.
- **`CITATION.cff`**: Machine-readable citation metadata (CFF 1.2.0) with verified Software Heritage SWHIDs.
- **`.github/ISSUE_TEMPLATE/peer-review.yml`**: Structured open peer-review template for human and AI reviewers.

### Permanent Archive (Software Heritage / ISO/IEC 18670)

Release `v1.0` of this repository is permanently archived on Software Heritage:

- **Release SWHID (`v1.0`)**: [`swh:1:rel:7ab4badd3100fe4499404db8f1192c53b56f0718`](https://archive.softwareheritage.org/swh:1:rel:7ab4badd3100fe4499404db8f1192c53b56f0718;origin=https://github.com/vitroid/M2026G;visit=swh:1:snp:c108c07487c5f921d86c566f2109e86262d250de)
- **Commit SWHID (`v1.0`)**: `swh:1:rev:faec8dd2a95a51658ed0b414c1aa8d9131e51943`
- **Snapshot SWHID**: `swh:1:snp:c108c07487c5f921d86c566f2109e86262d250de`

---

## Quick-Start Independent Verification

### 0. Run the Full Automated Claims & Drift Audit (~11 s, zero external dependencies)
```bash
python3 -m unittest discover -s tests -v
```

### 1. Verify the Theorem 2 Upper-Bound Certificate in Zero-Float Interval Arithmetic (~10 s, zero external dependencies)
Requires only Python 3 standard library (`fractions`, `sys`, `time`) — uses **zero IEEE-754 `float` or `libm` calls**:
```bash
python3 scripts/verify_theorem2b_interval.py data/theorem2b_rosette_best_cert.txt
```
This script parses all certificate parameters as exact `Fraction`s, verifies exact rational weight sum ($\sum_k \alpha_k = 1$), reconstructs all `400,242` valid configurations and $D_3 \times \mathbb{Z}_2$ orbits from the honeycomb bilayer adjacency rules, verifies that every realized local choice lies inside its context support mask, checks $P$-evenness, torus balance, and pure-translation shift bijections, and certifies in 100-bit integer interval arithmetic:
```text
=== RIGOROUS ZERO-FLOAT INTERVAL VERIFICATION PASSED [9.87s] ===
  Precision / scale  : 2^-100 (< 7.89e-31 per ULP, ZERO IEEE-754 floats / libm)
  Rigorous 2 ln W <= : 0.840798534039782670
  Rigorous W_Ih   <= : 1.522569346000588
  CERTIFIED RIGOROUS : W_Ic <= W_Ih <= 1.5225693461
```
*(A faster IEEE-754 double-precision cross-check is also available via `make verify-fast`.)*

### 2. Machine-Check Abstract Algebraic & Variational Lemmas in Lean 4 (Zero `sorry`, Standard Axioms Only)
Requires Lean 4 (`v4.36.0`, managed via `elan`):
```bash
cd lean && lake exe cache get && lake build
```
Verifies all 20 abstract headline theorems across `IceEntropy/Theorem1.lean`, `IceEntropy/Theorem2.lean`, and `IceEntropy/Theorem3.lean`, printing exact axiom dependencies (`[propext, Classical.choice, Quot.sound]` only).

### 3. Reproduce Theorem 3 Open-Tube Lower Bounds (Collatz–Wielandt Certification)
Requires a C++20 compiler with OpenMP (`g++` $\ge$ 11):
```bash
# Full double-precision certification for small tubes 2x2 .. 4x5 (matches Table 3 & data/theorem2d_small.log):
g++ -O3 -std=c++20 -march=native -fopenmp src/theorem2d_dual_lower.cpp -o bin/theorem2d_dual_lower
./bin/theorem2d_dual_lower

# Memory-compressed sliced engine with float warmup + 2 double CW passes (differs by ~1e-8 on 4x5 vs full-double above):
g++ -O3 -std=c++20 -march=native -fopenmp src/theorem2d_dual_sliced.cpp -o bin/theorem2d_dual_sliced
./bin/theorem2d_dual_sliced 4 6 12 4   # matches data/theorem2d_4x6.log (~2 min)
./bin/theorem2d_dual_sliced 5 5 12 4   # ~5 min, 0.38 GB RAM
./bin/theorem2d_dual_sliced 4 7 12 4   # ~23 min, 3.0 GB RAM
./bin/theorem2d_dual_sliced 5 6 12 4   # ~22 min on 112 threads, 12.0 GB RAM
```
*(Note: Pre-archived `5x5`, `4x7`, and `5x6` logs were printed with round-to-nearest `%.10f`; the manuscript conservatively decrements those entries by $10^{-10}$ to guarantee strict downward floor rounding.)*

### 4. Reproduce Theorem 1 Strict $Q=0$ Systematic Audit & Twin-Boundary MC Evaluation
```bash
# Full strict Q=0 audit: exact 3x4 TM finite-Lz + Q=0 ergodicity check + Lz=8..32 convergence + L=6..24 jackknife:
g++ -O3 -std=c++20 -march=native -fopenmp src/theorem1_sys_check.cpp -o bin/theorem1_sys_check
./bin/theorem1_sys_check

# Original unrestricted full-Q production run (for comparison):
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
| `AGENTS.md`, `claims.yaml`, `EXPLORATION.md` | Agent-Native entry point, machine-readable claims/non-claims, and dead-end/review log |
| `tests/test_claims.py` | Automated stdlib `unittest` suite verifying Claims `C1`–`C6` and bilingual LaTeX sync |
| `CITATION.cff`, `LICENSE`, `.github/ISSUE_TEMPLATE/` | CFF 1.2.0 metadata, dual MIT/CC-BY-4.0 license, and open peer-review Issue template |
| `lean/IceEntropy.lean` & `lean/IceEntropy/Theorem{1,2,3}.lean` | Lean 4 (`v4.36.0` + Mathlib) formalization of abstract lemmas for Lemma 1 & Theorems 1–3 (zero `sorry`) |
| `paper/M2026G_chemrxiv.tex` / `.pdf` | English ChemRxiv manuscript (LaTeX + vector PGFPlots figures) |
| `paper/M2026G_ja.tex` / `.pdf` | Full Japanese translation (LuaLaTeX / `ltjsarticle`) |
| `THEOREM1_NOTE.md` | Detailed derivation, strict $Q=0$ systematic audit, and MC tables for Theorem 1 |
| `THEOREM2_NOTE.md` | Detailed derivation, ablations, and certified tables for Theorems 2 & 3 |
| `src/optimize_p_odd_basis.cpp` | Exhaustive discovery of the optimal 4-spin $P$-odd witness `o_hockey` |
| `src/theorem1_sys_check.cpp` | Full strict $Q=0$ Theorem 1 audit (exact $3\times 4$ TM $L_z$, ergodicity, $L_z\le 32$, jackknife, direct $\eta^*$) |
| `src/theorem1_witness_prod.cpp` | Earlier unrestricted full-$Q$ twin-boundary MC run ($L=6\dots 24$) |
| `src/theorem2_2d_sym.cpp` | 2D Square Ice convex-duality benchmark (`1.5586` vs. Lieb `1.5396`) |
| `src/theorem2_3d.cpp` | Direct 3D cluster convex dual (`Adamantane10`: `1.5374`, `Wurtzite12`: `1.5469`) |
| `src/test_bilayer_schur.cpp` | Exact $3\times 4$ & $4\times 4$ finite-cross-section Schur-potential oracle |
| `src/theorem2b_rosette_sweep.cpp` | Deep BA+L-BFGS solver on `RosetteExt` certifying `1.5225693461` |
| `src/max395_theorem2b_12t.cpp` | 12-$T$-site, 36-edge, $D_3\times\mathbb{Z}_2$ solver with $K_6$ coupling |
| `src/theorem2d_dual_lower.cpp` | Full double-precision Collatz–Wielandt certifier for small tubes ($2\times 2\dots 4\times 5$, floor-rounded) |
| `src/theorem2d_dual_sliced.cpp` | $32\times$-memory-reduced, site-factorized Collatz–Wielandt lower-bound engine (floor-rounded) |
| `scripts/verify_theorem2b_interval.py` | **Zero-float, 100-bit pure-integer rigorous interval-arithmetic verifier** for `RosetteExt` |
| `scripts/verify_theorem2b_cert.py` | Fast IEEE-754 double-precision standalone cross-check verifier |
| `scripts/verify_theorem2b_12t_standalone.cpp` | Independently written C++ verifier for 12-$T$-site certificates |
| `data/theorem2b_rosette_best_cert.txt` | Complete certified upper-bound parameter file (`1.5225693461`) |
| `data/theorem1_sys_check.log` | Verbatim strict $Q=0$ Theorem 1 systematic-error & direct $\eta^*$ MC audit log |
| `data/theorem2d_small.log`, `4x6.log`, `5x5.log`, `4x7.log`, `5x6.log` | Verbatim Collatz–Wielandt lower-bound certification logs |
| `data/series_3d_28.txt` | Exact rational 28th-order Nagle dual series output |
| `Makefile` | One-command build & verification (`make verify`, `make paper`) |

---

## Building the Manuscripts

```bash
# English ChemRxiv PDF:
cd paper && pdflatex M2026G_chemrxiv.tex && pdflatex M2026G_chemrxiv.tex

# Japanese PDF:
cd paper && lualatex M2026G_ja.tex && lualatex M2026G_ja.tex
```

---

## Acknowledgments & Transparency
Supported by JSPS KAKENHI Grant No. 24K22187, JSPS J-PEAKS Grant No. JPJS00420230010, and the Research Center for Computational Science (Project No. 26-IMS-C031). In accordance with ChemRxiv and COPE guidelines, generative AI tools (Google Antigravity / Gemini and Claude) assisted with derivations, code implementation, verifier implementation, internal peer review, and drafting. Because AI assistance was involved in both solvers and verifiers, verification independence is safeguarded by reconstructing the bilayer geometry axiomatically, verifying the upper-bound certificate in zero-float 100-bit integer interval arithmetic, cross-checking distinct algorithms on small lattices, and releasing all code and certificates openly for third-party audit. All scientific content, calculations, and verification outputs were reviewed and are taken full responsibility for by the author.
