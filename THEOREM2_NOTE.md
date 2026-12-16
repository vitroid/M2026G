# Theorems 2 & 3: Deterministic Computer-Assisted Upper & Lower Bounds on 3D Water Ice Residual Entropy

> Research note summarizing our deterministic (zero Monte Carlo), computer-certified bounds on the 3D thermodynamic-limit residual entropy $W_{I_h}$ (Ice Ih) and $W_{I_c}$ (Ice Ic), cutting the published rigorous bracket width of arXiv:2608.07613 (`[1.503360, 1.540196]`, width `0.036836`) by **more than half (−51.1%)**.

---

## 1. Summary of Certified Deterministic Brackets (Thermodynamic Limit $N \to \infty$)

| Source / Method | Certified Lower Bound (floor) | Certified Upper Bound (ceil) | Bracket Width | Upper Gap vs Bulk (`1.50747`) |
|---|---:|---:|---:|---:|
| Pauling (1935) / Onsager–Dupuis (1960) | $1.500000$ | — | — | — |
| **arXiv:2608.07613 (2026)** | $1.503360$ | $1.540196$ | $0.036836$ | $+0.03273$ |
| **Direct 3D Benchmark** (Adamantane-10, Ice Ic only) | — | $1.53740937$ | — | $+0.02994$ |
| **Theorems 2 & 3** (`RosetteExt` interval-verified + $5\times 6$ Open Tube) | **$1.5045724212$** ($I_h$) / **$1.5045434938$** ($I_c$) | **$1.5225693461$** (both $I_h, I_c$) | **$0.017997$** (**$-51.1\%$**) | **$+0.01510$** (**2.17× tighter**) |

> [!IMPORTANT]
> Both the upper bound ($W_{I_c} \le W_{I_h} \le 1.5225693461$, verified in **zero-float, 100-bit pure-integer directed-rounding interval arithmetic** over all 400,242 valid configurations in `scripts/verify_theorem2b_interval.py`, unrounded $1.522569346000588$, strictly ceiling-rounded) and the lower bounds ($W_{I_h} \ge 1.5045724212$, $W_{I_c} \ge 1.5045434938$, certified via Collatz–Wielandt min-ratios with non-negative IEEE-754 forward-error safety factor $(1-10^{-11})$ and strict floor rounding on $5\times 6$, dim 536,870,912) are **deterministic, zero-MC computer-assisted mathematical bounds**.

---

## 2. Direct 3D Conditional-Entropy Benchmark

- **2D Square Ice** (`src/theorem2_2d_sym.cpp`, exact Lieb $W_{\text{2D}} = (4/3)^{3/2} = 1.5396007178$): $3\times 3$ ($|\Omega|=2{,}604$, 204 orbits) gives $W_{\text{2D}} \le 1.5586051$.
- **3D Direct Clusters** (`src/theorem2_3d.cpp`): `IceIc_Adamantane10` ($|\Omega|=14{,}850$, 340 orbits) gives $W_{I_c} \le 1.53740937$; `IceIh_Wurtzite12` ($|\Omega|=66{,}950$, 2,879 orbits) gives $W_{I_h} \le 1.54694560$.

---

## 3. Theorem 2: Bilayer Schur-Potential + 2D Conditional-Entropy Convex Dual

### Two-Stage Proof Summary
1. **Stage 1 (Exact 3D $\to$ 2D Spectral Reduction on full $\{\pm 1\}^A$)**: For any $P$-even, $G$-invariant local potential $H_{\text{eff}}(\sigma) = \sum_r h_r(\sigma)$ and $v(\sigma) = \exp(H_{\text{eff}}(\sigma))$, $Pv = v$ and $M_A^\top = P M_A P$ imply $M_A M_A^\top v \le \alpha^2 v$, whence for every finite periodic $L_x \times L_y$ cross-section:
   $$2\ln W_{I_c}(A) \le 2\ln W_{I_h}(A) = \frac{1}{A}\ln\|M_A\|_2 \le \max_{\sigma_{\text{bot}}} \frac{1}{A}\ln Z_{\text{2D}}(\sigma_{\text{bot}}; H_{\text{eff}}).$$
2. **Stage 2 (Uniform Finite-$L$ Bound for Arbitrary $\sigma_{\text{bot}}$ and $L\to\infty$)**: For any $L_x, L_y > 2R$, arbitrary $\sigma_{\text{bot}}$, and every $g \in G$, assigning $q_k$ on interior cells and $q_{\text{seam}} = 1/3$ on the at most $2R(L_x + L_y)$ seam cells yields a valid normalized joint distribution on the torus, while $G$-invariance of the torus sum of $H_{\text{eff}}$ and $G$-conjugated pure-translation telescoping of $\Phi_{\text{trans}}(g\omega)$ yield the uniform finite-size bound
   $$2\ln W_{I_c}(A) \le 2\ln W_{I_h}(A) \le M_{\text{cert}} + \frac{2R(L_x + L_y)}{L_x L_y}(C_{\text{loc}} - M_{\text{cert}})_+,$$
   with $M_{\text{cert}} = \max_{\omega\in\Omega_{\text{bilayer}}(\Lambda)} \frac{1}{|G|}\sum_{g\in G} \big(-\sum_k \alpha_k \ln q_k(g\omega) + h_{\mathbf{0}}(\sigma_{\text{top}}(g\omega)) - h_{\mathbf{0}}(\sigma_{\text{bot}}(g\omega)) + \Phi_{\text{trans}}(g\omega)\big)$.

### Certified Results on 2D Bilayer Rosettes

| 2D Bilayer Patch $\Lambda$ | Valid States $|\Omega|$ | $D_3\times\mathbb{Z}_2$ Orbits | Schur Potential $H_{\text{eff}}$ | Certified $W_{I_c} \le W_{I_h} \le$ |
|---|---:|---:|---|---:|
| `Rosette7` (7 $B$, 3 int $T$) | 118,098 | 9,882 | None ($J_1=0$) | $1.53524894$ |
| `Rosette7` (7 $B$, 3 int $T$) | 118,098 | 9,882 | $J_1 = -0.01735$ | $1.53433575$ |
| `RosetteExt` (7 $B$ + 3 edges, **6 int $T$**) | 400,242 | 33,415 | None ($J_1=0$) | $1.53446457$ |
| `RosetteExt` (`r0=(0,0)` fwd+rev) | 400,242 | 33,415 | $J_1, J_2, K_4$ | $1.52950209$ |
| `RosetteExt` (blend $\alpha=0.50$) | 400,242 | 33,415 | $J_1, J_2, K_4$ | $1.52567673$ |
| `RosetteExt` (blend $\alpha=0.75$, initial) | 400,242 | 33,415 | $J_1=-0.02376, J_2=-0.00266, J_3=-0.00111, K_4=-0.00007$ | $1.5233085907$ |
| **`RosetteExt` (blend $\alpha=0.75$, deep BA+L-BFGS)** | **400,242** | **33,415** | **$J_1=-0.02512, J_2=-0.00299, J_3=-0.00123, K_4=-0.00017$** | **$1.5225693461$** |

### Zero-Float Rigorous Interval-Arithmetic Verification
`scripts/verify_theorem2b_interval.py` verifies `data/theorem2b_rosette_best_cert.txt` in ~10 s with zero IEEE-754 floats and zero `libm` calls (exact `Fraction` parsing, exact rational $\sum_k \alpha_k = 1$, axiomatic bilayer geometry reconstruction, 100-bit fixed-point integer interval arithmetic with proved Taylor remainder bounds), certifying:
$$2\ln W_{I_c} \le 2\ln W_{I_h} \le 0.840798534039782670, \qquad W_{I_c} \le W_{I_h} \le 1.5225693461.$$

---

## 4. Theorem 3: Nagle-Dual Open-Tube Lower Bounds + Collatz–Wielandt Certification

Partitioning a large periodic Ice Ih or Ice Ic crystal into vertex-disjoint (hence edge-disjoint) open-boundary $L_x \times L_y \times L_z$ tubes and omitting all inter-tube edges drops only non-negative terms in Nagle's loop-gas sum, while $w(0) = 1$ gives exact factorization with zero boundary penalty:
$$W_{I_c} \ge \frac{3}{2}\left(\min_\tau \frac{(D_{\text{open}} v)(\tau)}{v(\tau)}\right)^{1/(2A)}, \qquad W_{I_h} \ge \frac{3}{2}\left(\min_\tau \frac{(D_{\text{open}}^\top D_{\text{open}} v)(\tau)}{v(\tau)}\right)^{1/(4A)}.$$
Because $D_{\text{open}} v$ involves only additions and multiplications of strictly non-negative numbers (zero cancellation), Higham's IEEE-754 forward-error bound ($K_{\text{sliced}} \le (2^{2L_x}+1) + 5L_x(L_y-1) \le 1{,}150$, $K_{\text{dense}} \le L_y(2^{2L_x}+1) \le 1{,}285$; $K < 1{,}300$) yields relative error $< 3.0\times 10^{-13}$, more than $30\times$ smaller than the downward safety factor $(1 - 10^{-11})$ applied uniformly in both `theorem2d_dual_lower.cpp` and `theorem2d_dual_sliced.cpp`. All table entries below are strictly floor-rounded to 10 decimal places (with pre-archived round-to-nearest `5x5`, `4x7`, and `5x6` logs conservatively decremented by $10^{-10}$).

| Open Tube $L_x \times L_y$ | $A$ | Even-Parity Dim | Certified $W_{I_c} \ge$ | Certified $W_{I_h} \ge$ | Source / Log |
|---|---:|---:|---:|---:|---|
| $2\times 2$ | 4 | 8 | $1.5018034732$ | $1.5018135318$ | `data/theorem2d_small.log` |
| $3\times 3$ | 9 | 256 | $1.5029971938$ | $1.5030187781$ | `data/theorem2d_small.log` |
| $3\times 4$ | 12 | 2,048 | $1.5033603955$ | $1.5033843285$ | `data/theorem2d_small.log` |
| $4\times 4$ | 16 | 32,768 | $1.5037888101$ | $1.5038155797$ | `data/theorem2d_small.log` |
| $4\times 5$ | 20 | 524,288 | $1.5040525106$ | $1.5040801990$ | `data/theorem2d_small.log` |
| $4\times 6$ | 24 | 8,388,608 | $1.5042297276$ | $1.5042577492$ | `data/theorem2d_4x6.log` |
| $5\times 5$ | 25 | 16,777,216 | $1.5043455552$ | $1.5043741449$ | `data/theorem2d_5x5.log` ($-10^{-10}$) |
| $4\times 7$ | 28 | 134,217,728 | $1.5043565773$ | $1.5043848172$ | `data/theorem2d_4x7.log` ($-10^{-10}$) |
| **$5\times 6$** | **30** | **536,870,912** | **$1.5045434938$** | **$1.5045724212$** | `data/theorem2d_5x6.log` ($-10^{-10}$) |
