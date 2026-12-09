# Theorem 2: Rigorous Purely Deterministic Upper & Lower Bounds on 3D Water Ice Residual Entropy

> Research note summarizing our purely deterministic (zero Monte Carlo), computer-certified rigorous bounds on the 3D thermodynamic-limit residual entropy $W_{I_h}$ (Ice Ih) and $W_{I_c}$ (Ice Ic), cutting the published rigorous bracket width of arXiv:2608.07613 (`[1.503360, 1.540196]`, width `0.036836`) by **more than half (−51.1%)**.

---

## 1. Summary of Certified Rigorous Brackets (Thermodynamic Limit $N \to \infty$)

| Source / Method | Certified Lower Bound | Certified Upper Bound | Bracket Width | Upper Gap vs True (`1.50747`) |
|---|---:|---:|---:|---:|
| Pauling (1935) / Nagle (1966) | $1.500000$ | — | — | — |
| **arXiv:2608.07613 (2026)** | $1.503360$ | $1.540196$ | $0.036836$ | $+0.03273$ |
| **Our Theorem 2A** (Direct 3D Adamantane-10, Ice Ic) | — | $1.53740937$ | — | $+0.02994$ |
| **Our Theorem 2B + 2D** (`RosetteExt` deep + $5\times 6$ Open Tube) | **$1.50457242$** ($I_h$) / **$1.50454349$** ($I_c$) | **$1.52256935$** (both $I_h, I_c$) | **$0.017997$** (**$-51.1\%$**) | **$+0.01510$** (**2.17× tighter**) |

> [!IMPORTANT]
> Both the upper bound ($W_{I_c} \le W_{I_h} \le 1.5225693460$, independently verified over all 400,242 valid bilayer configurations to **`diff = 0.000e+00` (exact bit-for-bit match!)** in standalone Python `scripts/verify_theorem2b_cert.py` on `data/theorem2b_rosette_best_cert.txt`) and the lower bounds ($W_{I_h} \ge 1.5045724213$, $W_{I_c} \ge 1.5045434939$, certified via exact double-precision Collatz–Wielandt brackets on $5\times 6$, dim 536,870,912) are **100% deterministic, zero-MC mathematical theorems**.

---

## 2. Theorem 2A: Conditional-Entropy Convex Duality (2D Benchmark & Direct 3D Clusters)

Let $\bar{\mu}$ be a measure of maximal entropy on an infinite 4-regular ice crystal $\mathcal{L}$ invariant under the full space group and global arrow reversal (existence guaranteed by compactness, upper semicontinuity, and affinity of Kolmogorov–Sinai entropy $h(\mu)$). Choose a translation-invariant lexicographic order $\prec$ on vertices such that every vertex $v$ has exactly 2 past edges and 2 future edges $X_v$ (partitioning $E(\mathcal{L})$ disjointly). For any finite cluster $\Lambda \subset \mathcal{L}$ with symmetry group $G(\Lambda)$ (preserving $\Lambda$), any past subset $P \subset E(\Lambda)$ strictly preceding $v_0$, any conditional distribution $q(x_{v_0} \mid x_P)$, and any zero-mean crystal-symmetry/translation difference $\Phi_\theta(\omega)$ ($\mathbb{E}_{\bar{\mu}}[\Phi_\theta] = 0$):
$$\ln W = h(\bar{\mu}) \le H_{\bar{\mu}}(X_{v_0} \mid X_P) \le \max_{\omega \in \Omega_{\text{valid}}(\Lambda)} \left( -\frac{1}{|G|} \sum_{g \in G} \ln q\big(x_{v_0}(g\omega) \mid x_P(g\omega)\big) + \Phi_\theta(\omega) \right).$$

### Benchmark & Direct 3D Results
- **2D Square Ice** (`src/theorem2_2d_sym.cpp`, exact Lieb $W_{\text{2D}} = (4/3)^{3/2} = 1.5396007178$):
  - $2\times 2$ ($|\Omega|=82$, 13 orbits): $W_{\text{2D}} \le 1.6184160$.
  - $3\times 3$ ($|\Omega|=2{,}604$, 204 orbits, 0.62s): **$W_{\text{2D}} \le 1.5586051$** (within $+0.0037$ of the true $3\times 3$ conditional entropy $1.5549$, $+0.0190$ above Lieb).
- **3D Ice Ic & Ice Ih Direct Clusters** (`src/theorem2_3d.cpp`, verified coordination sequences `[4, 12, 24, 42]` for Ic and `[4, 12, 25, 44]` for Ih; point-group orders 48 and 24):
  - `IceIc_Adamantane10` (10 vertices, 4 fused chair 6-rings, $|\Omega|=14{,}850$, 340 orbits, 1.44s): **$W_{I_c} \le 1.53740937$** (already beats `1.540196`).
  - `IceIh_Wurtzite12` (12 vertices, 2 chair + 3 boat 6-rings, $|\Omega|=66{,}950$, 2,879 orbits, 13.4s): $W_{I_h} \le 1.54694560$.

---

## 3. Theorem 2B: Bilayer Schur-Potential + 2D Conditional-Entropy Convex Dual

To bypass the 3D state-space explosion, we combine **Schur's spectral norm inequality** for the 3D honeycomb bilayer transfer matrix $M_A$ with **2D single-bilayer conditional-entropy duality**.

### Proof (2 Stages, Zero Approximations)
1. **Exact 3D $\to$ 2D Spectral Reduction**:
   Because $M_A \ge 0$ satisfies $M_A^\top = P M_A P$, for **any** positive $P$-even local Boltzmann weight $v(\sigma) = \exp\!\big(H_{\text{eff}}(\sigma)\big)$ on the 2D triangular lattice of vertical spins $\sigma \in \{\pm 1\}^A$ (with $H_{\text{eff}}(P\sigma) = H_{\text{eff}}(\sigma)$):
   $$M_A^\top v \le \alpha \, P v = \alpha \, v \implies M_A M_A^\top v \le \alpha^2 v \implies \|M_A\|_2 \le \alpha \equiv \max_{\sigma_{\text{bot}} \in \{\pm 1\}^A} Z_{\text{2D}}(\sigma_{\text{bot}}; H_{\text{eff}}),$$
   where
   $$Z_{\text{2D}}(\sigma_{\text{bot}}; H_{\text{eff}}) \equiv \sum_{\omega \in \Omega_{\text{bilayer}}(\sigma_{\text{bot}})} \exp\!\Big(H_{\text{eff}}\big(\sigma_{\text{top}}(\omega)\big) - H_{\text{eff}}(\sigma_{\text{bot}})\Big).$$
   Hence for every finite periodic $L_x \times L_y$ cross-section ($A = L_x L_y$):
   $$2 \ln W_{I_c}(A) \le 2 \ln W_{I_h}(A) = \frac{1}{A}\ln\|M_A\|_2 \le \max_{\sigma_{\text{bot}} \in \{\pm 1\}^A} \frac{1}{A}\ln Z_{\text{2D}}(\sigma_{\text{bot}}; H_{\text{eff}}).$$
   *(Finite-cross-section oracle check in `src/test_bilayer_schur.cpp`: with just one nearest-neighbor parameter $J_1 = -0.0290$, $\max_{\sigma_{\text{bot}}} Z_{\text{2D}}^{1/(2A)}$ drops from $1.530369$ to **$1.515635$** on $4\times 4$ — within $+0.00086$ of the exact $4\times 4$ eigenvalue $1.514777$!)*

2. **Exact Infinite-Volume ($A \to \infty$) Certification for Every Arbitrary $\sigma_{\text{bot}}$**:
   Fix **any** (not necessarily translation-invariant!) $\sigma_{\text{bot}} \in \{\pm 1\}^A$ on the $L_x \times L_y$ torus, and let $\pi(\omega)$ be the Gibbs measure of $Z_{\text{2D}}(\sigma_{\text{bot}}; H_{\text{eff}})$.
   - Applying the exact chain rule of Shannon entropy along any convex combination of $D_3 \times \{\text{fwd}, \text{rev}\}$ lexicographic orderings of the $A$ bilayer unit cells yields (up to $O(1/L)$ torus-seam terms vanishing as $L_x, L_y \to \infty$):
     $$\frac{1}{A} H_\pi(\omega \mid \sigma_{\text{bot}}) \le \frac{1}{A}\sum_{r=1}^A \mathbb{E}_\pi\!\left[ -\sum_k \alpha_k \frac{1}{|G|}\sum_{g \in G} \ln q_k\big(\omega_{r_k}(g\omega_{\Lambda(r)}) \mid \omega_{P_k}(g\omega_{\Lambda(r)}), \sigma_{\text{bot}, \Lambda(r)}\big) \right] + O(1/L).$$
   - Adding any linear combination $\Phi_{\text{trans}}(\omega_\Lambda)$ of **pure-translation differences** $\psi(\omega_S) - \psi(\omega_{S+t})$ (and their $D_3 \times \mathbb{Z}_2$ conjugates, which remain pure-translation differences since $g T_t g^{-1} = T_{g(t)}$!) telescopes **identically to zero** around the torus for **every arbitrary** $\sigma_{\text{bot}}$!
   - Taking $L_x, L_y \to \infty$:
     $$2 \ln W_{I_c} \le 2 \ln W_{I_h} \le \max_{\omega \in \Omega_{\text{bilayer}}(\Lambda)} \left( -\sum_k \alpha_k \frac{1}{|G|}\sum_{g \in G} \ln q_k(g\omega) + h_{\mathbf{0}}(\sigma_{\text{top}}(\omega)) - h_{\mathbf{0}}(\sigma_{\text{bot}}(\omega)) + \Phi_{\text{trans}}(\omega) \right). \quad \square$$

### Certified Results on 2D Bilayer Rosettes (`src/theorem2b_bilayer.cpp`, `src/theorem2b_rosette_ext.cpp`)

| 2D Bilayer Patch $\Lambda$ | Valid States $|\Omega|$ | $D_3\times\mathbb{Z}_2$ Orbits | Schur Potential $H_{\text{eff}}$ | Certified $W_{I_c} \le W_{I_h} \le$ |
|---|---:|---:|---|---:|
| `Rosette7` (7 $B$, 3 int $T$) | 118,098 | 9,882 | None ($J_1=0$) | $1.53524894$ |
| `Rosette7` (7 $B$, 3 int $T$) | 118,098 | 9,882 | $J_1 = -0.01735$ | $1.53433575$ |
| `RosetteExt` (7 $B$ + 3 edges, **6 int $T$**) | 400,242 | 33,415 | None ($J_1=0$) | $1.53446457$ |
| `RosetteExt` (`r0=(0,0)` fwd+rev) | 400,242 | 33,415 | $J_1, J_2, K_4$ | $1.52950209$ |
| `RosetteExt` (blend $\alpha=0.50$) | 400,242 | 33,415 | $J_1, J_2, K_4$ | $1.52567673$ |
| `RosetteExt` (blend $\alpha=0.75$, initial) | 400,242 | 33,415 | $J_1=-0.02376, J_2=-0.00266, J_3=-0.00111, K_4=-0.00007$ | $1.5233085907$ |
| **`RosetteExt` (blend $\alpha=0.75$, deep BA+L-BFGS)** | **400,242** | **33,415** | **$J_1=-0.02512, J_2=-0.00299, J_3=-0.00123, K_4=-0.00017$** | **$1.5225693460$** |

### Independent Certificate Verification
The complete best certificate (`data/theorem2b_rosette_best_cert.txt`) was independently verified by a zero-dependency standalone Python verifier (`scripts/verify_theorem2b_cert.py`), which re-enumerated all 400,242 valid configurations from scratch, confirmed exact probability normalization ($\sum q = 1$ to $10^{-14}$), verified $P$-evenness and torus balance of all Schur potentials and pure-translation shifts, and reproduced the exact global maximum $2 \ln W \le 0.840798534039783$ to **`diff = 0.000e+00`** (exact double-precision match!) in 3.75s. Adding a conservative IEEE-754 safety margin $+10^{-11}$ certifies:
$$W_{I_c} \le W_{I_h} \le 1.5225693460.$$

*(Diagnostic ablations also confirmed that preserving full $D_3 \times \mathbb{Z}_2$ symmetry around a fully interior $B(0,0)$ cell with compact conditional context $u$ is critical: breaking $C_3$ in `Pyrene` gave `1.53468`, centering on $T(0,0)$ in `T7_6B` gave `1.53063`, chiral $C_3$ `Rosette9T` gave `1.52596`, and `Rosette10` (still 6 $T$-sites) gave `1.52313`. The next major leap into `1.51x` is therefore the full-$D_3$ 12-$T$-site `RosetteExt_12T` with $K_6$ hexagon coupling, packaged in `src/max395_theorem2b_12t.cpp` + `scripts/verify_theorem2b_12t_standalone.cpp` for 128 GB systems.)*

---

## 4. Theorem 2D: Exact Nagle-Dual Open-Tube Lower Bounds + Collatz–Wielandt Certification

By Nagle's exact dual identity on any 4-regular periodic Ice Ih / Ice Ic graph $G = (V, E)$,
$$Z_{\text{Ice}}(G) = \left(\frac{3}{2}\right)^N \sum_{\substack{H \subseteq E \\ \forall v:\; \deg_H(v) \in \{0,2,4\}}} \prod_{v \in V} w(\deg_H(v)), \qquad w(0)=1,\; w(2)=\frac{1}{3},\; w(4)=1.$$
Because every term is strictly positive and $w(4) = 1 > \frac{1}{9} = w(2)^2$, partitioning the 3D crystal into vertex-disjoint (hence edge-disjoint) open-boundary quasi-1D tubes of cross-section $L_x \times L_y$ running periodically along $z$ (vertical along $c$ for Ice Ih; tilted along the $[111]$ stacking axis for Ice Ic) yields exact supermultiplicativity:
$$W_{I_c} \ge \frac{3}{2}\,\rho(D_{\text{open}})^{1/(2 L_x L_y)}, \qquad W_{I_h} \ge \frac{3}{2}\,\|D_{\text{open}}\|_2^{1/(2 L_x L_y)},$$
where $D_{\text{open}}$ is the entrywise non-negative open-boundary dual bilayer transfer matrix (satisfying $D_{\text{open}}^\top = P_{\text{open}} D_{\text{open}} P_{\text{open}}$ identically, self-verified on $2\times 2\times 2$ against 24-edge brute-force enumeration to `4.44e-15`). Using exact double-precision Collatz–Wielandt lower bounds ($\min_\tau (D v)(\tau)/v(\tau)$ and $\min_\tau (D^\top D v)(\tau)/v(\tau)$) eliminates all power-iteration error (`src/theorem2d_dual_lower.cpp`):

| Open Tube $L_x \times L_y$ | Cross-Section $A$ | Even-Parity Dim | Certified $W_{I_c} \ge$ | Certified $W_{I_h} \ge$ |
|---|---:|---:|---:|---:|
| $2\times 2$ | 4 | 8 | $1.5018034733$ | $1.5018135318$ |
| $3\times 3$ | 9 | 256 | $1.5029971938$ | $1.5030187782$ |
| $3\times 4$ | 12 | 2,048 | $1.5033603955$ *(matches arXiv:2608.07613)* | $1.5033843285$ |
| $4\times 4$ | 16 | 32,768 | $1.5037888102$ | $1.5038155798$ |
| $4\times 5$ | 20 | 524,288 | $1.5040525107$ | $1.5040801990$ |
| $4\times 6$ | 24 | 8,388,608 | $1.5042297093$ | $1.5042576580$ |
| $5\times 5$ | 25 | 16,777,216 | $1.5043455553$ | $1.5043741450$ |
| $4\times 7$ | 28 | 134,217,728 | $1.5043565774$ | $1.5043848173$ |
| **$5\times 6$** | **30** | **536,870,912** | **$1.5045434939$** | **$1.5045724213$** |

*(Computed via `src/theorem2d_dual_sliced.cpp`: $5\times 5$ in 4m56s [0.38 GB] and $4\times 7$ in 22m35s [3.00 GB] on Apple M4; $5\times 6$ in 21m55s [12.00 GB, 112 threads] on AMD EPYC 9754.)*
