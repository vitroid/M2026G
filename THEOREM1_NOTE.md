# Theorem 1: Variational Lower Bounds on $S_{I_h} - S_{I_c}$ via Spatial-Inversion Asymmetry

> Research note summarizing the exact finite-cross-section variational inequalities in the zero-flux sector $Q=0$, optimal 4-spin local witness discovery, systematic-error audits ($Q=0$ ergodicity cross-check, $L_z \le 32$ convergence, jackknife Jensen-bias check, autocorrelation), and fixed-parameter strict $Q=0$ MC evaluation up to $N = 18{,}432$ molecules.

---

## 1. Exact Finite-Cross-Section Mathematical Theorem ($Q=0$ Sector)

Consider an $L_x \times L_y$ periodic honeycomb bilayer of Ice-I ($A = L_x L_y$ even, $2A$ water molecules per bilayer). Let $M_A^{(0)}$ be the single-bilayer transfer operator restricted to the $U(1)$ zero-flux sector $Q(\sigma) = \sum_{r=1}^A \sigma_r = 0$ (dimension $\binom{A}{A/2}$).

### Lemma 1 (Inversion-Adjoint Identity & Diagonal Positivity)
Under 2D spatial inversion $P : (x, y) \mapsto (-x, -y) \pmod{(L_x, L_y)}$ ($P = P^\top = P^{-1}$), $M_A$ is entrywise non-negative, satisfies $(M_A)_{\sigma,\sigma} \ge 2^{\gcd(L_x,L_y)} \ge 2$ for every $\sigma \in \{\pm 1\}^A$ (orienting $e_0(r)$ parallel to $\sigma_r$ and each of the $\gcd(L_x,L_y)$ disjoint $\{e_1,e_2\}$ 1D cycles consistently), and obeys
$$M_A^\top = P M_A P$$
identically on the full space and on every flux block $M_A^{(Q)}$. Assuming irreducibility and dominance of the $Q=0$ block (verified directly on exact transfer matrices up to $A = 24$; cf. Chen & Ran 2026):
- **Ice Ic**: $W_{I_c}(A) = \rho(M_A^{(0)})^{1/(2A)}$, with normalized right eigenvector $M_A^{(0)} |v_R\rangle = \rho_A |v_R\rangle$ ($\|v_R\|_2 = 1$, $v_R > 0$) and left eigenvector $|v_L\rangle = P |v_R\rangle$.
- **Ice Ih**: $W_{I_h}(A) = \|M_A^{(0)}\|_2^{1/(2A)} = \lambda_{\max}((M_A^{(0)})^\top M_A^{(0)})^{1/(4A)}$.

Define $\mu_{\text{diag}}(\sigma) \equiv v_R(\sigma)^2$ and $\mu_{\text{trans}}(\sigma) \equiv v_R(\sigma)\,(M_A^\top v_R)(\sigma)/\rho_A$ on $Q=0$. Then for every fixed $\lambda, \eta \in \mathbb{R}$:
$$\ln W_{I_h}(A) - \ln W_{I_c}(A) \ge B_{\text{DV}}(\lambda) \equiv \frac{1}{4}\left(\lambda \langle o_r \rangle_{\mu_{\text{trans}}} - \frac{1}{A}\ln \mathbb{E}_{\mu_{\text{diag}}}\!\left[e^{\lambda O}\right]\right),$$
$$\ln W_{I_h}(A) - \ln W_{I_c}(A) \ge B_{\text{RR}}(\eta) \equiv \frac{1}{4A}\left(\ln \mathbb{E}_{\text{Twin}}\!\left[e^{\eta (O(\sigma_l) + O(\sigma_r))}\right] - \ln \mathbb{E}_{\mu_{\text{diag}}}\!\left[e^{2\eta O(\sigma_m)}\right]\right).$$

---

## 2. Optimal 4-Spin Local Witness (`o_hockey`)

Exhaustive enumeration of $D_3$-symmetrized, arrow-reversal-even, strictly $P$-odd 4-spin ($r^2 \le 3$) and compact 6-spin motifs on exact $Q=0$ transfer matrices (`src/optimize_p_odd_basis.cpp`) identified
$$o_{\text{hk}}(r) = \frac{1}{6}\sum_{g \in D_3}\left(\prod_{u \in g(S_{\text{hk}})} \sigma_{r+u} - \prod_{u \in g(-S_{\text{hk}})} \sigma_{r+u}\right), \qquad S_{\text{hk}} = \{(0,0),(0,1),(0,2),(1,0)\},$$
capturing 38.0% ($4\times 4$) and **41.2%** ($4\times 5$) of the exact gap in DV ($\approx 82.4\%$ in RR on $4\times 5$).

---

## 3. Strict $Q=0$ Fixed-Parameter Out-of-Sample MC Evaluation ($N = 1{,}152 \dots 18{,}432$)

Fresh independent-seed strict $Q=0$ audit (`src/theorem1_sys_check.cpp`, `data/theorem1_sys_check.log`; constructive $Q=0$ initialization, Barkema–Newman loops rejecting only $\Delta Q \neq 0$, 40 independent replicas per size, $L_z = 16$, pre-fixed tilts $\eta_1 = -0.0015$ and $\eta^* = -0.0048$, pooled leave-one-out jackknife for finite periodic tubes $A=L^2$, converted via certified $W_{\min} = 1.5045434938$):

| $L\times L$ | $N$ | $\delta_{\text{hk}}$ ($\times 10^{-3}$) | SNR | $\chi_{\text{hk}}$ | Bulk I$_{\mathrm{c}}$ ctrl ($\times 10^{-4}$) | Direct $B_{\text{RR}}(\eta_1)$ ($\times 10^{-6}$) | Direct $B_{\text{RR}}(\eta^*)$ ($\times 10^{-6}$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $6 \times 6$ | 1,152 | $+0.827 \pm 0.129$ | $+6.4\sigma$ | $0.2478$ | $+2.01 \pm 1.17$ | $+0.72 \pm 0.15$ | $+0.83 \pm 0.47$ |
| $8 \times 8$ | 2,048 | $+1.165 \pm 0.146$ | $+8.0\sigma$ | $0.2589$ | $-0.99 \pm 1.24$ | $+1.09 \pm 0.16$ | $+1.96 \pm 0.53$ |
| $10 \times 10$ | 3,200 | $+0.985 \pm 0.138$ | $+7.1\sigma$ | $0.2612$ | $+0.55 \pm 0.99$ | $+0.89 \pm 0.15$ | $+1.29 \pm 0.50$ |
| $12 \times 12$ | 4,608 | $+1.126 \pm 0.102$ | $+11.1\sigma$ | $0.2623$ | $-1.31 \pm 0.87$ | $+1.05 \pm 0.11$ | $+1.79 \pm 0.37$ |
| $16 \times 16$ | 8,192 | $+1.201 \pm 0.083$ | $+14.5\sigma$ | $0.2635$ | $-0.81 \pm 0.64$ | $+1.13 \pm 0.09$ | $+2.04 \pm 0.30$ |
| $20 \times 20$ | 12,800 | $+1.234 \pm 0.078$ | $+15.8\sigma$ | $0.2638$ | $+0.12 \pm 0.63$ | $+1.17 \pm 0.09$ | $+2.17 \pm 0.28$ |
| **$24 \times 24$** | **18,432** | **$+1.120 \pm 0.072$** | **$+15.7\sigma$** | **$0.2645$** | $+0.99 \pm 0.62$ | **$+1.04 \pm 0.08$** | **$+1.75 \pm 0.26$** |
| **Pooled $L\ge 10$** | — | **$+1.156 \pm 0.039$** | **$+29.6\sigma$** | **$0.2626$** | $-0.03 \pm 0.32$ | **$+1.08 \pm 0.04$** | **$+1.89 \pm 0.14$** |

### Systematic Audits Verified Verbatim in `data/theorem1_sys_check.log`
1. **$Q=0$ Ergodicity cross-check ($L=6,8,10$)**: Strict $Q=0$ MC agrees with full-$Q$ MC post-selected on $Q=0$ within $1.06\sigma$ in both $\delta_{\text{hk}}$ and $\chi_{\text{hk}}$.
2. **Finite-$L_z$ convergence (all $L_z \in \{8, 12, 16, 24, 32\}$)**: Exact $3\times 4$ TM relative error is $+5.23\times 10^{-9}$ at $L_z = 16$ ($-4.4\times 10^{-14}$ at $L_z = 32$). Strict $Q=0$ MC at $L=10$ yields $\delta_{\text{hk}} = (+1.134, +1.065, +1.159, +1.343, +1.015)\times 10^{-3}$ and $\chi_{\text{hk}} \in [0.2598, 0.2614]$ across all five heights including $L_z = 32$.
3. **Jensen log-estimator bias**: $|B_{\text{rep-mean}} - B_{\text{jackknife}}| \le 1.3\times 10^{-10}$ ($\eta_1$) and $\le 1.4\times 10^{-9}$ ($\eta^*$) ($<0.08\%$ of signal).
4. **Plateau & $1/L$ regression ($L = 10\dots 24$)**: Constant-plateau $\chi^2/\text{dof} = 3.18/4$ ($p = 0.53$); linear $1/L$ fit gives $\delta_{\text{hk}}(\infty) = +(1.267 \pm 0.132)\times 10^{-3}$ ($+9.6\sigma$) with slope $c_1 = (-1.87 \pm 2.13)\times 10^{-3}$ ($-0.87\sigma$ from zero).
5. **Consistency with 28th-order Nagle series**: Partial sum $\Delta W(t^{28}) = +4.132\times 10^{-6}$ with broad tail-extrapolation range $\Delta W_{\text{series}} \approx (2.8\text{--}4.1)\times 10^{-6}$, consistently above the direct $Q=0$ MC lower bound $\ge (1.89 \pm 0.14)\times 10^{-6}$.
