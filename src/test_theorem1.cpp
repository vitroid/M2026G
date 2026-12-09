// Theorem 1 Investigation: Strict Inequality S_Ih > S_Ic via Exponential-Tilt Variational Bound
//
// For the single-bilayer transfer matrix M (satisfying M^T = P M P, P: (x,y) -> (-x,-y)):
//   Let M |v_R> = rho |v_R> (||v_R||_2 = 1).
//   For ANY diagonal P-odd local observable O = sum_r o_r(sigma) (P O P = -O):
//     ln W_Ih - ln W_Ic = (1/(4A)) ln(||M||_2^2 / rho^2) >= (1/2) sup_lambda F(lambda)
//   where:
//     F(lambda) = (1/(2A)) ln( <v_R | e^{lambda O} M^T M e^{lambda O} | v_R> / (rho^2 <v_R | e^{2 lambda O} | v_R>) )
//   Its exact first derivative at lambda = 0 is:
//     F'(0) = <o_r>_{mu_trans} - <o_r>_{mu_diag}
//   where mu_diag(sigma) = v_R(sigma)^2 and mu_trans(sigma) = v_R(sigma) * (M^T v_R)(sigma) / rho!
//
// We test the lowest-order D_3-invariant, arrow-reversal-even, P-odd local observables on 3x4, 4x4, 3x6, 4x5, 4x6!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <vector>

using u64 = uint64_t;

struct RowTrans {
    uint16_t e2_up;
    uint16_t t_row;
    double weight;
};

static std::vector<std::vector<RowTrans>> build_row_table(int Lx) {
    const int Sx = 1 << Lx;
    std::vector<std::vector<RowTrans>> table(Sx * Sx);
    for (int e2_down = 0; e2_down < Sx; ++e2_down) {
        for (int b_row = 0; b_row < Sx; ++b_row) {
            std::vector<std::pair<int, int>> valid_e01;
            for (int e1 = 0; e1 < Sx; ++e1) {
                int e0 = 0;
                bool ok = true;
                for (int x = 0; x < Lx; ++x) {
                    int bx = (b_row >> x) & 1;
                    int d2 = (e2_down >> x) & 1;
                    int d1 = (e1 >> x) & 1;
                    int d0 = bx + 1 - d2 - d1;
                    if (d0 < 0 || d0 > 1) { ok = false; break; }
                    if (d0) e0 |= (1 << x);
                }
                if (ok) valid_e01.push_back({e0, e1});
            }
            std::vector<int> counts(Sx, 0);
            auto& out = table[(e2_down << Lx) | b_row];
            for (int e2_up = 0; e2_up < Sx; ++e2_up) {
                std::fill(counts.begin(), counts.end(), 0);
                for (auto [e0, e1] : valid_e01) {
                    int t_row = 0;
                    bool ok = true;
                    for (int x = 0; x < Lx; ++x) {
                        int xp = (x + 1 == Lx) ? 0 : x + 1;
                        int tx = ((e0 >> x) & 1) + ((e1 >> xp) & 1) + ((e2_up >> x) & 1) - 1;
                        if (tx < 0 || tx > 1) { ok = false; break; }
                        if (tx) t_row |= (1 << x);
                    }
                    if (ok) counts[t_row]++;
                }
                for (int t_row = 0; t_row < Sx; ++t_row) {
                    if (counts[t_row] > 0)
                        out.push_back({static_cast<uint16_t>(e2_up), static_cast<uint16_t>(t_row), static_cast<double>(counts[t_row])});
                }
            }
        }
    }
    return table;
}

struct PopIndex {
    int A;
    std::vector<std::vector<u64>> binom;
    explicit PopIndex(int A_) : A(A_), binom(A_ + 1, std::vector<u64>(A_ + 1, 0)) {
        for (int n = 0; n <= A; ++n) {
            binom[n][0] = 1;
            for (int k = 1; k <= n; ++k) binom[n][k] = binom[n - 1][k - 1] + binom[n - 1][k];
        }
    }
    inline u64 size(int p) const { return (p < 0 || p > A) ? 0 : binom[A][p]; }
    inline u64 rank(u64 m) const {
        u64 r = 0; int k = 1;
        while (m) { int pos = __builtin_ctzll(m); r += binom[pos][k++]; m &= m - 1; }
        return r;
    }
    inline u64 unrank(u64 r, int p) const {
        u64 m = 0;
        for (int k = p; k >= 1; --k) {
            int lo = k - 1, hi = A - 1;
            while (lo < hi) {
                int mid = (lo + hi + 1) >> 1;
                if (binom[mid][k] <= r) lo = mid; else hi = mid - 1;
            }
            m |= (1ULL << lo);
            r -= binom[lo][k];
        }
        return m;
    }
};

static void apply_M_u1(int Lx, int Ly, const PopIndex& pidx,
                       const std::vector<std::vector<RowTrans>>& rtab,
                       const std::vector<double>& in, std::vector<double>& out) {
    const int A = Lx * Ly, half = A / 2, Sx = 1 << Lx, A_oth = A - Lx;
    const u64 N0 = pidx.size(half);
    const PopIndex pidx_oth(A_oth);
    std::fill(out.begin(), out.end(), 0.0);

    auto splice = [Lx](u64 oth, u64 rbits, int shift) -> u64 {
        u64 lo_mask = (1ULL << shift) - 1ULL;
        return (oth & lo_mask) | (rbits << shift) | ((oth & ~lo_mask) << Lx);
    };
    std::vector<std::vector<int>> row_masks_by_pop(Lx + 1);
    std::vector<int> e2_pop(Sx);
    for (int m = 0; m < Sx; ++m) {
        e2_pop[m] = __builtin_popcount(m);
        row_masks_by_pop[e2_pop[m]].push_back(m);
    }

    for (int e2_0 = 0; e2_0 < Sx; ++e2_0) {
        const int p0 = e2_pop[e2_0];
        std::vector<std::vector<double>> cur(Sx), nxt(Sx);
        for (int e = 0; e < Sx; ++e) {
            u64 sz = pidx.size(half + e2_pop[e] - p0);
            cur[e].assign(sz, 0.0);
            nxt[e].assign(sz, 0.0);
        }
        cur[e2_0] = in;
        for (int y = 0; y < Ly; ++y) {
            const int shift = y * Lx;
            for (int e = 0; e < Sx; ++e) std::fill(nxt[e].begin(), nxt[e].end(), 0.0);
            int p_oth_min = std::max(0, half - p0 - Lx);
            int p_oth_max = std::min(A_oth, half + Lx - p0);
            for (int p_oth = p_oth_min; p_oth <= p_oth_max; ++p_oth) {
                const u64 n_oth = pidx_oth.size(p_oth);
                #pragma omp parallel for schedule(static) if(n_oth > 4096)
                for (u64 oi = 0; oi < n_oth; ++oi) {
                    u64 oth = pidx_oth.unrank(oi, p_oth);
                    u64 r_cache[64];
                    for (int rb = 0; rb < Sx; ++rb) r_cache[rb] = pidx.rank(splice(oth, static_cast<u64>(rb), shift));
                    double acc[64 * 64];
                    std::fill_n(acc, Sx * Sx, 0.0);
                    for (int e2_cur = 0; e2_cur < Sx; ++e2_cur) {
                        int pb = (half + e2_pop[e2_cur] - p0) - p_oth;
                        if (pb < 0 || pb > Lx) continue;
                        const auto& cvec = cur[e2_cur];
                        for (int b_row : row_masks_by_pop[pb]) {
                            double val = cvec[r_cache[b_row]];
                            if (val == 0.0) continue;
                            for (const auto& tr : rtab[(e2_cur << Lx) | b_row])
                                acc[(static_cast<int>(tr.e2_up) << Lx) | tr.t_row] += val * tr.weight;
                        }
                    }
                    for (int e2_up = 0; e2_up < Sx; ++e2_up) {
                        int pt = (half + e2_pop[e2_up] - p0) - p_oth;
                        if (pt < 0 || pt > Lx) continue;
                        auto& nvec = nxt[e2_up];
                        const double* arow = &acc[e2_up << Lx];
                        for (int t_row : row_masks_by_pop[pt]) {
                            double v = arow[t_row];
                            if (v != 0.0) nvec[r_cache[t_row]] += v;
                        }
                    }
                }
            }
            cur.swap(nxt);
        }
        const auto& fin = cur[e2_0];
        #pragma omp parallel for schedule(static) if(N0 > 65536)
        for (u64 i = 0; i < N0; ++i) out[i] += fin[i];
    }
}

static void apply_P_u1(int Lx, int Ly, const PopIndex& pidx,
                       const std::vector<double>& in, std::vector<double>& out) {
    const int A = Lx * Ly, half = A / 2;
    const u64 N0 = pidx.size(half);
    std::vector<int> perm(A);
    for (int y = 0; y < Ly; ++y)
        for (int x = 0; x < Lx; ++x)
            perm[y * Lx + x] = ((Ly - y) % Ly) * Lx + ((Lx - x) % Lx);
    #pragma omp parallel for schedule(static) if(N0 > 65536)
    for (u64 i = 0; i < N0; ++i) {
        u64 m = pidx.unrank(i, half), pm = 0;
        while (m) { int bit = __builtin_ctzll(m); pm |= (1ULL << perm[bit]); m &= m - 1; }
        out[pidx.rank(pm)] = in[i];
    }
}

// Evaluate extensive P-odd local observables on vertical-bond bitmask `m` (spin sigma_i = 2*bit_i - 1):
//   Obs 1 (4-spin NNN star): o4(r) = s(r)*s(r+(1,1))*s(r+(-2,1))*s(r+(1,-2)) - P-mirror
//   Obs 2 (6-spin side-2 triangle): o6(r) = prod_{u in tri2_up(r)} s(u) - prod_{u in tri2_dn(r)} s(u)
//     where tri2_up(r) = {(0,0), (1,0), (2,0), (0,1), (1,1), (0,2)}? Wait: in our bilayer,
//     UP-triangle is {(0,0), (-1,0), (0,-1)}, so side-2 UP-triangle is:
//       {(0,0), (-1,0), (-2,0), (0,-1), (-1,-1), (0,-2)} (6 sites, D3-invariant, P-odd!)
//   Obs 3 (4-spin compact: 3 sites of UP-triangle + opposite site across 1 edge? No, that's a rhombus = P-even!)
//   Obs 4 (4-spin 3-in-a-triangle? Wait: what about 3 sites of UP-triangle + 1 site at distance 2:
//     e.g., {(0,0), (-1,0), (0,-1), (+1,+1)}? Check C3! From (0,0), (-1,0), (0,-1) -> wait, center is not symmetric.
//     Symmetrize over the 3 corners of the UP-triangle: {(0,0),(-1,0),(0,-1)} + {(1,1)} etc.)
//   Obs 5 (EXACT optimal diagonal P-odd observable for this lattice!):
//     Look at log(v_R(sigma) / v_L(sigma)) = log(v_R(sigma) / v_R(P sigma))!
//     That IS the exact log-likelihood ratio between |v_R> and |v_L> — let's measure its exact variance AND
//     how much of the true gap ln W_Ih - ln W_Ic is captured by JUST o4 and o6!!

static void analyze_cross_section(int Lx, int Ly) {
    const int A = Lx * Ly, half = A / 2;
    PopIndex pidx(A);
    const u64 N0 = pidx.size(half);
    auto rtab = build_row_table(Lx);

    std::vector<double> vR(N0, 1.0 / std::sqrt(static_cast<double>(N0)));
    std::vector<double> w(N0), pv(N0), tmp(N0);

    // 1. Find dominant right eigenvector |v_R> of M
    double rho = 0.0;
    for (int it = 0; it < 80; ++it) {
        apply_M_u1(Lx, Ly, pidx, rtab, vR, w);
        double n2 = 0.0;
        for (u64 i = 0; i < N0; ++i) n2 += w[i] * w[i];
        rho = std::sqrt(n2);
        double inv = 1.0 / rho, d2 = 0.0;
        for (u64 i = 0; i < N0; ++i) { double nv = w[i] * inv; d2 += (nv - vR[i]) * (nv - vR[i]); vR[i] = nv; }
        if (std::sqrt(d2) < 1e-13 && it >= 5) break;
    }

    // Compute |v_L> = P |v_R> and |u_tr> = M^T |v_R> / rho = P M P |v_R> / rho
    apply_P_u1(Lx, Ly, pidx, vR, pv);
    std::vector<double> vL = pv;
    apply_M_u1(Lx, Ly, pidx, rtab, vL, tmp);
    apply_P_u1(Lx, Ly, pidx, tmp, w);
    for (u64 i = 0; i < N0; ++i) w[i] /= rho; // w = M^T |v_R> / rho

    // 2. Find exact ||M||_2 (Ice Ih)
    std::vector<double> vH = vR;
    double norm_M = 0.0;
    for (int it = 0; it < 60; ++it) {
        apply_M_u1(Lx, Ly, pidx, rtab, vH, tmp);
        double n2 = 0.0;
        for (u64 i = 0; i < N0; ++i) n2 += tmp[i] * tmp[i];
        norm_M = std::sqrt(n2);
        apply_P_u1(Lx, Ly, pidx, tmp, pv);
        apply_M_u1(Lx, Ly, pidx, rtab, pv, tmp);
        apply_P_u1(Lx, Ly, pidx, tmp, pv);
        double n3 = 0.0;
        for (u64 i = 0; i < N0; ++i) n3 += pv[i] * pv[i];
        double inv = 1.0 / std::sqrt(n3), d2 = 0.0;
        for (u64 i = 0; i < N0; ++i) { double nv = pv[i] * inv; d2 += (nv - vH[i]) * (nv - vH[i]); vH[i] = nv; }
        if (std::sqrt(d2) < 1e-13 && it >= 3) break;
    }

    double exact_gap = (std::log(norm_M) - std::log(rho)) / (2.0 * A); // exact ln W_Ih - ln W_Ic!

    // Helper: bit index at (x, y)
    auto idx = [&](int x, int y) {
        x = (x % Lx + Lx) % Lx;
        y = (y % Ly + Ly) % Ly;
        return y * Lx + x;
    };

    // Build bitmasks for local P-odd observables (evaluated per site r = (x, y)):
    //   1. o4_star: 4-spin {(0,0), (1,1), (-2,1), (1,-2)} minus P-mirror {(0,0), (-1,-1), (2,-1), (-1,2)}
    //   2. o6_tri2: 6-spin side-2 UP-triangle {(0,0),(-1,0),(-2,0),(0,-1),(-1,-1),(0,-2)} minus P-mirror
    //   3. o4_kite: 4-spin UP-triangle + opposite tip {(0,0),(-1,0),(0,-1),(1,1)} (symmetrized over 3 rotations) minus P-mirror
    //      Check rotations of {(0,0),(-1,0),(0,-1),(1,1)}:
    //        rot 0: {(0,0), (-1,0), (0,-1), (1,1)}  (distance from (0,0) to (1,1) is sqrt(3)!)
    //        Wait: all 4 sites are DISTINCT for Lx, Ly >= 3!
    std::vector<u64> m4_p, m4_m, m6_p, m6_m, mk_p, mk_m;
    for (int y = 0; y < Ly; ++y) {
        for (int x = 0; x < Lx; ++x) {
            auto mk = [&](std::initializer_list<std::pair<int, int>> pts) {
                u64 mask = 0;
                for (auto [dx, dy] : pts) mask ^= (1ULL << idx(x + dx, y + dy));
                return mask;
            };
            m4_p.push_back(mk({{0,0}, {1,1}, {-2,1}, {1,-2}}));
            m4_m.push_back(mk({{0,0}, {-1,-1}, {2,-1}, {-1,2}}));
            m6_p.push_back(mk({{0,0}, {-1,0}, {-2,0}, {0,-1}, {-1,-1}, {0,-2}}));
            m6_m.push_back(mk({{0,0}, {1,0}, {2,0}, {0,1}, {1,1}, {0,2}}));
            // 3 rotations of 4-spin kite (UP-triangle + 1 exterior vertex at (1,1), (-2,1), (1,-2))
            mk_p.push_back(mk({{0,0}, {-1,0}, {0,-1}, {1,1}}));
            mk_m.push_back(mk({{0,0}, {1,0}, {0,1}, {-1,-1}}));
        }
    }

    // Evaluate extensive observable O(m) on every state i in U(1) sector
    auto eval_obs_vec = [&](const std::vector<u64>& mp, const std::vector<u64>& mm) {
        std::vector<double> O(N0, 0.0);
        #pragma omp parallel for schedule(static) if(N0 > 4096)
        for (u64 i = 0; i < N0; ++i) {
            u64 bits = pidx.unrank(i, half);
            double val = 0.0;
            for (size_t k = 0; k < mp.size(); ++k) {
                // prod_{u in mask} (2*bit_u - 1) == (-1)^{popcount(mask) - popcount(bits & mask)}
                // Since popcount(mask) is even (4 or 6), this is simply (-1)^{popcount(bits & mask)}!
                int sp = (__builtin_popcountll(bits & mp[k]) & 1) ? -1 : +1;
                int sm = (__builtin_popcountll(bits & mm[k]) & 1) ? -1 : +1;
                val += (sp - sm);
            }
            O[i] = val;
        }
        return O;
    };

    auto test_obs = [&](const std::string& label, const std::vector<double>& O) {
        double mean_diag = 0.0, mean_trans = 0.0;
        for (u64 i = 0; i < N0; ++i) {
            mean_diag += vR[i] * vR[i] * O[i];
            mean_trans += vR[i] * w[i] * O[i];
        }
        double d_diag = mean_diag / A;
        double d_trans = mean_trans / A;
        double F_prime0 = d_trans - d_diag; // exact F'(0)!

        // Optimize exact variational bound (1/2) * F(lambda) over lambda by 1D golden-section / scan!
        auto eval_half_F = [&](double lam) {
            std::vector<double> psi(N0), Mpsi(N0);
            double den = 0.0;
            for (u64 i = 0; i < N0; ++i) {
                double e = std::exp(lam * O[i]);
                psi[i] = vR[i] * e;
                den += psi[i] * psi[i];
            }
            apply_M_u1(Lx, Ly, pidx, rtab, psi, Mpsi);
            double num = 0.0;
            for (u64 i = 0; i < N0; ++i) num += Mpsi[i] * Mpsi[i];
            return std::log(num / (rho * rho * den)) / (4.0 * A);
        };

        // Find optimal lambda via simple Newton/golden-section around 0
        double step = (F_prime0 >= 0 ? 1.0 : -1.0) * 0.002;
        double best_lam = 0.0, best_bound = 0.0;
        for (int k = 1; k <= 30; ++k) {
            double lam = step * k;
            double b = eval_half_F(lam);
            if (b > best_bound) { best_bound = b; best_lam = lam; }
            else if (k > 3) break;
        }
        // Refine around best_lam
        double lo = best_lam - std::abs(step), hi = best_lam + std::abs(step);
        for (int it = 0; it < 20; ++it) {
            double m1 = lo + (hi - lo) / 3.0;
            double m2 = hi - (hi - lo) / 3.0;
            if (eval_half_F(m1) < eval_half_F(m2)) lo = m1;
            else hi = m2;
        }
        best_lam = 0.5 * (lo + hi);
        best_bound = eval_half_F(best_lam);

        std::cout << "    " << std::left << std::setw(14) << label << std::right
                  << " | <o>_diag=" << std::scientific << std::setprecision(4) << std::setw(11) << d_diag
                  << " | <o>_tr=" << std::setw(11) << d_trans
                  << " | F'(0)=" << std::setw(11) << F_prime0
                  << " | lam*=" << std::fixed << std::setprecision(5) << std::setw(8) << best_lam
                  << " | bound=" << std::scientific << std::setprecision(4) << best_bound
                  << " (" << std::fixed << std::setprecision(1) << (exact_gap > 0 ? 100.0 * best_bound / exact_gap : 0.0) << "% of exact gap!)\n";
    };

    // Also compute exact log-ratio observable O_opt = ln(v_R / v_L) / 2 and exact KL divergence per site!
    std::vector<double> O_log(N0);
    double kl_per_site = 0.0;
    for (u64 i = 0; i < N0; ++i) {
        O_log[i] = 0.5 * std::log(vR[i] / vL[i]);
        kl_per_site += (vR[i] * vR[i]) * std::log((vR[i] * vR[i]) / (vR[i] * w[i]));
    }
    kl_per_site /= A;

    std::cout << "=== Cross-Section " << Lx << "x" << Ly << " (A=" << A << ", dim=" << N0 << ") ===\n";
    std::cout << "  Exact gap ln(W_Ih / W_Ic) = " << std::scientific << std::setprecision(6) << exact_gap
              << "  (W_Ih - W_Ic = " << std::setprecision(4) << (std::pow(norm_M, 1.0/(2*A)) - std::pow(rho, 1.0/(2*A))) << ")"
              << "  | KL(mu_diag || mu_trans)/A = " << std::setprecision(4) << kl_per_site << "\n";

    if (Lx >= 3 && Ly >= 3) {
        test_obs("o4_nnn_star", eval_obs_vec(m4_p, m4_m));
        test_obs("o6_tri2",     eval_obs_vec(m6_p, m6_m));
        test_obs("o4_kite",     eval_obs_vec(mk_p, mk_m));
        test_obs("O_opt_logLR", O_log);
    }
    std::cout << "\n" << std::flush;
}

int main() {
    analyze_cross_section(3, 4);
    analyze_cross_section(4, 4);
    analyze_cross_section(3, 6);
    analyze_cross_section(4, 5);
    return 0;
}
