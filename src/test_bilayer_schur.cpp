#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <omp.h>
#include <vector>

using namespace std;

// Test Schur / Collatz-Wielandt bilayer bound:
//   W_Ic(A) <= W_Ih(A) = ||M_A||_2^(1/(2A)) <= [ max_sigma (M_A v)(sigma) / v(P sigma) ]^(1/(2A))
// across ALL 2^A states sigma (all flux sectors!) for local P-even Boltzmann weights v(sigma) = exp(H_eff(sigma))!

struct RowTrans {
    uint16_t e2_up;
    uint16_t t_row;
    double weight;
};

static vector<vector<RowTrans>> build_row_table(int Lx) {
    const int Sx = 1 << Lx;
    vector<vector<RowTrans>> table(Sx * Sx);
    for (int e2_down = 0; e2_down < Sx; ++e2_down) {
        for (int b_row = 0; b_row < Sx; ++b_row) {
            vector<pair<int, int>> valid_e01;
            for (int e1 = 0; e1 < Sx; ++e1) {
                int e0 = 0; bool ok = true;
                for (int x = 0; x < Lx; ++x) {
                    int bx = (b_row >> x) & 1, d2 = (e2_down >> x) & 1, d1 = (e1 >> x) & 1;
                    int d0 = bx + 1 - d2 - d1;
                    if (d0 < 0 || d0 > 1) { ok = false; break; }
                    if (d0) e0 |= (1 << x);
                }
                if (ok) valid_e01.push_back({e0, e1});
            }
            vector<int> counts(Sx, 0);
            auto& out = table[(e2_down << Lx) | b_row];
            for (int e2_up = 0; e2_up < Sx; ++e2_up) {
                fill(counts.begin(), counts.end(), 0);
                for (auto [e0, e1] : valid_e01) {
                    int t_row = 0; bool ok = true;
                    for (int x = 0; x < Lx; ++x) {
                        int xp = (x + 1 == Lx) ? 0 : x + 1;
                        int tx = ((e0 >> x) & 1) + ((e1 >> xp) & 1) + ((e2_up >> x) & 1) - 1;
                        if (tx < 0 || tx > 1) { ok = false; break; }
                        if (tx) t_row |= (1 << x);
                    }
                    if (ok) counts[t_row]++;
                }
                for (int t_row = 0; t_row < Sx; ++t_row)
                    if (counts[t_row] > 0) out.push_back({(uint16_t)e2_up, (uint16_t)t_row, (double)counts[t_row]});
            }
        }
    }
    return table;
}

// Compute out = M_A * v for arbitrary vector v of length 2^A
static vector<double> apply_M(int Lx, int Ly, const vector<vector<RowTrans>>& rtab, const vector<double>& v) {
    const int A = Lx * Ly;
    const int S = 1 << A;
    const int Sx = 1 << Lx;
    const int row_mask = Sx - 1;
    vector<double> out(S, 0.0);

    // Remember: M_A[v_top][v_bot] sums over in-plane e2_0, e2_1, ..., e2_{Ly-1}.
    // Wait: (M_A * v)[v_top] = sum_{v_bot} M_A[v_top][v_bot] v[v_bot].
    // Or (M_A^T * v)[v_bot] = sum_{v_top} M_A[v_top][v_bot] v[v_top].
    // By row-by-row contraction starting from vec[m] = v[m] (interpreted as v_bot) -> gives (M_A * v)[v_top]!
    // Wait: check! In ice3d_tm.cpp:
    //   y=0..Ly-1 replaces row y of m (which starts as b_row) with t_row!
    //   After all Ly rows, m has been completely replaced by v_top, and the sum accumulates over v_bot!
    //   So sum_{e2_0} cur[v_top][e2_0] = sum_{v_bot} M_A[v_top][v_bot] * v[v_bot] = (M_A * v)[v_top]!
    for (int e2_0 = 0; e2_0 < Sx; ++e2_0) {
        // cur[m * Sx + e2]
        vector<double> cur((size_t)S * Sx, 0.0), nxt((size_t)S * Sx, 0.0);
        for (int m = 0; m < S; ++m) cur[(size_t)m * Sx + e2_0] = v[m];

        for (int y = 0; y < Ly; ++y) {
            fill(nxt.begin(), nxt.end(), 0.0);
            int shift = y * Lx;
            int n_oth = 1 << (A - Lx);
            #pragma omp parallel for schedule(static) if(S > 4096)
            for (int m_high = 0; m_high < n_oth; ++m_high) {
                int low_part = m_high & ((1 << shift) - 1);
                int high_part = m_high >> shift;
                int m_base = low_part | (high_part << (shift + Lx));
                for (int b_row = 0; b_row < Sx; ++b_row) {
                    int m = m_base | (b_row << shift);
                    for (int e2_cur = 0; e2_cur < Sx; ++e2_cur) {
                        double val = cur[(size_t)m * Sx + e2_cur];
                        if (val == 0.0) continue;
                        for (const auto& tr : rtab[(e2_cur << Lx) | b_row]) {
                            int nm = m_base | ((int)tr.t_row << shift);
                            nxt[(size_t)nm * Sx + tr.e2_up] += val * tr.weight;
                        }
                    }
                }
            }
            cur.swap(nxt);
        }
        for (int m = 0; m < S; ++m) out[m] += cur[(size_t)m * Sx + e2_0];
    }
    return out;
}

static void test_size(int Lx, int Ly) {
    int A = Lx * Ly, S = 1 << A;
    auto rtab = build_row_table(Lx);

    // Precompute P-even triangular lattice features on sigma in {+-1}^A:
    // On honeycomb bilayer: B(x,y) connects to T(x,y), T(x-1,y), T(x,y-1).
    // Two B-sites (x,y) and (x',y') share a T-site (nearest neighbors on triangular lattice!)
    // iff (x'-x, y'-y) in { (+1,0), (0,+1), (+1,-1) } (3 bond directions per site)!
    // Next-nearest neighbors (nnn): { (+1,+1), (+2,-1), (+1,-2) } (3 directions per site)!
    // 3rd neighbors: { (+2,0), (0,+2), (+2,-2) } (3 directions per site)!
    vector<int> f_nn(S, 0), f_nnn(S, 0), f_n3(S, 0), f_mag2(S, 0);
    auto sp = [](int m, int idx) { return ((m >> idx) & 1) ? 1 : -1; };
    for (int m = 0; m < S; ++m) {
        int s_nn = 0, s_nnn = 0, s_n3 = 0, mag = 0;
        for (int y = 0; y < Ly; ++y) {
            for (int x = 0; x < Lx; ++x) {
                int s0 = sp(m, y * Lx + x);
                mag += s0;
                int xp1 = (x + 1) % Lx, yp1 = (y + 1) % Ly;
                int xm1 = (x + Lx - 1) % Lx, ym1 = (y + Ly - 1) % Ly;
                int xp2 = (x + 2) % Lx, yp2 = (y + 2) % Ly;
                int ym2 = (y + Ly - 2) % Ly;
                s_nn += s0 * (sp(m, y * Lx + xp1) + sp(m, yp1 * Lx + x) + sp(m, ym1 * Lx + xp1));
                s_nnn += s0 * (sp(m, yp1 * Lx + xp1) + sp(m, ym1 * Lx + xp2) + sp(m, ym2 * Lx + xp1));
                s_n3 += s0 * (sp(m, y * Lx + xp2) + sp(m, yp2 * Lx + x) + sp(m, ym2 * Lx + xp2));
            }
        }
        f_nn[m] = s_nn;
        f_nnn[m] = s_nnn;
        f_n3[m] = s_n3;
        f_mag2[m] = mag * mag;
    }

    auto eval_bound = [&](double J1, double J2, double J3, double Jm, double& max_zero_flux) -> double {
        vector<double> v(S);
        for (int m = 0; m < S; ++m) {
            v[m] = exp(J1 * f_nn[m] + J2 * f_nnn[m] + J3 * f_n3[m] + Jm * f_mag2[m] / (double)A);
        }
        auto Mv = apply_M(Lx, Ly, rtab, v);
        double max_all = 0.0;
        max_zero_flux = 0.0;
        for (int m = 0; m < S; ++m) {
            double r = Mv[m] / v[m]; // v is P-even, so v(P sigma) == v(sigma)!
            if (r > max_all) max_all = r;
            if (__builtin_popcount(m) == A / 2 && r > max_zero_flux) max_zero_flux = r;
        }
        max_zero_flux = pow(max_zero_flux, 1.0 / (2.0 * A));
        return pow(max_all, 1.0 / (2.0 * A));
    };

    double zf0 = 0.0;
    double b0 = eval_bound(0, 0, 0, 0, zf0);
    printf("=== %dx%d (A=%d) ===\n", Lx, Ly, A);
    printf("  v = 1 (flat):        W_bound(all flux) <= %.8f  | (zero-flux) <= %.8f\n", b0, zf0);

    // Quick coordinate search on (J1, J2, J3)
    double J1 = 0, J2 = 0, J3 = 0;
    double best = b0;
    for (double step : {0.08, 0.03, 0.01, 0.003, 0.001}) {
        bool improved = true;
        while (improved) {
            improved = false;
            for (int k = 0; k < 3; ++k) {
                for (double sgn : {-1.0, +1.0}) {
                    double n1 = J1 + (k == 0 ? sgn * step : 0);
                    double n2 = J2 + (k == 1 ? sgn * step : 0);
                    double n3 = J3 + (k == 2 ? sgn * step : 0);
                    double zf;
                    double b = eval_bound(n1, n2, n3, 0.0, zf);
                    if (b < best - 1e-8) {
                        best = b; J1 = n1; J2 = n2; J3 = n3;
                        improved = true;
                    }
                }
            }
        }
    }
    double zf1 = 0.0;
    eval_bound(J1, J2, J3, 0.0, zf1);
    printf("  v = exp(J1*nn+J2+J3): W_bound(all flux) <= %.8f  | (zero-flux) <= %.8f  [J1=%.4f, J2=%.4f, J3=%.4f]\n\n",
           best, zf1, J1, J2, J3);
    fflush(stdout);
}

int main() {
    test_size(2, 2);
    test_size(3, 4);
    test_size(4, 4);
    return 0;
}
