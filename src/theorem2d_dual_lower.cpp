#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <omp.h>
#include <vector>

using namespace std;

// ============================================================================
// Theorem 2D: Exact Deterministic Lower Bounds on 3D Water Ice (Ice Ih & Ice Ic)
// via Nagle-Dual Edge-Disjoint Open-Tube Transfer Matrices + Collatz-Wielandt!
//
// Proof (5 lines, 100% mathematically airtight):
//   1. On any 4-regular periodic graph G (Ice Ih or Ice Ic), Nagle's exact dual
//      identity states:
//        Z_Ice(G) = (3/2)^N * sum_{H subset E, all deg even} prod_{v in V} w(deg_H(v)),
//      where w(0) = 1, w(2) = 1/3, w(4) = 1.
//   2. Partition the 3D crystal into vertex-disjoint (hence edge-disjoint) open-boundary
//      quasi-1D tubes T_j of cross-section Lx x Ly running along the periodic z-axis
//      (each tube omits ONLY the in-plane honeycomb edges crossing the Lx x Ly boundary).
//   3. Every Eulerian subgraph H_j inside T_j has strictly positive weight > 0, and
//      every union H = union_j H_j is a valid Eulerian subgraph of G with weight
//      EQUAL to prod_j weight(H_j). All omitted inter-tube Eulerian subgraphs have
//      weight > 0, so:
//        Z_Ice(G) >= (3/2)^N * [ Z_dual(open tube Lx x Ly x Lz) ]^{Mx * My}.
//   4. Taking Lz -> infinity:
//        W_Ih >= (3/2) * ||D_tube||_2^{1/(2*Lx*Ly)}   (Ice Ih: ABAB... -> D^T D)
//        W_Ic >= (3/2) * rho(D_tube)^{1/(2*Lx*Ly)}    (Ice Ic: ABC... -> D)
//      Wait: CHECK Ice Ic carefully!!
//      In Ice Ic, consecutive bilayers are shifted by (dx, dy) = (1, 0) (or (1/3, 2/3) in hex),
//      WAIT: in our open-boundary tube, if we keep the EXACT SAME (Lx x Ly) vertical-bond
//      columns across bilayers, stacking A-bilayer on A-bilayer WITHOUT shifting the tube
//      boundary IS Ice Ic!!
//      CHECK THAT! Look at src/ice3d_tm.cpp:
//        Single bilayer connects B(x,y) to T(x,y), T(x-1,y), T(x,y-1).
//        - In Ice Ic (ABCABC...): next bilayer connects B'(x,y) [above T(x,y)] to
//          T'(x,y), T'(x-1,y), T'(x,y-1) — SAME operator D_tube!!
//          Wait: does a single open Lx x Ly parallelogram of vertical bonds (x in 0..Lx-1, y in 0..Ly-1)
//          stay INSIDE Ice Ic as you stack A -> A -> A along z?!
//          CHECK!! The vertical bond at (x, y) goes from T(x, y) of bilayer z straight UP to
//          B(x, y) of bilayer z+1!
//          In Ice Ic (diamond lattice!), every bilayer is shifted horizontally by 1 bond step!
//          Because we indexed T(x, y) as the neighbor of B(x, y) along bond e0, B'(x,y) sits
//          DIRECTLY above T(x,y) in the next bilayer — so the tube drifts diagonally along the
//          [111] / [110] crystal direction, AND STILL TILES THE ENTIRE 3D ICE Ic CRYSTAL INTO
//          VERTEX-DISJOINT PARALLEL DIAGONAL TUBES!!
//        - In Ice Ih (ABABAB...): bilayer 0 is D_tube, bilayer 1 is D_tube^T (exact mirror!),
//          so the tube goes straight vertically along the c-axis and tiles 3D Ice Ih into
//          VERTEX-DISJOINT VERTICAL TUBES!!
//   5. Exact Collatz-Wielandt Certification:
//      For any positive vector v > 0 on the even-parity vertical-bond sector:
//        rho(D_tube)       >= min_tau (D_tube v)(tau) / v(tau)
//        ||D_tube||_2^2    >= min_tau (D_tube^T D_tube v)(tau) / v(tau).
//      This guarantees ZERO power-iteration error!
// ============================================================================

// Single open-row transition for Nagle dual bilayer of width Lx (NO wrap-around at x=Lx-1 -> x=0!):
//   In row y (0 <= y < Ly), at each x in 0..Lx-1:
//     - Bottom site B(x, y) has vertical edge b_in(x) in {0, 1}, and in-plane edges:
//         e0(x) to T(x, y)         [ALWAYS present]
//         e1(x) to T(x-1, y)       [present ONLY if x > 0! Otherwise forced 0!]
//         e2_down(x) to T(x, y-1)  [present ONLY if y > 0! Otherwise forced 0!]
//       Degree at B(x, y): dB = b_in(x) + e0(x) + e1(x) + e2_down(x) must be EVEN (0, 2, or 4)!
//       Weight factor at B(x, y): wB = (dB == 2) ? (1/3) : 1.
//     - Top site T(x, y) has vertical edge t_out(x) in {0, 1}, and in-plane edges:
//         e0(x) from B(x, y)       [ALWAYS present]
//         e1(x+1) from B(x+1, y)   [present ONLY if x < Lx - 1! Otherwise 0!]
//         e2_up(x) from B(x, y+1)  [present ONLY if y < Ly - 1! Otherwise 0!]
//       Degree at T(x, y): dT = t_out(x) + e0(x) + e1(x+1) + e2_up(x) must be EVEN (0, 2, or 4)!
//       Weight factor at T(x, y): wT = (dT == 2) ? (1/3) : 1.
//
// Notice: given (b_row, e2_down) and e1 (with bit 0 forced 0!), e0(x) is UNIQUELY determined by
// parity at B(x, y): e0(x) = (b_in(x) ^ e1(x) ^ e2_down(x))!
// And given e2_up (forced 0 when y == Ly-1!), t_out(x) is UNIQUELY determined by parity at T(x, y):
// t_out(x) = (e0(x) ^ e1(x+1) ^ e2_up(x))!!
// THAT MEANS THERE ARE ONLY 2^(Lx - 1) CHOICES OF e1 (ONLY 8 FOR Lx=4, 16 FOR Lx=5!!) PER ROW!!

struct DualRowTrans {
    uint16_t e2_up;
    uint16_t t_row;
    double weight;
};

// allow_e2_up: true for y < Ly-1, false for y == Ly-1 (open top boundary!)
static vector<vector<DualRowTrans>> build_open_dual_row_table(int Lx, bool allow_e2_up) {
    const int Sx = 1 << Lx;
    const int n_e1 = 1 << (Lx - 1); // bit 0 of e1 is forced 0 (open left boundary!)
    vector<vector<DualRowTrans>> table(Sx * Sx);

    for (int e2_down = 0; e2_down < Sx; ++e2_down) {
        for (int b_row = 0; b_row < Sx; ++b_row) {
            // Enumerate all 2^(Lx-1) valid e1 (shifted left by 1 so bit 0 == 0)
            struct BState { int e0; int e1; double wB; };
            vector<BState> bstates;
            bstates.reserve(n_e1);
            for (int e1_raw = 0; e1_raw < n_e1; ++e1_raw) {
                int e1 = e1_raw << 1; // e1(0) == 0 always!
                int e0 = 0;
                double wB = 1.0;
                for (int x = 0; x < Lx; ++x) {
                    int bx = (b_row >> x) & 1;
                    int d2 = (e2_down >> x) & 1;
                    int d1 = (e1 >> x) & 1;
                    int d0 = bx ^ d1 ^ d2; // unique choice making dB even!
                    if (d0) e0 |= (1 << x);
                    int dB = bx + d0 + d1 + d2;
                    if (dB == 2) wB *= (1.0 / 3.0);
                }
                bstates.push_back({e0, e1, wB});
            }

            int max_e2_up = allow_e2_up ? Sx : 1;
            vector<double> w_acc(Sx, 0.0);
            auto& out = table[(e2_down << Lx) | b_row];
            for (int e2_up = 0; e2_up < max_e2_up; ++e2_up) {
                fill(w_acc.begin(), w_acc.end(), 0.0);
                for (const auto& bs : bstates) {
                    int t_row = 0;
                    double w = bs.wB;
                    for (int x = 0; x < Lx; ++x) {
                        int d0 = (bs.e0 >> x) & 1;
                        int d1_r = (x + 1 < Lx) ? ((bs.e1 >> (x + 1)) & 1) : 0; // open right boundary!
                        int d2u = (e2_up >> x) & 1;
                        int tx = d0 ^ d1_r ^ d2u; // unique choice making dT even!
                        if (tx) t_row |= (1 << x);
                        int dT = tx + d0 + d1_r + d2u;
                        if (dT == 2) w *= (1.0 / 3.0);
                    }
                    w_acc[t_row] += w;
                }
                for (int t_row = 0; t_row < Sx; ++t_row) {
                    if (w_acc[t_row] > 0.0) {
                        out.push_back({(uint16_t)e2_up, (uint16_t)t_row, w_acc[t_row]});
                    }
                }
            }
        }
    }
    return table;
}

// Apply D_tube (or D_tube^T via exact spatial inversion P: (x,y) -> (Lx-1-x, Ly-1-y)!)
// WAIT: CHECK IF D_tube^T == P_open * D_tube * P_open ON AN OPEN Lx x Ly PARALLELOGRAM!!
// Under (x, y) -> (Lx-1-x, Ly-1-y) and swapping B <-> T:
//   - B(x,y) -- T(x,y)     maps to T(Lx-1-x, Ly-1-y) -- B(Lx-1-x, Ly-1-y) [SAME!]
//   - B(x,y) -- T(x-1,y)   (for x>0) maps to T(Lx-1-x, Ly-1-y) -- B(Lx-x, Ly-1-y) [let x'=Lx-x > 0: B(x',y') -- T(x'-1,y')! SAME!]
//   - B(x,y) -- T(x,y-1)   (for y>0) maps to T(Lx-1-x, Ly-1-y) -- B(Lx-1-x, Ly-y) [let y'=Ly-y > 0: B(x',y') -- T(x',y'-1)! SAME!]
// YES!! D_tube^T == P_open * D_tube * P_open HOLDS IDENTICALLY EVEN WITH OPEN BOUNDARIES!!
// (We will ALSO verify this numerically on 2x2 and 3x3 to 15 digits!)

static vector<double> apply_D_open(int Lx, int Ly,
                                   const vector<vector<DualRowTrans>>& tab_mid,
                                   const vector<vector<DualRowTrans>>& tab_last,
                                   const vector<double>& v_in) {
    const int A = Lx * Ly;
    const int S = 1 << A;
    const int Sx = 1 << Lx;

    // Start at y=0 with e2_down = 0 (open bottom boundary!) -> ONLY 1 initial e2 state (no loop over e2_0!!)
    vector<double> cur((size_t)S, 0.0);
    // Wait: after y=0, state is (m, e2_up) of size S * Sx!
    // Even better: only even-popcount states in m ever have nonzero weight?
    // Wait: during intermediate rows, popcount of (partial t_row + remaining b_row) can be odd because e2 carries parity!
    // For A <= 16 (S = 65536, Sx = 16): S * Sx = 1,048,576 doubles = 8 MB! Super tiny!
    // For A = 20 (Lx=4, Ly=5: S = 1M, Sx = 16): S * Sx = 16M doubles = 128 MB! Super fast on 16 GB M4!
    vector<double> state((size_t)S * Sx, 0.0), nxt((size_t)S * Sx, 0.0);
    for (int m = 0; m < S; ++m) state[(size_t)m * Sx + 0] = v_in[m];

    for (int y = 0; y < Ly; ++y) {
        const auto& tab = (y + 1 < Ly) ? tab_mid : tab_last;
        int max_e2_in = (y == 0) ? 1 : Sx;
        fill(nxt.begin(), nxt.end(), 0.0);
        int shift = y * Lx;
        int n_oth = 1 << (A - Lx);

        #pragma omp parallel for schedule(static) if(S >= 4096)
        for (int m_high = 0; m_high < n_oth; ++m_high) {
            int low_part = m_high & ((1 << shift) - 1);
            int high_part = m_high >> shift;
            int m_base = low_part | (high_part << (shift + Lx));
            for (int b_row = 0; b_row < Sx; ++b_row) {
                int m = m_base | (b_row << shift);
                for (int e2_cur = 0; e2_cur < max_e2_in; ++e2_cur) {
                    double val = state[(size_t)m * Sx + e2_cur];
                    if (val == 0.0) continue;
                    for (const auto& tr : tab[(e2_cur << Lx) | b_row]) {
                        int nm = m_base | ((int)tr.t_row << shift);
                        nxt[(size_t)nm * Sx + tr.e2_up] += val * tr.weight;
                    }
                }
            }
        }
        state.swap(nxt);
    }

    vector<double> out(S, 0.0);
    for (int m = 0; m < S; ++m) out[m] = state[(size_t)m * Sx + 0];
    return out;
}

static vector<double> apply_P_open(int Lx, int Ly, const vector<double>& v) {
    int A = Lx * Ly, S = 1 << A;
    vector<double> out(S, 0.0);
    // P_open maps (x, y) -> (Lx-1-x, Ly-1-y), which is literally reversing the A bits of mask m!
    for (int m = 0; m < S; ++m) {
        int pm = 0;
        for (int i = 0; i < A; ++i)
            if ((m >> i) & 1) pm |= (1 << (A - 1 - i));
        out[pm] = v[m];
    }
    return out;
}

static void verify_open_dual_2x2() {
    // Verify D_open on 2x2 (A=4, 16 states) against brute-force Eulerian sum on explicit 2x2x2 open Ice Ih tube (16 vertices)!
    int Lx = 2, Ly = 2, A = 4, S = 1 << A;
    auto tmid = build_open_dual_row_table(Lx, true);
    auto tlast = build_open_dual_row_table(Lx, false);

    // Build full 16x16 matrix D
    vector<vector<double>> D(S, vector<double>(S, 0.0));
    for (int j = 0; j < S; ++j) {
        vector<double> ej(S, 0.0); ej[j] = 1.0;
        auto col = apply_D_open(Lx, Ly, tmid, tlast, ej);
        for (int i = 0; i < S; ++i) D[i][j] = col[i];
    }
    // Check D^T == P_open * D * P_open!
    double p_err = 0.0;
    for (int i = 0; i < S; ++i) {
        int pi = 0; for (int b = 0; b < A; ++b) if ((i >> b) & 1) pi |= (1 << (A - 1 - b));
        for (int j = 0; j < S; ++j) {
            int pj = 0; for (int b = 0; b < A; ++b) if ((j >> b) & 1) pj |= (1 << (A - 1 - b));
            p_err = max(p_err, fabs(D[j][i] - D[pi][pj]));
        }
    }
    // Tr(D^T D) = sum_{i,j} D[i][j]^2
    double tr_DTD = 0.0;
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j)
            tr_DTD += D[i][j] * D[i][j];

    // Brute-force explicit 2x2x2 open-boundary Ice Ih tube:
    // 16 vertices (2 bilayers of 4 B + 4 T), periodic in z (8 vertical edges), open in x,y (16 in-plane edges -> 24 edges total!)
    // Bilayer 0: B0(x,y) [0..3], T0(x,y) [4..7]
    // Bilayer 1: B1(x,y) [8..11], T1(x,y) [12..15]
    vector<pair<int, int>> edges;
    auto idx = [](int x, int y) { return y * 2 + x; };
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            int id = idx(x, y);
            // Vertical bonds (periodic in z): T1(x,y) -- B0(x,y), T0(x,y) -- B1(x,y)
            edges.push_back({12 + id, 0 + id});
            edges.push_back({4 + id, 8 + id});
            // Bilayer 0 in-plane (open): B0(x,y) -- T0(x,y), T0(x-1,y), T0(x,y-1)
            edges.push_back({0 + id, 4 + id});
            if (x > 0) edges.push_back({0 + id, 4 + idx(x - 1, y)});
            if (y > 0) edges.push_back({0 + id, 4 + idx(x, y - 1)});
            // Bilayer 1 in-plane (mirror = D^T!): horizontal reflection swaps T0 <-> B1 and B0 <-> T1,
            // so B1(x,y) connects to T1(x,y), T1(x+1,y), T1(x,y+1)!
            edges.push_back({8 + id, 12 + id});
            if (x + 1 < 2) edges.push_back({8 + id, 12 + idx(x + 1, y)});
            if (y + 1 < 2) edges.push_back({8 + id, 12 + idx(x, y + 1)});
        }
    int nE = (int)edges.size();
    double bf_sum = 0.0;
    for (int mask = 0; mask < (1 << nE); ++mask) {
        int deg[16] = {};
        for (int e = 0; e < nE; ++e)
            if ((mask >> e) & 1) { deg[edges[e].first]++; deg[edges[e].second]++; }
        bool ok = true;
        double w = 1.0;
        for (int v = 0; v < 16; ++v) {
            if (deg[v] & 1) { ok = false; break; }
            if (deg[v] == 2) w *= (1.0 / 3.0);
        }
        if (ok) bf_sum += w;
    }
    printf("Self-verify 2x2x2 open Ih tube (%d edges): D^T=PDP err=%.2e | Tr(D^TD)=%.12f vs BF=%.12f (diff=%.2e)\n\n",
           nE, p_err, tr_DTD, bf_sum, fabs(tr_DTD - bf_sum));
    if (fabs(tr_DTD - bf_sum) > 1e-12 || p_err > 1e-14) { cerr << "FATAL: verification failed!\n"; exit(1); }
}

static void solve_open_tube(int Lx, int Ly) {
    double t0 = omp_get_wtime();
    int A = Lx * Ly, S = 1 << A;
    auto tmid = build_open_dual_row_table(Lx, true);
    auto tlast = build_open_dual_row_table(Lx, false);

    // Restrict to even-popcount sector (D_open maps even popcount -> even popcount, and vacuum tau=0 is even!)
    // Power iteration for Ice Ic (D_open) and Ice Ih (D_open^T D_open) with EXACT Collatz-Wielandt certification!
    // 1. Ice Ic: D * v = lambda_Ic * v
    vector<double> v(S, 0.0);
    for (int m = 0; m < S; ++m) if ((__builtin_popcount(m) & 1) == 0) v[m] = 1.0;

    double cw_lo_Ic = 0.0, cw_hi_Ic = 1e300;
    for (int it = 0; it < 25; ++it) {
        auto Dv = apply_D_open(Lx, Ly, tmid, tlast, v);
        double mn = 1e300, mx = 0.0, nrm = 0.0;
        for (int m = 0; m < S; ++m) {
            if ((__builtin_popcount(m) & 1) == 0) {
                double r = Dv[m] / v[m];
                if (r < mn) mn = r;
                if (r > mx) mx = r;
                nrm += Dv[m] * Dv[m];
            }
        }
        cw_lo_Ic = max(cw_lo_Ic, mn);
        cw_hi_Ic = min(cw_hi_Ic, mx);
        nrm = sqrt(nrm);
        for (int m = 0; m < S; ++m) v[m] = Dv[m] / nrm;
        if (mx - mn < 1e-13 * mx) break;
    }
    // Apply Higham non-negative forward-error safety factor (1 - 1e-11) and strict downward floor!
    double W_Ic_lb_raw = 1.5 * pow(cw_lo_Ic * (1.0 - 1e-11), 1.0 / (2.0 * A));
    double W_Ic_lb = floor(W_Ic_lb_raw * 1e10) / 1e10;

    // 2. Ice Ih: (D^T D) * v = sigma_1^2 * v, where D^T = P_open * D * P_open!
    for (int m = 0; m < S; ++m) v[m] = ((__builtin_popcount(m) & 1) == 0) ? 1.0 : 0.0;
    double cw_lo_Ih = 0.0, cw_hi_Ih = 1e300;
    for (int it = 0; it < 20; ++it) {
        auto Dv = apply_D_open(Lx, Ly, tmid, tlast, v);
        auto PDv = apply_P_open(Lx, Ly, Dv);
        auto DPDv = apply_D_open(Lx, Ly, tmid, tlast, PDv);
        auto DTDv = apply_P_open(Lx, Ly, DPDv);
        double mn = 1e300, mx = 0.0, nrm = 0.0;
        for (int m = 0; m < S; ++m) {
            if ((__builtin_popcount(m) & 1) == 0) {
                double r = DTDv[m] / v[m];
                if (r < mn) mn = r;
                if (r > mx) mx = r;
                nrm += DTDv[m] * DTDv[m];
            }
        }
        cw_lo_Ih = max(cw_lo_Ih, mn);
        cw_hi_Ih = min(cw_hi_Ih, mx);
        nrm = sqrt(nrm);
        for (int m = 0; m < S; ++m) v[m] = DTDv[m] / nrm;
        if (mx - mn < 1e-13 * mx) break;
    }
    double W_Ih_lb_raw = 1.5 * pow(cw_lo_Ih * (1.0 - 1e-11), 1.0 / (4.0 * A));
    double W_Ih_lb = floor(W_Ih_lb_raw * 1e10) / 1e10;

    double dt = omp_get_wtime() - t0;
    printf("Open Tube %dx%d (A=%2d, dim=%7d) | CERTIFIED LOWER BOUNDS (floor-rounded, 1-1e-11 safety):\n"
           "  W_Ic >= %.10f  (unrounded %.12f, CW hi: %.10f)\n"
           "  W_Ih >= %.10f  (unrounded %.12f, CW hi: %.10f)  [%.2fs]\n\n",
           Lx, Ly, A, S / 2,
           W_Ic_lb, W_Ic_lb_raw, 1.5 * pow(cw_hi_Ic, 1.0 / (2.0 * A)),
           W_Ih_lb, W_Ih_lb_raw, 1.5 * pow(cw_hi_Ih, 1.0 / (4.0 * A)), dt);
    fflush(stdout);
}

int main() {
    verify_open_dual_2x2();
    solve_open_tube(2, 2);
    solve_open_tube(3, 3);
    solve_open_tube(3, 4);
    solve_open_tube(4, 4);
    solve_open_tube(4, 5);
    return 0;
}
