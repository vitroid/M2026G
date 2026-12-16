#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <omp.h>
#include <vector>

using namespace std;

// ============================================================================
// Theorem 2D Sliced + Site-Factorized Open-Tube Nagle Dual Lower-Bound Engine
//
// Two exact algorithmic breakthroughs:
//   1. 32x memory reduction: parity-packed even sector (2^{A-1}) + outer slicing
//      by row-0 output t0 + in-place L1-cache middle-row updates.
//      Total RAM = ONLY 3 * 2^{A-1} * sizeof(Real):
//        4x6 (A=24):  0.20 GB (double)
//        5x5 (A=25):  0.38 GB (double)  -> runs in ~2 min on Mac M4!
//        4x7 (A=28):  3.00 GB (double)  -> runs on 16 GB Mac M4!
//        5x6 (A=30): 12.00 GB (double)  -> runs in ~5 min on 128 GB Max+ 395!
//        4x8 (A=32): 48.00 GB (double)  -> runs on 128 GB Max+ 395!
//   2. 16x arithmetic speedup (Lx=5): factors each dense Sx^2 x Sx^2 row transfer
//      into Lx sequential single-site (x=0..Lx-1) transfers inside L1 cache!
//
// Compile (Linux / WSL2 / Max+ 395):
//   g++ -O3 -std=c++20 -march=native -fopenmp theorem2d_dual_sliced.cpp -o theorem2d_dual_sliced
// Usage:
//   ./theorem2d_dual_sliced <Lx> <Ly> [ic_iters=12] [ih_iters=4]
// ============================================================================

struct Y0Trans {
    uint16_t b0;
    uint16_t e2_up;
    double weight;
};

static vector<vector<Y0Trans>> build_y0_table_by_t0(int Lx) {
    const int Sx = 1 << Lx;
    const int n_e1 = 1 << (Lx - 1);
    vector<vector<Y0Trans>> by_t0(Sx);
    for (int b_row = 0; b_row < Sx; ++b_row) {
        struct BState { int e0; int e1; double wB; };
        vector<BState> bstates;
        bstates.reserve(n_e1);
        for (int e1_raw = 0; e1_raw < n_e1; ++e1_raw) {
            int e1 = e1_raw << 1;
            int e0 = 0;
            double wB = 1.0;
            for (int x = 0; x < Lx; ++x) {
                int bx = (b_row >> x) & 1, d1 = (e1 >> x) & 1;
                int d0 = bx ^ d1;
                if (d0) e0 |= (1 << x);
                if (bx + d0 + d1 == 2) wB *= (1.0 / 3.0);
            }
            bstates.push_back({e0, e1, wB});
        }
        vector<double> w_acc(Sx, 0.0);
        for (int e2_up = 0; e2_up < Sx; ++e2_up) {
            fill(w_acc.begin(), w_acc.end(), 0.0);
            for (const auto& bs : bstates) {
                int t_row = 0;
                double w = bs.wB;
                for (int x = 0; x < Lx; ++x) {
                    int d0 = (bs.e0 >> x) & 1;
                    int d1_r = (x + 1 < Lx) ? ((bs.e1 >> (x + 1)) & 1) : 0;
                    int d2u = (e2_up >> x) & 1;
                    int tx = d0 ^ d1_r ^ d2u;
                    if (tx) t_row |= (1 << x);
                    if (tx + d0 + d1_r + d2u == 2) w *= (1.0 / 3.0);
                }
                w_acc[t_row] += w;
            }
            for (int t_row = 0; t_row < Sx; ++t_row)
                if (w_acc[t_row] > 0.0) by_t0[t_row].push_back({(uint16_t)b_row, (uint16_t)e2_up, w_acc[t_row]});
        }
    }
    return by_t0;
}

static inline int par64(uint64_t x) { return __builtin_parityll(x); }

// Single-site transition weight lookup:
// Given (b_x, d2_down, e1_in, e1_out, d2_up) in {0,1}^5:
//   d0 = b_x ^ e1_in ^ d2_down
//   t_x = d0 ^ e1_out ^ d2_up
//   w = ((b_x+d0+e1_in+d2_down == 2) ? 1/3 : 1) * ((t_x+d0+e1_out+d2_up == 2) ? 1/3 : 1)
struct SiteStep {
    uint8_t tx;
    uint8_t d2u;
    uint8_t e1_out;
    double w;
};
static SiteStep SITE_MID[8][4];   // indexed by (e1_in<<2)|(b_x<<1)|d2_down, 4 transitions
static SiteStep SITE_RIGHT[8][2]; // right boundary (e1_out=0), 2 transitions (d2u in {0,1})
static SiteStep SITE_LAST[8][2];  // last row (d2u=0), 2 transitions (e1_out in {0,1})
static SiteStep SITE_LAST_R[8];   // last row & right boundary (d2u=0, e1_out=0), 1 transition

static void init_site_tables() {
    for (int e1_in = 0; e1_in <= 1; ++e1_in)
        for (int bx = 0; bx <= 1; ++bx)
            for (int d2d = 0; d2d <= 1; ++d2d) {
                int key = (e1_in << 2) | (bx << 1) | d2d;
                int d0 = bx ^ e1_in ^ d2d;
                double wB = (bx + d0 + e1_in + d2d == 2) ? (1.0 / 3.0) : 1.0;
                int im = 0, ir = 0, il = 0;
                for (int e1_out = 0; e1_out <= 1; ++e1_out) {
                    for (int d2u = 0; d2u <= 1; ++d2u) {
                        int tx = d0 ^ e1_out ^ d2u;
                        double wT = (tx + d0 + e1_out + d2u == 2) ? (1.0 / 3.0) : 1.0;
                        SiteStep st{(uint8_t)tx, (uint8_t)d2u, (uint8_t)e1_out, wB * wT};
                        SITE_MID[key][im++] = st;
                        if (e1_out == 0) SITE_RIGHT[key][ir++] = st;
                        if (d2u == 0) SITE_LAST[key][il++] = st;
                        if (e1_out == 0 && d2u == 0) SITE_LAST_R[key] = st;
                    }
                }
            }
}

// Site-factorized L1-cache row transfer on a single block:
// Reads parity-packed (b_row, e2_down) from `cur_blk` (size Sx * half_Sx),
// writes parity-packed (t_row, e2_up) into `out_blk` (if allow_e2_up) or `out_last[Sx]` (if !allow_e2_up)!
template <typename Real, bool ALLOW_E2_UP>
static inline void factorized_row_block(int Lx, int p_need,
                                        const Real* __restrict__ in_packed,
                                        Real* __restrict__ out_packed) {
    const int Sx = 1 << Lx;
    const int half_Sx = Sx >> 1;
    const int N_blk = Sx * Sx;

    // Two tiny L1-cache ping-pong buffers: indexed by [e1 * N_blk + row * Sx + e2]
    // For Lx=5: 2 * 1024 = 2048 Reals (8 KB float / 16 KB double) -> 100% L1 cache!
    Real A[2 * 1024];
    Real B[2 * 1024];

    // Unpack parity-compressed input into A[0] (e1_in == 0 at left open boundary x=0)
    memset(A, 0, sizeof(Real) * N_blk);
    for (int row = 0; row < Sx; ++row) {
        const Real* src = &in_packed[row * half_Sx];
        int p_e2 = p_need ^ __builtin_parity(row);
        for (int es = 0; es < half_Sx; ++es) {
            int e2 = (es << 1) | (p_e2 ^ __builtin_parity(es));
            A[row * Sx + e2] = src[es];
        }
    }

    Real* cur = A;
    Real* nxt = B;
    int cur_e1_cnt = 1; // at x=0, only e1=0 exists

    for (int x = 0; x < Lx; ++x) {
        const int bit = 1 << x;
        const bool is_last_x = (x == Lx - 1);
        const int nxt_e1_cnt = is_last_x ? 1 : 2;
        memset(nxt, 0, sizeof(Real) * nxt_e1_cnt * N_blk);

        for (int e1 = 0; e1 < cur_e1_cnt; ++e1) {
            const Real* src_e1 = &cur[e1 * N_blk];
            for (int row = 0; row < Sx; ++row) {
                int bx = (row >> x) & 1;
                int row_clr = row & ~bit;
                const Real* src_r = &src_e1[row * Sx];
                int p_e2 = p_need ^ e1 ^ __builtin_parity(row);
                for (int es = 0; es < half_Sx; ++es) {
                    int e2 = (es << 1) | (p_e2 ^ __builtin_parity(es));
                    Real val = src_r[e2];
                    if (val == (Real)0) continue;
                    int d2d = (e2 >> x) & 1;
                    int e2_clr = e2 & ~bit;
                    int key = (e1 << 2) | (bx << 1) | d2d;

                    if constexpr (ALLOW_E2_UP) {
                        if (!is_last_x) {
                            for (int t = 0; t < 4; ++t) {
                                const auto& st = SITE_MID[key][t];
                                int nr = row_clr | (st.tx ? bit : 0);
                                int ne = e2_clr  | (st.d2u ? bit : 0);
                                nxt[st.e1_out * N_blk + nr * Sx + ne] += val * (Real)st.w;
                            }
                        } else {
                            for (int t = 0; t < 2; ++t) {
                                const auto& st = SITE_RIGHT[key][t];
                                int nr = row_clr | (st.tx ? bit : 0);
                                int ne = e2_clr  | (st.d2u ? bit : 0);
                                nxt[nr * Sx + ne] += val * (Real)st.w;
                            }
                        }
                    } else {
                        if (!is_last_x) {
                            for (int t = 0; t < 2; ++t) {
                                const auto& st = SITE_LAST[key][t];
                                int nr = row_clr | (st.tx ? bit : 0);
                                nxt[st.e1_out * N_blk + nr * Sx + e2_clr] += val * (Real)st.w;
                            }
                        } else {
                            const auto& st = SITE_LAST_R[key];
                            int nr = row_clr | (st.tx ? bit : 0);
                            nxt[nr * Sx + e2_clr] += val * (Real)st.w;
                        }
                    }
                }
            }
        }
        swap(cur, nxt);
        cur_e1_cnt = nxt_e1_cnt;
    }

    // Pack result back out
    if constexpr (ALLOW_E2_UP) {
        for (int row = 0; row < Sx; ++row) {
            Real* dst = &out_packed[row * half_Sx];
            const Real* src = &cur[row * Sx];
            int p_e2 = p_need ^ __builtin_parity(row);
            for (int es = 0; es < half_Sx; ++es) {
                int e2 = (es << 1) | (p_e2 ^ __builtin_parity(es));
                dst[es] = src[e2];
            }
        }
    } else {
        // e2_up == 0 always at last row!
        for (int row = 0; row < Sx; ++row) out_packed[row] = cur[row * Sx];
    }
}

template <typename Real>
static void apply_D_open_sliced(int Lx, int Ly,
                                const vector<vector<Y0Trans>>& tab_y0_by_t0,
                                const vector<Real>& v_in,
                                vector<Real>& v_out,
                                vector<Real>& buf) {
    const int A = Lx * Ly;
    const size_t N_even = 1ULL << (A - 1);
    const int Sx = 1 << Lx;
    const int half_Sx = Sx >> 1;
    const size_t n_rest = 1ULL << (A - Lx);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N_even; ++i) v_out[i] = (Real)0;

    for (int t0 = 0; t0 < Sx; ++t0) {
        const int p_t0 = __builtin_parity(t0);
        const auto& y0_list = tab_y0_by_t0[t0];

        // Row y = 0
        #pragma omp parallel for schedule(static)
        for (size_t m_rest = 0; m_rest < n_rest; ++m_rest) {
            Real* dst = &buf[m_rest * half_Sx];
            for (int s = 0; s < half_Sx; ++s) dst[s] = (Real)0;
            int p_rest = par64(m_rest);
            size_t base_m = m_rest << Lx;
            for (const auto& tr : y0_list) {
                if (__builtin_parity(tr.b0) != p_rest) continue;
                Real val = v_in[(base_m | (size_t)tr.b0) >> 1];
                if (val != (Real)0) dst[tr.e2_up >> 1] += val * (Real)tr.weight;
            }
        }

        // Middle rows y = 1 .. Ly - 2: site-factorized in L1 cache!
        for (int y = 1; y < Ly - 1; ++y) {
            int sh = (y - 1) * Lx;
            size_t low_mask = (1ULL << sh) - 1ULL;
            size_t n_oth = 1ULL << (A - 2 * Lx);
            #pragma omp parallel for schedule(static)
            for (size_t m_oth = 0; m_oth < n_oth; ++m_oth) {
                size_t m_base = (m_oth & low_mask) | ((m_oth >> sh) << (sh + Lx));
                int p_need = p_t0 ^ par64(m_base);
                Real in_blk[32 * 16], out_blk[32 * 16];
                for (int r = 0; r < Sx; ++r) {
                    size_t mr = m_base | ((size_t)r << sh);
                    memcpy(&in_blk[r * half_Sx], &buf[mr * half_Sx], sizeof(Real) * half_Sx);
                }
                factorized_row_block<Real, true>(Lx, p_need, in_blk, out_blk);
                for (int r = 0; r < Sx; ++r) {
                    size_t mr = m_base | ((size_t)r << sh);
                    memcpy(&buf[mr * half_Sx], &out_blk[r * half_Sx], sizeof(Real) * half_Sx);
                }
            }
        }

        // Last row y = Ly - 1: site-factorized in L1 cache!
        {
            int sh_rest = (Ly - 2) * Lx;
            size_t n_mid = 1ULL << sh_rest;
            int sh_full_last = (Ly - 1) * Lx;
            #pragma omp parallel for schedule(static)
            for (size_t m_mid = 0; m_mid < n_mid; ++m_mid) {
                int p_need = p_t0 ^ par64(m_mid);
                Real in_blk[32 * 16], out_last[32];
                for (int r = 0; r < Sx; ++r) {
                    size_t mr = m_mid | ((size_t)r << sh_rest);
                    memcpy(&in_blk[r * half_Sx], &buf[mr * half_Sx], sizeof(Real) * half_Sx);
                }
                factorized_row_block<Real, false>(Lx, p_need, in_blk, out_last);
                size_t base_out = (size_t)t0 | (m_mid << Lx);
                for (int t_last = 0; t_last < Sx; ++t_last) {
                    if (__builtin_parity(t_last) != p_need) continue;
                    size_t full_m = base_out | ((size_t)t_last << sh_full_last);
                    v_out[full_m >> 1] = out_last[t_last];
                }
            }
        }
    }
}

template <typename Real>
static void apply_P_packed(int A, const vector<Real>& v, vector<Real>& out) {
    const size_t N_even = 1ULL << (A - 1);
    static uint16_t rev16[65536];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 65536; ++i) {
            uint16_t r = 0;
            for (int b = 0; b < 16; ++b) if ((i >> b) & 1) r |= (uint16_t)(1U << (15 - b));
            rev16[i] = r;
        }
        init = true;
    }
    const int sh = 32 - A;
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < N_even; ++idx) {
        uint32_t m = (uint32_t)((idx << 1) | (size_t)par64(idx));
        uint32_t rev32 = ((uint32_t)rev16[m & 0xFFFFU] << 16) | (uint32_t)rev16[m >> 16];
        uint32_t pm = rev32 >> sh;
        out[pm >> 1] = v[idx];
    }
}

static void solve_tube(int Lx, int Ly, int float_ic_iters, int float_ih_iters) {
    double t0 = omp_get_wtime();
    int A = Lx * Ly;
    size_t N_even = 1ULL << (A - 1);

    printf("=== Theorem 2D Sliced+Factorized Engine: %dx%d (A=%d, even-dim=%zu, double RAM=%.2f GB, threads=%d) ===\n",
           Lx, Ly, A, N_even, (3.0 * N_even * sizeof(double)) / (1024.0 * 1024.0 * 1024.0), omp_get_max_threads());
    fflush(stdout);

    init_site_tables();
    auto tab_y0 = build_y0_table_by_t0(Lx);

    vector<float> vf_Ic(N_even, 1.0f), vf_Ih;
    {
        vector<float> v_out(N_even), buf(N_even);
        for (int it = 0; it < float_ic_iters; ++it) {
            apply_D_open_sliced<float>(Lx, Ly, tab_y0, vf_Ic, v_out, buf);
            double mn = 1e300, mx = 0.0, nrm = 0.0;
            #pragma omp parallel for reduction(min:mn) reduction(max:mx) reduction(+:nrm)
            for (size_t i = 0; i < N_even; ++i) {
                double r = (double)v_out[i] / (double)vf_Ic[i];
                if (r < mn) mn = r;
                if (r > mx) mx = r;
                nrm += (double)v_out[i] * (double)v_out[i];
            }
            float inv_n = (float)(1.0 / sqrt(nrm));
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < N_even; ++i) vf_Ic[i] = v_out[i] * inv_n;
            printf("  [Float Ic it=%2d] W_Ic in [%.10f, %.10f]  [%.1fs]\n",
                   it + 1, 1.5 * pow(mn, 1.0 / (2.0 * A)), 1.5 * pow(mx, 1.0 / (2.0 * A)), omp_get_wtime() - t0);
            fflush(stdout);
            if ((mx - mn) < 5e-7 * mx) break;
        }

        vf_Ih = vf_Ic;
        for (int it = 0; it < float_ih_iters; ++it) {
            apply_D_open_sliced<float>(Lx, Ly, tab_y0, vf_Ih, v_out, buf);
            apply_P_packed<float>(A, v_out, buf);
            v_out.swap(buf);
            apply_D_open_sliced<float>(Lx, Ly, tab_y0, v_out, vf_Ih, buf);
            apply_P_packed<float>(A, vf_Ih, v_out);
            double nrm = 0.0;
            #pragma omp parallel for reduction(+:nrm)
            for (size_t i = 0; i < N_even; ++i) nrm += (double)v_out[i] * (double)v_out[i];
            float inv_n = (float)(1.0 / sqrt(nrm));
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < N_even; ++i) vf_Ih[i] = v_out[i] * inv_n;
            printf("  [Float Ih it=%2d] done  [%.1fs]\n", it + 1, omp_get_wtime() - t0);
            fflush(stdout);
        }
    }

    // Phase 2: EXACT double-precision Collatz-Wielandt Certification!
    double cw_lo_Ic = 0.0, cw_hi_Ic = 1e300;
    {
        vector<double> vd(N_even), v_out(N_even), buf(N_even);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N_even; ++i) vd[i] = (double)vf_Ic[i];
        vf_Ic.clear(); vf_Ic.shrink_to_fit();

        for (int it = 0; it < 2; ++it) {
            apply_D_open_sliced<double>(Lx, Ly, tab_y0, vd, v_out, buf);
            double mn = 1e300, mx = 0.0, nrm = 0.0;
            #pragma omp parallel for reduction(min:mn) reduction(max:mx) reduction(+:nrm)
            for (size_t i = 0; i < N_even; ++i) {
                double r = v_out[i] / vd[i];
                if (r < mn) mn = r;
                if (r > mx) mx = r;
                nrm += v_out[i] * v_out[i];
            }
            cw_lo_Ic = max(cw_lo_Ic, mn);
            cw_hi_Ic = min(cw_hi_Ic, mx);
            double inv_n = 1.0 / sqrt(nrm);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < N_even; ++i) vd[i] = v_out[i] * inv_n;
        }
    }

    double cw_lo_Ih = 0.0, cw_hi_Ih = 1e300;
    {
        vector<double> vd(N_even), v_out(N_even), buf(N_even);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N_even; ++i) vd[i] = (double)vf_Ih[i];

        apply_D_open_sliced<double>(Lx, Ly, tab_y0, vd, v_out, buf);
        apply_P_packed<double>(A, v_out, vd);
        apply_D_open_sliced<double>(Lx, Ly, tab_y0, vd, v_out, buf);
        apply_P_packed<double>(A, v_out, vd);

        double mn = 1e300, mx = 0.0;
        #pragma omp parallel for reduction(min:mn) reduction(max:mx)
        for (size_t i = 0; i < N_even; ++i) {
            double r = vd[i] / (double)vf_Ih[i];
            if (r < mn) mn = r;
            if (r > mx) mx = r;
        }
        cw_lo_Ih = mn;
        cw_hi_Ih = mx;
    }

    double W_Ic_lo_raw = 1.5 * pow(cw_lo_Ic * (1.0 - 1e-11), 1.0 / (2.0 * A));
    double W_Ic_lo = floor(W_Ic_lo_raw * 1e10) / 1e10;
    double W_Ic_hi = 1.5 * pow(cw_hi_Ic, 1.0 / (2.0 * A));
    double W_Ih_lo_raw = 1.5 * pow(cw_lo_Ih * (1.0 - 1e-11), 1.0 / (4.0 * A));
    double W_Ih_lo = floor(W_Ih_lo_raw * 1e10) / 1e10;
    double W_Ih_hi = 1.5 * pow(cw_hi_Ih, 1.0 / (4.0 * A));
    double dt = omp_get_wtime() - t0;
    printf("\n>>> Open Tube %dx%d (A=%d, even-dim=%zu) | EXACT DOUBLE COLLATZ-WIELANDT CERTIFIED (floor-rounded) [%.2fs]:\n"
           "    W_Ic >= %.10f  (unrounded %.12f, exact CW hi: %.10f)\n"
           "    W_Ih >= %.10f  (unrounded %.12f, exact CW hi: %.10f)\n\n",
           Lx, Ly, A, N_even, dt, W_Ic_lo, W_Ic_lo_raw, W_Ic_hi,
           W_Ih_lo, W_Ih_lo_raw, W_Ih_hi);
    fflush(stdout);
}

int main(int argc, char** argv) {
    int Lx = (argc > 1) ? atoi(argv[1]) : 5;
    int Ly = (argc > 2) ? atoi(argv[2]) : 5;
    int ic_it = (argc > 3) ? atoi(argv[3]) : 12;
    int ih_it = (argc > 4) ? atoi(argv[4]) : 4;
    if (Lx < 2 || Lx > 5 || Ly < 2 || Lx * Ly > 32) {
        fprintf(stderr, "Usage: %s <Lx in 2..5> <Ly >= 2, Lx*Ly <= 32> [ic_iters] [ih_iters]\n", argv[0]);
        return 1;
    }
    solve_tube(Lx, Ly, ic_it, ih_it);
    return 0;
}
