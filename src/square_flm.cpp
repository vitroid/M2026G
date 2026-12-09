// 2D Square Ice High-Order Dual-Basis Finite-Lattice Method (FLM)
// Computes exact integer polynomials Z_{R(w,h)}(t=3u) = sum_{H Eulerian} 9^{v4(H)} u^{|E(H)|}
// up to order u^(2K) (even powers only, since 2D square lattice is bipartite!).
// Outputs FLM weights a(w,h) and exact integer polynomials for exact rational log-expansion in Python.

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

using u64 = uint64_t;
using u128 = unsigned __int128;

// Exact 256-bit unsigned integer (supports values up to ~1.15e77)
struct u256 {
    u64 d[4] = {0, 0, 0, 0};

    bool is_zero() const { return (d[0] | d[1] | d[2] | d[3]) == 0; }

    void add_inplace(const u256& b) {
        u128 c = 0;
        for (int i = 0; i < 4; ++i) {
            c += static_cast<u128>(d[i]) + b.d[i];
            d[i] = static_cast<u64>(c);
            c >>= 64;
        }
    }

    void add_mul9_inplace(const u256& b) {
        u128 c = 0;
        for (int i = 0; i < 4; ++i) {
            c += static_cast<u128>(d[i]) + static_cast<u128>(b.d[i]) * 9u;
            d[i] = static_cast<u64>(c);
            c >>= 64;
        }
    }

    std::string to_decimal() const {
        if (is_zero()) return "0";
        u256 tmp = *this;
        std::string s;
        while (!tmp.is_zero()) {
            u128 rem = 0;
            for (int i = 3; i >= 0; --i) {
                u128 cur = (rem << 64) | tmp.d[i];
                tmp.d[i] = static_cast<u64>(cur / 1000000000ULL);
                rem = cur % 1000000000ULL;
            }
            std::string chunk = std::to_string(static_cast<u64>(rem));
            if (!tmp.is_zero()) {
                chunk = std::string(9 - chunk.size(), '0') + chunk;
            }
            s = chunk + s;
        }
        return s;
    }
};

// Compute exact polynomial Z_{R(w, h)}(3u) up to degree max_deg (even powers only: idx k = degree 2k)
// R(w, h) has (w+1) columns of vertices and (h+1) rows of vertices.
// Open boundaries: no edges cross outside the rectangle.
// Note: Every Eulerian subgraph on a bipartite lattice has EVEN |E(H)|, so we store only even degrees 0, 2, ..., 2*max_half_deg!
// Actually, inside a row sweep, individual edges are added one vertex at a time.
// Let's track edge count directly by adding 1 when an outgoing edge (right or top) is occupied!
//   - At vertex (x, y), we ALREADY counted h_in (when processing x-1) and v_in (when processing y-1).
//   - So when choosing (h_out, v_out), the number of NEW edges added is (h_out + v_out) in {0, 1, 2}!
//   - And vertex degree is deg = h_in + v_in + h_out + v_out in {0, 2, 4}:
//       deg == 0: factor 1
//       deg == 2: factor 1 (since u^(|E|) already accounts for u per edge!)
//       deg == 4: factor 9!
//   WAIT A SECOND! Check that:
//     Total edges added across all vertices = sum_{x,y} (h_out + v_out) = |E(H)| (each edge counted once at its left/bottom endpoint!).
//     Total factor of 9 = 9^{v_4(H)}!
//     So the final coefficient at degree e is EXACTLY the number of Eulerian subgraphs with |E(H)| = e weighted by 9^{v_4(H)}!!
static std::vector<u256> compute_rect_poly(int w, int h, int max_deg) {
    // Ensure w <= h for minimal frontier width (2^(w+1) states, actually 2^w with even parity)
    if (w > h) std::swap(w, h);
    const int Vc = w + 1;       // vertices per row
    const int Vr = h + 1;       // number of rows
    const int S = 1 << Vc;      // vertical edge masks (bits 0..w)
    const int D = max_deg + 1;  // degrees 0..max_deg

    // State vector: [state_id * D + deg]
    // During row sweep: state = (vmask, h_cur), size 2 * S.
    // Even better: prune any vmask whose popcount > remaining budget!
    std::vector<u256> cur(static_cast<size_t>(S) * D);
    std::vector<u256> row_cur(static_cast<size_t>(2 * S) * D);
    std::vector<u256> row_nxt(static_cast<size_t>(2 * S) * D);

    // Track active min/max degree per state for huge speedup!
    std::vector<int> cur_maxd(S, -1);
    std::vector<int> rc_maxd(2 * S, -1), rn_maxd(2 * S, -1);

    // Initial state: bottom boundary has no incoming vertical edges (vmask = 0), deg = 0, val = 1
    cur[0].d[0] = 1;
    cur_maxd[0] = 0;

    for (int y = 0; y < Vr; ++y) {
        const bool is_top = (y == Vr - 1);
        // Load cur into row_cur with h_in = 0 (open left boundary)
        std::fill(rc_maxd.begin(), rc_maxd.end(), -1);
        for (int m = 0; m < S; ++m) {
            if (cur_maxd[m] < 0) continue;
            int st = m << 1; // h_in = 0
            int md = cur_maxd[m];
            rc_maxd[st] = md;
            std::copy_n(&cur[static_cast<size_t>(m) * D], md + 1, &row_cur[static_cast<size_t>(st) * D]);
        }

        for (int x = 0; x < Vc; ++x) {
            const bool is_right = (x == Vc - 1);
            const int bit = 1 << x;
            std::fill(rn_maxd.begin(), rn_maxd.end(), -1);

            for (int st = 0; st < 2 * S; ++st) {
                int md = rc_maxd[st];
                if (md < 0) continue;

                int m = st >> 1;
                int h_in = st & 1;
                int v_in = (m & bit) ? 1 : 0;
                int base = m & ~bit;
                int s_in = h_in + v_in;
                const u256* src = &row_cur[static_cast<size_t>(st) * D];

                for (int h_out = 0; h_out <= (is_right ? 0 : 1); ++h_out) {
                    for (int v_out = 0; v_out <= (is_top ? 0 : 1); ++v_out) {
                        int deg = s_in + h_out + v_out;
                        if (deg & 1) continue; // must be even: 0, 2, or 4

                        int add_e = h_out + v_out;
                        int nmask = base | (v_out ? bit : 0);
                        // Exact lower bound on future edges needed to close open vertical strands:
                        // Each horizontal edge can absorb at most 2 vertical strands (at its two ends),
                        // and the current h_out=1 edge can close 1 vertical strand immediately at x+1 with 0 new edges.
                        // So remaining unmatched vertical strands >= popcount(nmask) - h_out,
                        // needing at least ceil((popcount(nmask) - h_out) / 2) future horizontal edges.
                        int rem_v = __builtin_popcount(nmask) - h_out;
                        int min_future = (rem_v > 0) ? ((rem_v + 1) / 2) : 0;
                        int max_d_allowed = max_deg - add_e - min_future;
                        if (max_d_allowed < 0) continue;

                        int lim = std::min(md, max_d_allowed);
                        int nst = (nmask << 1) | h_out;
                        u256* dst = &row_nxt[static_cast<size_t>(nst) * D];
                        int new_md = lim + add_e;
                        if (rn_maxd[nst] < 0) {
                            std::fill_n(dst, new_md + 1, u256{});
                            rn_maxd[nst] = new_md;
                        } else if (new_md > rn_maxd[nst]) {
                            std::fill_n(dst + rn_maxd[nst] + 1, new_md - rn_maxd[nst], u256{});
                            rn_maxd[nst] = new_md;
                        }

                        if (deg == 4) {
                            for (int d = 0; d <= lim; ++d) {
                                if (!src[d].is_zero()) dst[d + add_e].add_mul9_inplace(src[d]);
                            }
                        } else {
                            for (int d = 0; d <= lim; ++d) {
                                if (!src[d].is_zero()) dst[d + add_e].add_inplace(src[d]);
                            }
                        }
                    }
                }
            }
            row_cur.swap(row_nxt);
            rc_maxd.swap(rn_maxd);
        }

        // Extract h_out = 0 (open right boundary) into cur
        std::fill(cur_maxd.begin(), cur_maxd.end(), -1);
        for (int m = 0; m < S; ++m) {
            int st = m << 1;
            if (rc_maxd[st] < 0) continue;
            int md = rc_maxd[st];
            cur_maxd[m] = md;
            std::copy_n(&row_cur[static_cast<size_t>(st) * D], md + 1, &cur[static_cast<size_t>(m) * D]);
        }
    }

    // Final result is at vmask = 0 (top boundary has no outgoing vertical edges)
    std::vector<u256> poly(D);
    if (cur_maxd[0] >= 0) {
        std::copy_n(&cur[0], cur_maxd[0] + 1, poly.data());
    }
    return poly;
}

int main(int argc, char** argv) {
    int K = 20; // Computes exact series up to order 2*K (default 40!)
    if (argc >= 2) K = std::stoi(argv[1]);
    const int max_deg = 2 * K;

    // Compute exact Enting FLM weights a(w, h) for w + h <= K via direct Mobius inversion:
    // bulk = sum_{w' >= 1, h' >= 1, w'+h' <= K} Delta_w^2 Delta_h^2 psi(w', h')
    std::map<std::pair<int, int>, int64_t> weights;
    for (int wp = 1; wp <= K; ++wp) {
        for (int hp = 1; wp + hp <= K; ++hp) {
            const int dw[3] = {0, -1, -2};
            const int cw[3] = {1, -2, 1};
            for (int i = 0; i < 3; ++i) {
                int w = wp + dw[i];
                if (w <= 0) continue;
                for (int j = 0; j < 3; ++j) {
                    int h = hp + dw[j];
                    if (h <= 0) continue;
                    // Canonicalize (w, h) with w <= h using square lattice symmetry
                    int a = std::min(w, h), b = std::max(w, h);
                    weights[{a, b}] += static_cast<int64_t>(cw[i]) * cw[j];
                }
            }
        }
    }

    std::vector<std::pair<std::pair<int, int>, int64_t>> tasks;
    for (auto& [wh, coef] : weights) {
        if (coef != 0) tasks.push_back({wh, coef});
    }

    double t0 = omp_get_wtime();
    std::vector<std::vector<u256>> results(tasks.size());

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t idx = 0; idx < tasks.size(); ++idx) {
        auto [w, h] = tasks[idx].first;
        results[idx] = compute_rect_poly(w, h, max_deg);
    }
    double t1 = omp_get_wtime();

    std::cerr << "FLM K=" << K << " (order t^" << max_deg << "): "
              << tasks.size() << " rectangles computed in "
              << std::fixed << std::setprecision(3) << (t1 - t0) << " s\n";

    // Output machine-readable format for Python exact rational analysis:
    // First line: K max_deg
    // Subsequent lines: w h weight c_0 c_2 c_4 ... c_{2K}
    std::cout << K << " " << max_deg << "\n";
    for (size_t idx = 0; idx < tasks.size(); ++idx) {
        auto [w, h] = tasks[idx].first;
        int64_t coef = tasks[idx].second;
        std::cout << w << " " << h << " " << coef;
        for (int d = 0; d <= max_deg; d += 2) {
            std::cout << " " << results[idx][d].to_decimal();
        }
        std::cout << "\n";
    }
    return 0;
}
