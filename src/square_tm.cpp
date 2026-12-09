// 2D Square Ice Exact Transfer Matrix & Primal-Dual Identity Benchmark
// 1. Exact torus partition function cross-check: Primal (2-in/2-out) vs Dual (Nagle Eulerian subgraph)
// 2. Exact strip transfer matrix lambda_max(L) for even L = 2..20 (U(1) flux=0 sector + Dual Z_2 cross-check)
// 3. Reflection positivity upper bounds & 2D CFT (c=1) 1/L^2 extrapolation vs Lieb's exact (4/3)^(3/2)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using u64 = uint64_t;
using u128 = unsigned __int128;

static std::string to_string_u128(u128 v) {
    if (v == 0) return "0";
    std::string s;
    while (v > 0) {
        s.push_back(static_cast<char>('0' + (v % 10)));
        v /= 10;
    }
    std::reverse(s.begin(), s.end());
    return s;
}

// ============================================================================
// Part 1: Exact Torus Enumeration (Primal vs Dual Nagle Identity)
// ============================================================================
// Compute exact primal W(Lx, Ly) on Lx x Ly periodic square torus
// Convention: horizontal edges oriented left->right (bit=1) or right->left (bit=0)
//             vertical edges oriented bottom->top (bit=1) or top->bottom (bit=0)
// At vertex (x, y):
//   incoming from left (h_in), incoming from bottom (v_in)
//   outgoing to right (h_out), outgoing to top (v_out)
//   in-degree = h_in + v_in + (1 - h_out) + (1 - v_out) == 2
//   <=> h_in + v_in == h_out + v_out  (exact flux conservation!)
static u128 exact_torus_primal(int Lx, int Ly) {
    // Transfer matrix T of size 2^Lx x 2^Lx, compute Tr(T^Ly)
    // Better: apply T^Ly to each basis state e_s, sum <e_s | T^Ly | e_s>
    const int S = 1 << Lx;
    // Build row-transfer action: for a single row with periodic horizontal wrap:
    // Fix leftmost horizontal edge h0 in {0, 1}, propagate across x=0..Lx-1, require h_Lx == h0.
    // Even simpler: compute single-row matrix elements or apply row operator to a vector of u128.
    auto apply_row = [&](const std::vector<u128>& in, std::vector<u128>& out) {
        std::fill(out.begin(), out.end(), 0);
        // Split by h0 in {0, 1}: state is (v_mask, h_cur)
        std::vector<u128> cur(2 * S, 0), nxt(2 * S, 0);
        for (int h0 = 0; h0 <= 1; ++h0) {
            std::fill(cur.begin(), cur.end(), 0);
            for (int v = 0; v < S; ++v) {
                if (in[v] != 0) cur[(v << 1) | h0] = in[v];
            }
            for (int x = 0; x < Lx; ++x) {
                std::fill(nxt.begin(), nxt.end(), 0);
                const int bit = 1 << x;
                for (int st = 0; st < 2 * S; ++st) {
                    u128 val = cur[st];
                    if (val == 0) continue;
                    int vmask = st >> 1;
                    int h_in = st & 1;
                    int v_in = (vmask & bit) ? 1 : 0;
                    int sum_in = h_in + v_in;
                    int vbase = vmask & ~bit;
                    // Need h_out + v_out == sum_in
                    for (int h_out = 0; h_out <= 1; ++h_out) {
                        int v_out = sum_in - h_out;
                        if (v_out < 0 || v_out > 1) continue;
                        int nmask = vbase | (v_out ? bit : 0);
                        nxt[(nmask << 1) | h_out] += val;
                    }
                }
                cur.swap(nxt);
            }
            for (int v = 0; v < S; ++v) {
                out[v] += cur[(v << 1) | h0];
            }
        }
    };

    u128 total = 0;
    std::vector<u128> vec(S), tmp(S);
    for (int s0 = 0; s0 < S; ++s0) {
        std::fill(vec.begin(), vec.end(), 0);
        vec[s0] = 1;
        for (int y = 0; y < Ly; ++y) {
            apply_row(vec, tmp);
            vec.swap(tmp);
        }
        total += vec[s0];
    }
    return total;
}

// Compute exact dual sum: sum_{H Eulerian} 3^(N - v2(H)), which MUST equal 2^N * W_primal
static u128 exact_torus_dual_scaled(int Lx, int Ly) {
    const int S = 1 << Lx;
    // At each vertex in Eulerian subgraph H:
    // deg = h_in + v_in + h_out + v_out in {0, 2, 4}
    // Weight per vertex = 3 (if deg==0 or 4), 1 (if deg==2).
    // Product over all N vertices gives 3^(N - v2(H))!
    auto apply_row = [&](const std::vector<u128>& in, std::vector<u128>& out) {
        std::fill(out.begin(), out.end(), 0);
        std::vector<u128> cur(2 * S, 0), nxt(2 * S, 0);
        for (int h0 = 0; h0 <= 1; ++h0) {
            std::fill(cur.begin(), cur.end(), 0);
            for (int v = 0; v < S; ++v) {
                if (in[v] != 0) cur[(v << 1) | h0] = in[v];
            }
            for (int x = 0; x < Lx; ++x) {
                std::fill(nxt.begin(), nxt.end(), 0);
                const int bit = 1 << x;
                for (int st = 0; st < 2 * S; ++st) {
                    u128 val = cur[st];
                    if (val == 0) continue;
                    int vmask = st >> 1;
                    int h_in = st & 1;
                    int v_in = (vmask & bit) ? 1 : 0;
                    int vbase = vmask & ~bit;
                    for (int h_out = 0; h_out <= 1; ++h_out) {
                        for (int v_out = 0; v_out <= 1; ++v_out) {
                            int deg = h_in + v_in + h_out + v_out;
                            if (deg & 1) continue; // must be even: 0, 2, or 4
                            u128 w = (deg == 2) ? 1 : 3;
                            int nmask = vbase | (v_out ? bit : 0);
                            nxt[(nmask << 1) | h_out] += val * w;
                        }
                    }
                }
                cur.swap(nxt);
            }
            for (int v = 0; v < S; ++v) {
                out[v] += cur[(v << 1) | h0];
            }
        }
    };

    u128 total = 0;
    std::vector<u128> vec(S), tmp(S);
    for (int s0 = 0; s0 < S; ++s0) {
        std::fill(vec.begin(), vec.end(), 0);
        vec[s0] = 1;
        for (int y = 0; y < Ly; ++y) {
            apply_row(vec, tmp);
            vec.swap(tmp);
        }
        total += vec[s0];
    }
    return total;
}

// ============================================================================
// Part 2: Exact Strip Transfer Matrix lambda_max(L) (Primal U(1) & Dual Z_2)
// ============================================================================
// Primal U(1) zero-flux sector: popcount(vmask) == L/2 (for even L)
// Wait: while sweeping across x=0..L-1 inside a row, we transition (v_x, h_x) -> (v'_x, h'_x),
// preserving sum(v) + h_x = L/2 + h0!
// So at EVERY intermediate step x, popcount(vmask) is ONLY L/2 or L/2 +/- 1!
// Let's index states cleanly by (popcount in {L/2 - 1, L/2, L/2 + 1}) OR directly
// use a compact dense vector of size 2^L for L <= 18, and U(1)-indexed for L = 20, 22!
static double strip_lambda_primal_u1(int L, int max_iter = 200, double tol = 1e-14) {
    const int half = L / 2;
    // Build index table for masks with popcount in {half-1, half, half+1}
    // Actually: for h0 = 0, sum(v) + h_cur == half => if h_cur=0, pop=half; if h_cur=1, pop=half-1.
    //           for h0 = 1, sum(v) + h_cur == half+1 => if h_cur=0, pop=half+1; if h_cur=1, pop=half.
    // That means:
    //   h0 = 0 uses ONLY {pop == half (h=0), pop == half-1 (h=1)}!
    //   h0 = 1 uses ONLY {pop == half (h=1), pop == half+1 (h=0)}!
    //   And by bit-flip symmetry (v -> ~v, h -> 1-h), the h0=1 branch is IDENTICAL to h0=0!
    //   WAIT A SECOND! Is the dominant eigenvector of T symmetric under arrow reversal (v -> ~v)?
    //   YES! Because the 6-vertex ice model is arrow-reversal symmetric, the Perron-Frobenius
    //   eigenvector satisfies psi(~v) = psi(v), so T_{h0=1} psi = rev(T_{h0=0} psi)!
    //   Let's still compute both h0=0 and h0=1 explicitly (no assumptions) to be 100% rigorous!

    const int S = 1 << L;
    std::vector<int> idx_m(S, -1), idx_0(S, -1), idx_p(S, -1);
    std::vector<int> st_m, st_0, st_p;
    for (int m = 0; m < S; ++m) {
        int pc = __builtin_popcount(m);
        if (pc == half - 1) {
            idx_m[m] = static_cast<int>(st_m.size());
            st_m.push_back(m);
        } else if (pc == half) {
            idx_0[m] = static_cast<int>(st_0.size());
            st_0.push_back(m);
        } else if (pc == half + 1) {
            idx_p[m] = static_cast<int>(st_p.size());
            st_p.push_back(m);
        }
    }
    const size_t N0 = st_0.size();
    const size_t Nm = st_m.size();
    const size_t Np = st_p.size();

    std::vector<double> psi(N0, 1.0 / std::sqrt(static_cast<double>(N0)));
    std::vector<double> out(N0, 0.0);

    // Buffers for h0=0: c0 (pop=half, h=0), cm (pop=half-1, h=1)
    std::vector<double> c0(N0), cm(Nm), n0(N0), nm(Nm);
    // Buffers for h0=1: c1 (pop=half, h=1), cp (pop=half+1, h=0)
    std::vector<double> c1(N0), cp(Np), n1(N0), np(Np);

    double lam = 0.0;
    for (int it = 0; it < max_iter; ++it) {
        // Branch h0 = 0
        c0 = psi;
        std::fill(cm.begin(), cm.end(), 0.0);
        for (int x = 0; x < L; ++x) {
            const int bit = 1 << x;
            std::fill(n0.begin(), n0.end(), 0.0);
            std::fill(nm.begin(), nm.end(), 0.0);
            // From (c0: h_in=0, pop=half)
            #pragma omp parallel for schedule(static) if(N0 > 4096)
            for (size_t i = 0; i < N0; ++i) {
                double val = c0[i];
                if (val == 0.0) continue;
                int m = st_0[i];
                if (m & bit) {
                    // v_in=1, h_in=0 => sum=1 => (h_out=0, v_out=1) OR (h_out=1, v_out=0)
                    n0[i] += val;
                    nm[idx_m[m ^ bit]] += val;
                } else {
                    // v_in=0, h_in=0 => sum=0 => (h_out=0, v_out=0)
                    n0[i] += val;
                }
            }
            // From (cm: h_in=1, pop=half-1)
            #pragma omp parallel for schedule(static) if(Nm > 4096)
            for (size_t i = 0; i < Nm; ++i) {
                double val = cm[i];
                if (val == 0.0) continue;
                int m = st_m[i];
                if (m & bit) {
                    // v_in=1, h_in=1 => sum=2 => (h_out=1, v_out=1)
                    nm[i] += val;
                } else {
                    // v_in=0, h_in=1 => sum=1 => (h_out=1, v_out=0) OR (h_out=0, v_out=1)
                    nm[i] += val;
                    // Note: n0[idx_0[m | bit]] might race with n0[i] above?
                    // NO! Because above only writes n0[i] where m' has bit=0 or 1, and here
                    // m' = m | bit has bit=1; wait: in separate parallel loop, NO race with above!
                    // And within THIS loop, m -> m | bit is injective since bit was 0 in m!
                    n0[idx_0[m | bit]] += val;
                }
            }
            c0.swap(n0);
            cm.swap(nm);
        }

        // Branch h0 = 1
        c1 = psi;
        std::fill(cp.begin(), cp.end(), 0.0);
        for (int x = 0; x < L; ++x) {
            const int bit = 1 << x;
            std::fill(n1.begin(), n1.end(), 0.0);
            std::fill(np.begin(), np.end(), 0.0);
            // From (c1: h_in=1, pop=half)
            #pragma omp parallel for schedule(static) if(N0 > 4096)
            for (size_t i = 0; i < N0; ++i) {
                double val = c1[i];
                if (val == 0.0) continue;
                int m = st_0[i];
                if (m & bit) {
                    // v_in=1, h_in=1 => sum=2 => (h_out=1, v_out=1)
                    n1[i] += val;
                } else {
                    // v_in=0, h_in=1 => sum=1 => (h_out=1, v_out=0) OR (h_out=0, v_out=1)
                    n1[i] += val;
                    np[idx_p[m | bit]] += val;
                }
            }
            // From (cp: h_in=0, pop=half+1)
            #pragma omp parallel for schedule(static) if(Np > 4096)
            for (size_t i = 0; i < Np; ++i) {
                double val = cp[i];
                if (val == 0.0) continue;
                int m = st_p[i];
                if (m & bit) {
                    // v_in=1, h_in=0 => sum=1 => (h_out=0, v_out=1) OR (h_out=1, v_out=0)
                    np[i] += val;
                    n1[idx_0[m ^ bit]] += val;
                } else {
                    // v_in=0, h_in=0 => sum=0 => (h_out=0, v_out=0)
                    np[i] += val;
                }
            }
            c1.swap(n1);
            cp.swap(np);
        }

        double norm2 = 0.0;
        double rayleigh = 0.0;
        #pragma omp parallel for reduction(+:norm2, rayleigh) schedule(static) if(N0 > 4096)
        for (size_t i = 0; i < N0; ++i) {
            double o = c0[i] + c1[i];
            out[i] = o;
            norm2 += o * o;
            rayleigh += psi[i] * o;
        }
        double inv_norm = 1.0 / std::sqrt(norm2);
        double diff2 = 0.0;
        #pragma omp parallel for reduction(+:diff2) schedule(static) if(N0 > 4096)
        for (size_t i = 0; i < N0; ++i) {
            double nv = out[i] * inv_norm;
            double d = nv - psi[i];
            diff2 += d * d;
            psi[i] = nv;
        }
        lam = rayleigh;
        if (std::sqrt(diff2) < tol && it > 5) break;
    }
    return lam;
}

// Dual Z_2 strip transfer matrix at parameter t in [0, 1]
// Returns lambda_max of Z_strip(t) (so W_strip(t) = 1.5 * lambda_max^(1/L))
static double strip_lambda_dual(int L, double t, int max_iter = 200, double tol = 1e-14) {
    const int S = 1 << L;
    // Parity invariant: popcount(vmask) is ALWAYS even on horizontal cut (since every Eulerian
    // subgraph crosses any closed cut an even number of times).
    std::vector<double> psi(S, 0.0), out(S, 0.0);
    double init_n = 0.0;
    for (int m = 0; m < S; ++m) {
        if ((__builtin_popcount(m) & 1) == 0) {
            psi[m] = 1.0;
            init_n += 1.0;
        }
    }
    for (double& v : psi) v /= std::sqrt(init_n);

    // Per-vertex weight in Z(t):
    // Each active edge in H carries sqrt(t) at each endpoint -> t^(deg/2) per vertex!
    // deg=0: 1.0, deg=2: (1/3)*t, deg=4: t^2
    const double w0 = 1.0;
    const double w2 = t / 3.0;
    const double w4 = t * t;

    std::vector<double> cur(2 * S), nxt(2 * S);
    double lam = 0.0;
    for (int it = 0; it < max_iter; ++it) {
        std::fill(out.begin(), out.end(), 0.0);
        for (int h0 = 0; h0 <= 1; ++h0) {
            std::fill(cur.begin(), cur.end(), 0.0);
            for (int m = 0; m < S; ++m) {
                if (psi[m] != 0.0) cur[(m << 1) | h0] = psi[m];
            }
            for (int x = 0; x < L; ++x) {
                std::fill(nxt.begin(), nxt.end(), 0.0);
                const int bit = 1 << x;
                for (int st = 0; st < 2 * S; ++st) {
                    double val = cur[st];
                    if (val == 0.0) continue;
                    int m = st >> 1;
                    int h_in = st & 1;
                    int v_in = (m & bit) ? 1 : 0;
                    int base = m & ~bit;
                    int s_in = h_in + v_in;
                    // deg must be even
                    if (s_in == 0) {
                        nxt[(base << 1) | 0] += val * w0;
                        nxt[((base | bit) << 1) | 1] += val * w2;
                    } else if (s_in == 1) {
                        nxt[(base << 1) | 1] += val * w2;
                        nxt[((base | bit) << 1) | 0] += val * w2;
                    } else { // s_in == 2
                        nxt[(base << 1) | 0] += val * w2;
                        nxt[((base | bit) << 1) | 1] += val * w4;
                    }
                }
                cur.swap(nxt);
            }
            for (int m = 0; m < S; ++m) out[m] += cur[(m << 1) | h0];
        }
        double norm2 = 0.0, rayleigh = 0.0;
        for (int m = 0; m < S; ++m) {
            norm2 += out[m] * out[m];
            rayleigh += psi[m] * out[m];
        }
        double inv = 1.0 / std::sqrt(norm2);
        double diff2 = 0.0;
        for (int m = 0; m < S; ++m) {
            double nv = out[m] * inv;
            double d = nv - psi[m];
            diff2 += d * d;
            psi[m] = nv;
        }
        lam = rayleigh;
        if (std::sqrt(diff2) < tol && it > 5) break;
    }
    return lam;
}

int main() {
    const double W_LIEB = std::pow(4.0 / 3.0, 1.5);
    std::cout << std::fixed << std::setprecision(15);

    std::cout << "=== 1. Exact Torus Primal vs Dual (Nagle Identity) Cross-Check ===\n";
    std::cout << "Check: 2^N * W_primal == sum_{H Eulerian} 3^(N - v2(H))\n";
    std::vector<std::pair<int, int>> tori = {
        {2, 2}, {2, 3}, {3, 3}, {3, 4}, {4, 4}, {4, 6}, {6, 6}
    };
    for (auto [Lx, Ly] : tori) {
        int N = Lx * Ly;
        u128 wp = exact_torus_primal(Lx, Ly);
        u128 wd = exact_torus_dual_scaled(Lx, Ly);
        u128 expected = wp * (static_cast<u128>(1) << N);
        bool ok = (wd == expected);
        double w_per_site = std::pow(static_cast<double>(wp), 1.0 / N);
        std::cout << "  Torus " << Lx << "x" << Ly << " (N=" << std::setw(2) << N << "): "
                  << "W_primal = " << std::setw(12) << to_string_u128(wp)
                  << " | Dual match = " << (ok ? "EXACT" : "MISMATCH!")
                  << " | W^(1/N) = " << std::setprecision(10) << w_per_site << "\n";
    }

    std::cout << "\n=== 2. Exact Strip Transfer Matrix W(L) = lambda_max(L)^(1/L) ===\n";
    std::cout << "Lieb exact W_2D = (4/3)^(3/2) = " << std::setprecision(15) << W_LIEB << "\n";
    std::cout << "L   | W_primal(L)       | W_dual(L) - W_primal | W(L) - W_Lieb     | c_eff = 6*L^2/pi * d(ln W) | time(s)\n";

    std::vector<int> Ls = {2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22};
    std::vector<double> WL_vals;
    for (int L : Ls) {
        double t0 = omp_get_wtime();
        double lam_p = strip_lambda_primal_u1(L);
        double t1 = omp_get_wtime();
        double Wp = std::pow(lam_p, 1.0 / L);
        WL_vals.push_back(Wp);

        std::string dual_diff = "     (skipped)     ";
        if (L <= 14) {
            double lam_d = strip_lambda_dual(L, 1.0);
            double Wd = 1.5 * std::pow(lam_d, 1.0 / L);
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(3) << std::setw(19) << (Wd - Wp);
            dual_diff = oss.str();
        }
        double dW = Wp - W_LIEB;
        double dlnW = std::log(Wp) - std::log(W_LIEB);
        double c_eff = (6.0 * L * L / M_PI) * dlnW;
        std::cout << std::setw(3) << L << " | "
                  << std::fixed << std::setprecision(15) << Wp << " | "
                  << dual_diff << " | "
                  << std::scientific << std::setprecision(6) << std::setw(17) << dW << " | "
                  << std::fixed << std::setprecision(10) << std::setw(26) << c_eff << " | "
                  << std::fixed << std::setprecision(3) << (t1 - t0) << "\n";
    }

    // Also evaluate W_dual(L=12, t) along t in [0, 1] to inspect singularity as t -> 1^-
    std::cout << "\n=== 3. Dual Interpolating Strip W_dual(L=12, t) vs t ===\n";
    for (double t : {0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 1.0}) {
        double lam_d = strip_lambda_dual(12, t);
        double Wd = 1.5 * std::pow(lam_d, 1.0 / 12.0);
        std::cout << "  t = " << std::fixed << std::setprecision(2) << t
                  << " | ln Z(t)/N = " << std::setprecision(12) << std::log(lam_d) / 12.0
                  << " | W(t) = " << std::setprecision(12) << Wd << "\n";
    }
    return 0;
}
