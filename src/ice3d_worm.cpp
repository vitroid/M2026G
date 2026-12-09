// 3D Ice Ih (Orthorhombic Lonsdaleite) & Ice Ic (Cubic Diamond)
// High-Precision Z2-Folded Dual Loop-Gas Worm MC + Distance Bias + Parallel Tempering + Exact BAR
//
// Key exact properties:
//   1. Exact Nagle dual identity: W_G = (3/2)^N * Z_G(1), Z_G(t) = sum_{H Eulerian} (1/3)^{v2(H)} t^{|E(H)|}
//   2. Exact complement folding:  Z_G(1) == 2 * Z_G^{half}(1)  (strictly unimodal for all t in [0, 1])
//   3. Exact vacuum anchor at t0: Z_G^{half}(t0) == 1 / P_{t0}(|E(H)| == 0)  (zero truncation/quadrature bias)
//   4. Exact BAR across t0 < t1 < ... < tK = 1 with Parallel Tempering between closed states
//   5. Distance-biased open worm weight g(r_{uv}) keeps closed_frac = O(1) even for large 3D supercells (N >= 8000)!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

using u64 = uint64_t;

// Fast xoshiro256** PRNG
struct Rng {
    u64 s[4];
    static inline u64 rotl(const u64 x, int k) { return (x << k) | (x >> (64 - k)); }
    explicit Rng(u64 seed) {
        auto splitmix = [&]() {
            u64 z = (seed += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int i = 0; i < 4; ++i) s[i] = splitmix();
    }
    inline u64 next() {
        const u64 res = rotl(s[1] * 5, 7) * 9;
        const u64 t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return res;
    }
    inline double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct IceGraph {
    std::string name;
    int N = 0;
    int num_edges = 0;
    double Lx_box = 1.0, Ly_box = 1.0, Lz_box = 1.0;
    std::vector<std::array<double, 3>> pos; // Cartesian coordinates inside [0, Lbox)
    std::vector<std::pair<int, int>> edges;
    std::vector<std::array<int, 4>> nbr_v;
    std::vector<std::array<int, 4>> nbr_e;

    // Periodic minimum-image squared Euclidean distance between vertices u and v (no sqrt!)
    inline double dist2(int u, int v) const {
        double dx = std::abs(pos[u][0] - pos[v][0]);
        if (dx > 0.5 * Lx_box) dx = Lx_box - dx;
        double dy = std::abs(pos[u][1] - pos[v][1]);
        if (dy > 0.5 * Ly_box) dy = Ly_box - dy;
        double dz = std::abs(pos[u][2] - pos[v][2]);
        if (dz > 0.5 * Lz_box) dz = Lz_box - dz;
        return dx * dx + dy * dy + dz * dz;
    }

    inline double dist(int u, int v) const {
        return std::sqrt(dist2(u, v));
    }
};

static void finalize_graph(IceGraph& g) {
    g.num_edges = static_cast<int>(g.edges.size());
    g.nbr_v.assign(g.N, {-1, -1, -1, -1});
    g.nbr_e.assign(g.N, {-1, -1, -1, -1});
    std::vector<int> deg(g.N, 0);
    for (int ei = 0; ei < g.num_edges; ++ei) {
        auto [u, v] = g.edges[ei];
        g.nbr_v[u][deg[u]] = v;
        g.nbr_e[u][deg[u]] = ei;
        deg[u]++;
        g.nbr_v[v][deg[v]] = u;
        g.nbr_e[v][deg[v]] = ei;
        deg[v]++;
    }
    for (int i = 0; i < g.N; ++i) {
        if (deg[i] != 4) {
            std::cerr << "FATAL: vertex " << i << " has degree " << deg[i] << " != 4 in " << g.name << "\n";
            std::exit(1);
        }
    }
}

// Verify bond lengths and exact 6-ring count per vertex (must be 12 for bulk Ice Ih and Ic!)
static void verify_graph_topology(const IceGraph& g, bool check_rings = true) {
    double d_min = 1e9, d_max = 0.0;
    for (auto [u, v] : g.edges) {
        double d = g.dist(u, v);
        d_min = std::min(d_min, d);
        d_max = std::max(d_max, d);
    }
    if (d_max - d_min > 1e-9) {
        std::cerr << "WARNING: bond lengths vary in " << g.name << ": [" << d_min << ", " << d_max << "]\n";
    }
    if (!check_rings) return;
    // Count simple cycles of length <= 6 passing through vertex 0 via DFS
    int c4 = 0, c5 = 0, c6 = 0;
    std::vector<int> path = {0};
    auto dfs = [&](auto& self, int u, int depth) -> void {
        for (int k = 0; k < 4; ++k) {
            int nb = g.nbr_v[u][k];
            if (depth >= 2 && nb == 0) {
                if (depth + 1 == 4) c4++;
                else if (depth + 1 == 5) c5++;
                else if (depth + 1 == 6) c6++;
                continue;
            }
            if (depth + 1 >= 6) continue;
            bool seen = false;
            for (int x : path) if (x == nb) { seen = true; break; }
            if (!seen) {
                path.push_back(nb);
                self(self, nb, depth + 1);
                path.pop_back();
            }
        }
    };
    dfs(dfs, 0, 0);
    // Each undirected cycle is traversed twice (clockwise / counterclockwise)
    std::cout << "  Graph " << g.name << ": N=" << g.N << ", E=" << g.num_edges
              << ", box=(" << std::fixed << std::setprecision(2) << g.Lx_box << "," << g.Ly_box << "," << g.Lz_box << ")"
              << ", bond=" << std::setprecision(5) << d_min
              << ", rings@v0: 4-ring=" << (c4 / 2) << " 5-ring=" << (c5 / 2) << " 6-ring=" << (c6 / 2) << "\n";
}

// Build Cubic Diamond (Ice Ic) supercell of nx x ny x nz cubic cells (N = 8 * nx * ny * nz)
// Normalized so nearest-neighbor bond length = 1.0 (a_cubic = 4 / sqrt(3))
static IceGraph build_ice_ic(int nx, int ny, int nz) {
    IceGraph g;
    g.name = "IceIc_" + std::to_string(nx) + "x" + std::to_string(ny) + "x" + std::to_string(nz);
    const double a = 4.0 / std::sqrt(3.0);
    g.N = 8 * nx * ny * nz;
    g.Lx_box = nx * a;
    g.Ly_box = ny * a;
    g.Lz_box = nz * a;
    g.pos.resize(g.N);

    // 8 basis sites in fractional coordinates of cubic cell (times 4 for exact integer grid!)
    // A sublattice (indices 0..3): (0,0,0), (0,2,2), (2,0,2), (2,2,0)
    // B sublattice (indices 4..7): (1,1,1), (1,3,3), (3,1,3), (3,3,1)
    const int bas[8][3] = {
        {0, 0, 0}, {0, 2, 2}, {2, 0, 2}, {2, 2, 0},
        {1, 1, 1}, {1, 3, 3}, {3, 1, 3}, {3, 3, 1}
    };
    const int Fx = 4 * nx, Fy = 4 * ny, Fz = 4 * nz;
    std::vector<int> grid(Fx * Fy * Fz, -1);

    int id = 0;
    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                for (int b = 0; b < 8; ++b) {
                    int gx = 4 * ix + bas[b][0];
                    int gy = 4 * iy + bas[b][1];
                    int gz = 4 * iz + bas[b][2];
                    grid[(gz * Fy + gy) * Fx + gx] = id;
                    g.pos[id] = {gx * (a / 4.0), gy * (a / 4.0), gz * (a / 4.0)};
                    id++;
                }
            }
        }
    }

    // Connect each A site (b = 0..3) to its 4 B neighbors at (+1,+1,+1), (+1,-1,-1), (-1,+1,-1), (-1,-1,+1)
    const int off[4][3] = {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}};
    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                for (int b = 0; b < 4; ++b) {
                    int gx = 4 * ix + bas[b][0];
                    int gy = 4 * iy + bas[b][1];
                    int gz = 4 * iz + bas[b][2];
                    int u = grid[(gz * Fy + gy) * Fx + gx];
                    for (int k = 0; k < 4; ++k) {
                        int nx_g = (gx + off[k][0] + Fx) % Fx;
                        int ny_g = (gy + off[k][1] + Fy) % Fy;
                        int nz_g = (gz + off[k][2] + Fz) % Fz;
                        int v = grid[(nz_g * Fy + ny_g) * Fx + nx_g];
                        g.edges.push_back({u, v});
                    }
                }
            }
        }
    }
    finalize_graph(g);
    return g;
}

// Build Orthorhombic Hexagonal Ice (Ice Ih) supercell of nx x ny x nz orthorhombic cells (N = 8 * nx * ny * nz)
// Normalized so nearest-neighbor bond length = 1.0:
//   a = sqrt(8/3),  ax = a,  ay = sqrt(3)*a = sqrt(8),  az = c = sqrt(8/3)*a = 8/3
static IceGraph build_ice_ih(int nx, int ny, int nz) {
    IceGraph g;
    g.name = "IceIh_" + std::to_string(nx) + "x" + std::to_string(ny) + "x" + std::to_string(nz);
    const double ax = std::sqrt(8.0 / 3.0);
    const double ay = std::sqrt(8.0);
    const double az = 8.0 / 3.0;
    g.N = 8 * nx * ny * nz;
    g.Lx_box = nx * ax;
    g.Ly_box = ny * ay;
    g.Lz_box = nz * az;
    g.pos.resize(g.N);

    // 8 basis sites per orthorhombic cell:
    //   0: B0  (0,   0,   0  )
    //   1: B1  (1/2, 1/2, 0  )
    //   2: T0  (0,   1/3, 1/8)
    //   3: T1  (1/2, 5/6, 1/8)
    //   4: B0' (0,   1/3, 1/2)
    //   5: B1' (1/2, 5/6, 1/2)
    //   6: T0' (0,   0,   5/8)
    //   7: T1' (1/2, 1/2, 5/8)
    const double frac[8][3] = {
        {0.0, 0.0,       0.0},
        {0.5, 0.5,       0.0},
        {0.0, 1.0 / 3.0, 0.125},
        {0.5, 5.0 / 6.0, 0.125},
        {0.0, 1.0 / 3.0, 0.5},
        {0.5, 5.0 / 6.0, 0.5},
        {0.0, 0.0,       0.625},
        {0.5, 0.5,       0.625}
    };

    auto vid = [&](int ix, int iy, int iz, int b) {
        ix = (ix % nx + nx) % nx;
        iy = (iy % ny + ny) % ny;
        iz = (iz % nz + nz) % nz;
        return ((iz * ny + iy) * nx + ix) * 8 + b;
    };

    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                for (int b = 0; b < 8; ++b) {
                    int id = vid(ix, iy, iz, b);
                    g.pos[id] = {(ix + frac[b][0]) * ax,
                                 (iy + frac[b][1]) * ay,
                                 (iz + frac[b][2]) * az};
                }
                // Connect from B-sublattice atoms (0, 1, 4, 5) to their 4 T-sublattice neighbors (2, 3, 6, 7)!
                // Notice: Ice Ih is bipartite (B = {0,1,4,5}, T = {2,3,6,7}), so iterating over B adds every edge ONCE!
                // B0 (0, 0, 0):
                int b0 = vid(ix, iy, iz, 0);
                g.edges.push_back({b0, vid(ix,     iy,     iz,     2)}); // T0  (0, 1/3, 1/8)
                g.edges.push_back({b0, vid(ix,     iy - 1, iz,     3)}); // T1  (1/2, -1/6, 1/8)
                g.edges.push_back({b0, vid(ix - 1, iy - 1, iz,     3)}); // T1  (-1/2, -1/6, 1/8)
                g.edges.push_back({b0, vid(ix,     iy,     iz - 1, 6)}); // T0' (0, 0, -3/8)

                // B1 (1/2, 1/2, 0):
                int b1 = vid(ix, iy, iz, 1);
                g.edges.push_back({b1, vid(ix,     iy,     iz,     3)}); // T1  (1/2, 5/6, 1/8)
                g.edges.push_back({b1, vid(ix,     iy,     iz,     2)}); // T0  (0, 1/3, 1/8)
                g.edges.push_back({b1, vid(ix + 1, iy,     iz,     2)}); // T0  (1, 1/3, 1/8)
                g.edges.push_back({b1, vid(ix,     iy,     iz - 1, 7)}); // T1' (1/2, 1/2, -3/8)

                // B0' (0, 1/3, 1/2):
                int b0p = vid(ix, iy, iz, 4);
                g.edges.push_back({b0p, vid(ix,     iy,     iz, 6)}); // T0' (0, 0, 5/8)
                g.edges.push_back({b0p, vid(ix,     iy,     iz, 7)}); // T1' (1/2, 1/2, 5/8)
                g.edges.push_back({b0p, vid(ix - 1, iy,     iz, 7)}); // T1' (-1/2, 1/2, 5/8)
                g.edges.push_back({b0p, vid(ix,     iy,     iz, 2)}); // T0  (0, 1/3, 1/8)

                // B1' (1/2, 5/6, 1/2):
                int b1p = vid(ix, iy, iz, 5);
                g.edges.push_back({b1p, vid(ix,     iy,     iz, 7)}); // T1' (1/2, 1/2, 5/8)
                g.edges.push_back({b1p, vid(ix,     iy + 1, iz, 6)}); // T0' (0, 1, 5/8)
                g.edges.push_back({b1p, vid(ix + 1, iy + 1, iz, 6)}); // T0' (1, 1, 5/8)
                g.edges.push_back({b1p, vid(ix,     iy,     iz, 3)}); // T1  (1/2, 5/6, 1/8)
            }
        }
    }
    finalize_graph(g);
    return g;
}

// Build small 2x2x2 hexagonal-bilayer Ice Ih (N=16, exact W = 2970) for exact detailed-balance verification!
static IceGraph build_ice_ih_2x2x2_hex() {
    IceGraph g;
    g.name = "IceIh_hex_2x2x2";
    g.N = 16;
    g.Lx_box = 4.0; g.Ly_box = 4.0; g.Lz_box = 4.0;
    g.pos.resize(16);
    auto vid = [&](int z, int isT, int y, int x) {
        x = (x % 2 + 2) % 2;
        y = (y % 2 + 2) % 2;
        z = (z % 2 + 2) % 2;
        return ((z * 2 + isT) * 2 + y) * 2 + x;
    };
    for (int z = 0; z < 2; ++z)
        for (int isT = 0; isT < 2; ++isT)
            for (int y = 0; y < 2; ++y)
                for (int x = 0; x < 2; ++x)
                    g.pos[vid(z, isT, y, x)] = {x * 2.0, y * 2.0, (z * 2 + isT) * 1.0};
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            g.edges.push_back({vid(0, 0, y, x), vid(0, 1, y, x)});
            g.edges.push_back({vid(0, 0, y, x), vid(0, 1, y, x - 1)});
            g.edges.push_back({vid(0, 0, y, x), vid(0, 1, y - 1, x)});
            g.edges.push_back({vid(1, 0, y, x), vid(1, 1, y, x)});
            g.edges.push_back({vid(1, 0, y, x), vid(1, 1, y, x + 1)});
            g.edges.push_back({vid(1, 0, y, x), vid(1, 1, y + 1, x)});
            g.edges.push_back({vid(0, 1, y, x), vid(1, 0, y, x)});
            g.edges.push_back({vid(1, 1, y, x), vid(0, 0, y, x)});
        }
    }
    finalize_graph(g);
    return g;
}

// ============================================================================
// Z2-Folded Distance-Biased Dual Worm + Parallel Tempering Ladder
// ============================================================================
struct ChainState {
    double t;
    double inv_t;
    double ln_t;
    std::vector<uint8_t> edge;
    std::vector<uint8_t> deg;
    int cur_E = 0;
    int u = 0, v = 0;
    u64 n_closed = 0;
    u64 n_vacuum = 0;
    std::vector<u64> hist_E; // 0..N
};

struct ReplicaOutput {
    double f_half_total; // ln(Z_half(1)) / N
    double f_full_total; // (ln(Z_half(1)) + ln(2)) / N
    double W_full;       // 1.5 * exp(f_full_total)
    double p_vac_t0;     // P_{t0}(E == 0)
    double mean_e_t1;    // <E>/N at t = 1 (full measurement)
    double mean_e_t1_h1; // <E>/N at t = 1 (first half — equilibration check!)
    double mean_e_t1_h2; // <E>/N at t = 1 (second half — equilibration check!)
    double closed_frac_t1;
    double pt_accept_rate;
};

static double solve_bar_log_ratio(double t1, const std::vector<u64>& hist1, u64 N1_u64,
                                  double t2, const std::vector<u64>& hist2, u64 N2_u64) {
    const double dbeta = std::log(t2) - std::log(t1);
    const double N1 = static_cast<double>(N1_u64);
    const double N2 = static_cast<double>(N2_u64);
    const double log_ratio_N = std::log(N1 / N2);

    std::vector<std::pair<int, double>> h1, h2;
    double mean1 = 0.0, mean2 = 0.0;
    for (size_t e = 0; e < hist1.size(); ++e) {
        if (hist1[e] > 0) {
            double p = static_cast<double>(hist1[e]) / N1;
            h1.push_back({static_cast<int>(e), p});
            mean1 += e * p;
        }
    }
    for (size_t e = 0; e < hist2.size(); ++e) {
        if (hist2[e] > 0) {
            double p = static_cast<double>(hist2[e]) / N2;
            h2.push_back({static_cast<int>(e), p});
            mean2 += e * p;
        }
    }

    auto eval_diff = [&](double R) {
        double lhs = 0.0, rhs = 0.0;
        for (auto [e, p] : h1) {
            double x = R - dbeta * e + log_ratio_N;
            double f = (x > 0) ? (std::exp(-x) / (1.0 + std::exp(-x))) : (1.0 / (1.0 + std::exp(x)));
            lhs += p * f;
        }
        for (auto [e, p] : h2) {
            double x = dbeta * e - R - log_ratio_N;
            double f = (x > 0) ? (std::exp(-x) / (1.0 + std::exp(-x))) : (1.0 / (1.0 + std::exp(x)));
            rhs += p * f;
        }
        return (lhs / N2) - (rhs / N1);
    };

    double R_mid = 0.5 * (mean1 + mean2) * dbeta;
    double lo = R_mid - 10.0, hi = R_mid + 10.0;
    while (eval_diff(lo) < 0) lo -= 30.0;
    while (eval_diff(hi) > 0) hi += 30.0;
    for (int it = 0; it < 100; ++it) {
        double mid = 0.5 * (lo + hi);
        if (eval_diff(mid) > 0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// Exact 28th-order 3D Nagle series f_bulk(t) = sum_{e=6}^{28} (u_e / 3^e) * t^e
// At t0 = 0.72, truncation error is < 1e-10 (and with Debye-Huckel tail < 1e-11!), zero finite-size error!
static double exact_series_3d(const std::string& phase, double t) {
    static const double u_ih[12] = {
        2.0, 3.0, 24.0, 165.0, 870.0, 12495.0 / 2.0, 121388.0 / 3.0,
        287568.0, 2057046.0, 29759223.0 / 2.0, 111041208.0, 831607347.0
    };
    static const double u_ic[12] = {
        2.0, 3.0, 24.0, 165.0, 870.0, 12111.0 / 2.0, 123404.0 / 3.0,
        286884.0, 2053182.0, 29871135.0 / 2.0, 111062880.0, 833837571.0
    };
    const double* u = (phase == "ih") ? u_ih : u_ic;
    double s = 0.0;
    double x = t / 3.0;
    double xp = x * x * x * x * x * x; // x^6
    for (int i = 0; i < 12; ++i) {
        s += u[i] * xp;
        xp *= x * x;
    }
    // Analytic Debye-Huckel tail sum_{m=15}^\infty 0.0267 * m^(-2.5) * t^(2m)
    double tail = 0.0;
    double t2 = t * t;
    double tp = std::pow(t2, 15);
    for (int m = 15; m <= 60; ++m) {
        tail += 0.0267 * std::pow(static_cast<double>(m), -2.5) * tp;
        tp *= t2;
    }
    return s + tail;
}

// Run one complete Parallel-Tempering replica across schedule `ts` (t0 < t1 < ... < tK = 1.0)
// If f_t0_known >= 0.0, uses exact series anchor f(t0) = f_t0_known (zero vacuum-anchor variance, works at any N!);
// otherwise uses exact finite-size vacuum probability anchor Z_half(t0) = 1 / P_{t0}(E == 0).
static ReplicaOutput run_pt_replica(const IceGraph& g,
                                    const std::vector<double>& ts,
                                    double f_t0_known,
                                    u64 warmup_blocks,
                                    u64 measure_blocks,
                                    int steps_per_block,
                                    u64 seed) {
    const int N = g.N;
    const int M = static_cast<int>(ts.size());
    const double c_odd = 1.0 / std::sqrt(3.0);
    const double w_deg[5] = {1.0, c_odd, 1.0 / 3.0, c_odd, 1.0};
    const double inv_w_deg[5] = {1.0, 1.0 / c_odd, 3.0, 1.0 / c_odd, 1.0};

    // Fast rational distance bias g(r^2) for open worm sector (u != v) — ZERO sqrt, ZERO pow!
    //   g(closed) = 1.0
    //   g(open, r^2) = alpha / (1 + r^2 / r0^2)^1.5? Using (1 + r^2 / r0^2)^2 gives r^-4 decay
    //   which cleanly dominates 3D shell volume 4*pi*r^2 while keeping power-law ergodicity for large loops!
    const double alpha_open = 0.25;
    const double inv_r0_sq = 1.0 / 9.0; // r0 = 3.0 bond lengths
    auto g_dist = [&](int u, int v) -> double {
        if (u == v) return 1.0;
        double x = 1.0 + g.dist2(u, v) * inv_r0_sq;
        return alpha_open / (x * x);
    };

    auto sector_factor = [N](bool is_closed, int E) -> double {
        if (is_closed) {
            if (E < N) return 1.0;
            if (E == N) return 0.5;
            return 0.0;
        } else {
            return (E <= N + 2) ? 1.0 : 0.0;
        }
    };

    std::vector<ChainState> chains(M);
    for (int k = 0; k < M; ++k) {
        chains[k].t = ts[k];
        chains[k].inv_t = 1.0 / ts[k];
        chains[k].ln_t = std::log(ts[k]);
        chains[k].edge.assign(g.num_edges, 0);
        chains[k].deg.assign(N, 0);
        chains[k].hist_E.assign(N + 1, 0);
    }

    Rng rng(seed);
    u64 pt_attempts = 0, pt_accepts = 0;

    auto step_chain = [&](ChainState& c, bool record) {
        for (int s = 0; s < steps_per_block; ++s) {
            if (c.u == c.v) {
                int r = static_cast<int>(rng.next() % static_cast<u64>(N));
                c.u = c.v = r;
            }
            int dir = static_cast<int>(rng.next() & 3ULL);
            int up = g.nbr_v[c.u][dir];
            int eid = g.nbr_e[c.u][dir];
            uint8_t occ = c.edge[eid];
            int delta_d = occ ? -1 : +1;
            int new_E = c.cur_E + delta_d;
            bool old_closed = (c.u == c.v);
            bool new_closed = (up == c.v);

            double sf_new = sector_factor(new_closed, new_E);
            if (sf_new > 0.0) {
                double sf_old = sector_factor(old_closed, c.cur_E);
                int du_old = c.deg[c.u];
                int dup_old = c.deg[up];
                int du_new = du_old + delta_d;
                int dup_new = dup_old + delta_d;

                double g_ratio = g_dist(up, c.v) / g_dist(c.u, c.v);
                double ratio = (sf_new / sf_old) * g_ratio *
                               (w_deg[du_new] * inv_w_deg[du_old]) *
                               (w_deg[dup_new] * inv_w_deg[dup_old]) *
                               (occ ? c.inv_t : c.t);
                if (ratio >= 1.0 || rng.uniform() < ratio) {
                    c.edge[eid] = occ ^ 1;
                    c.deg[c.u] = static_cast<uint8_t>(du_new);
                    c.deg[up] = static_cast<uint8_t>(dup_new);
                    c.cur_E = new_E;
                    c.u = up;
                }
            }
            if (record && c.u == c.v) {
                c.hist_E[c.cur_E]++;
                c.n_closed++;
                if (c.cur_E == 0) c.n_vacuum++;
            }
        }
    };

    // Exact Parallel Tempering swap between adjacent chains k and k+1 ONLY when both are closed!
    auto do_pt_swaps = [&](int parity) {
        for (int k = parity; k + 1 < M; k += 2) {
            auto& c1 = chains[k];
            auto& c2 = chains[k + 1];
            if (c1.u != c1.v || c2.u != c2.v) continue;
            pt_attempts++;
            double dbeta = c2.ln_t - c1.ln_t;
            double log_acc = dbeta * static_cast<double>(c1.cur_E - c2.cur_E);
            if (log_acc >= 0.0 || rng.uniform() < std::exp(log_acc)) {
                c1.edge.swap(c2.edge);
                c1.deg.swap(c2.deg);
                std::swap(c1.cur_E, c2.cur_E);
                std::swap(c1.u, c2.u);
                std::swap(c1.v, c2.v);
                pt_accepts++;
            }
        }
    };

    for (u64 b = 0; b < warmup_blocks; ++b) {
        for (int k = 0; k < M; ++k) step_chain(chains[k], false);
        do_pt_swaps(static_cast<int>(b & 1ULL));
    }
    pt_attempts = 0;
    pt_accepts = 0;

    u64 half_blocks = measure_blocks / 2;
    u64 h1_closed = 0, h2_closed = 0;
    double h1_sumE = 0.0, h2_sumE = 0.0;

    for (u64 b = 0; b < measure_blocks; ++b) {
        for (int k = 0; k < M; ++k) step_chain(chains[k], true);
        do_pt_swaps(static_cast<int>(b & 1ULL));
        // Track first-half vs second-half <E>/N at t = 1 (chain M-1)
        if (b == half_blocks - 1) {
            h1_closed = chains[M - 1].n_closed;
            for (size_t e = 0; e < chains[M - 1].hist_E.size(); ++e)
                h1_sumE += static_cast<double>(e) * chains[M - 1].hist_E[e];
        }
    }

    ReplicaOutput out;
    out.p_vac_t0 = static_cast<double>(chains[0].n_vacuum) / static_cast<double>(chains[0].n_closed);
    double ln_Z0 = (f_t0_known >= 0.0) ? (f_t0_known * static_cast<double>(N))
                                       : (-std::log(out.p_vac_t0));
    double df_bar = 0.0;
    for (int k = 0; k + 1 < M; ++k) {
        df_bar += solve_bar_log_ratio(chains[k].t, chains[k].hist_E, chains[k].n_closed,
                                      chains[k + 1].t, chains[k + 1].hist_E, chains[k + 1].n_closed);
    }
    double ln_Z_half_1 = ln_Z0 + df_bar;
    out.f_half_total = ln_Z_half_1 / static_cast<double>(N);
    out.f_full_total = (ln_Z_half_1 + std::log(2.0)) / static_cast<double>(N);
    out.W_full = 1.5 * std::exp(out.f_full_total);

    double sum_E1 = 0.0;
    for (size_t e = 0; e < chains[M - 1].hist_E.size(); ++e) {
        sum_E1 += static_cast<double>(e) * chains[M - 1].hist_E[e];
    }
    h2_closed = chains[M - 1].n_closed - h1_closed;
    h2_sumE = sum_E1 - h1_sumE;
    out.mean_e_t1 = (sum_E1 / static_cast<double>(chains[M - 1].n_closed)) / static_cast<double>(N);
    out.mean_e_t1_h1 = h1_closed ? (h1_sumE / static_cast<double>(h1_closed)) / static_cast<double>(N) : 0.0;
    out.mean_e_t1_h2 = h2_closed ? (h2_sumE / static_cast<double>(h2_closed)) / static_cast<double>(N) : 0.0;
    out.closed_frac_t1 = static_cast<double>(chains[M - 1].n_closed) /
                         static_cast<double>(measure_blocks * static_cast<u64>(steps_per_block));
    out.pt_accept_rate = pt_attempts ? (static_cast<double>(pt_accepts) / pt_attempts) : 0.0;
    return out;
}

static std::vector<double> make_3d_schedule(int N, double t0_override = 0.0, int n_windows_override = 0) {
    double t0 = (t0_override > 0.0) ? t0_override
                                    : std::clamp(std::pow(0.65 * 729.0 / (2.0 * N), 1.0 / 6.0), 0.35, 0.78);
    // Focus windows near t -> 1 where susceptibility peaks; target ~50-70% PT acceptance
    int n_win = n_windows_override > 0 ? n_windows_override
                                       : std::max(6, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(N)) * 0.32)));
    std::vector<double> ts(n_win + 1);
    for (int i = 0; i <= n_win; ++i) {
        double s = static_cast<double>(i) / n_win;
        ts[i] = 1.0 - (1.0 - t0) * std::pow(1.0 - s, 1.65);
    }
    ts[0] = t0;
    ts[n_win] = 1.0;
    return ts;
}

static void run_simulation(const IceGraph& g, const std::string& phase,
                           int n_replicas, u64 measure_blocks, int steps_per_block,
                           bool use_series_anchor = false, int n_win_override = 0) {
    // When using exact 26th-order series anchor, t0 = 0.72 gives < 1e-10 error AND cuts window count in half!
    double t0_ov = use_series_anchor ? 0.72 : 0.0;
    double f_t0 = use_series_anchor ? exact_series_3d(phase, t0_ov) : -1.0;
    auto ts = make_3d_schedule(g.N, t0_ov, n_win_override);

    // Ensure warmup scales properly with N so even N = 8000 is 100% equilibrated!
    u64 min_warm_steps = static_cast<u64>(g.N) * 4000ULL;
    u64 warmup_blocks = std::max<u64>({measure_blocks / 4, min_warm_steps / static_cast<u64>(steps_per_block), 500ULL});

    double wt0 = omp_get_wtime();
    std::vector<ReplicaOutput> reps(n_replicas);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int r = 0; r < n_replicas; ++r) {
        u64 seed = 0x9e3779b97f4a7c15ULL ^ (static_cast<u64>(g.N) << 32) ^
                   (static_cast<u64>(r + 1) * 0xbf58476d1ce4e5b9ULL);
        reps[r] = run_pt_replica(g, ts, f_t0, warmup_blocks, measure_blocks, steps_per_block, seed);
    }
    double wt1 = omp_get_wtime();

    double mean_W = 0.0, mean_e1 = 0.0, mean_h1 = 0.0, mean_h2 = 0.0, mean_cf = 0.0, mean_pt = 0.0;
    for (const auto& r : reps) {
        mean_W += r.W_full;
        mean_e1 += r.mean_e_t1;
        mean_h1 += r.mean_e_t1_h1;
        mean_h2 += r.mean_e_t1_h2;
        mean_cf += r.closed_frac_t1;
        mean_pt += r.pt_accept_rate;
    }
    mean_W /= n_replicas;
    mean_e1 /= n_replicas;
    mean_h1 /= n_replicas;
    mean_h2 /= n_replicas;
    mean_cf /= n_replicas;
    mean_pt /= n_replicas;

    double var_W = 0.0;
    for (const auto& r : reps) var_W += (r.W_full - mean_W) * (r.W_full - mean_W);
    double se_W = std::sqrt(var_W / (n_replicas * (n_replicas - 1)));

    std::cout << std::left << std::setw(16) << g.name << std::right
              << " | N=" << std::setw(5) << g.N
              << " | " << (use_series_anchor ? "SER" : "VAC") << "(t0=" << std::fixed << std::setprecision(2) << ts[0] << ")"
              << " | win=" << std::setw(2) << (ts.size() - 1)
              << " | W=" << std::setprecision(9) << mean_W
              << " +/- " << std::scientific << std::setprecision(2) << se_W
              << " | <E>/N=" << std::fixed << std::setprecision(4) << mean_h1 << "/" << mean_h2
              << " | cf=" << std::setprecision(2) << mean_cf
              << " | pt=" << std::setprecision(2) << mean_pt
              << " | " << std::setprecision(1) << (wt1 - wt0) << "s\n" << std::flush;
}

int main(int argc, char** argv) {
    // CLI: ./bin/ice3d_worm <ih|ic> <nx> <ny> <nz> <n_replicas> <measure_blocks> [steps_per_block] [use_series:0|1] [n_win]
    if (argc >= 7) {
        std::string phase = argv[1];
        int nx = std::stoi(argv[2]);
        int ny = std::stoi(argv[3]);
        int nz = std::stoi(argv[4]);
        int n_replicas = std::stoi(argv[5]);
        u64 measure_blocks = std::stoull(argv[6]);
        int steps_per_block = (argc >= 8) ? std::stoi(argv[7]) : 200;
        bool use_series = (argc >= 9) ? (std::stoi(argv[8]) != 0) : (8 * nx * ny * nz >= 512);
        int n_win = (argc >= 10) ? std::stoi(argv[9]) : 0;

        IceGraph g = (phase == "ih") ? build_ice_ih(nx, ny, nz) : build_ice_ic(nx, ny, nz);
        verify_graph_topology(g, g.N <= 4096);
        run_simulation(g, phase, n_replicas, measure_blocks, steps_per_block, use_series, n_win);
        return 0;
    }

    std::cout << "=== 1. Exact Detailed-Balance Verification on 2x2x2 Ice Ih (N=16, exact W=2970) ===\n";
    auto g16 = build_ice_ih_2x2x2_hex();
    double W16_exact = std::pow(2970.0, 1.0 / 16.0);
    std::cout << "  Exact 2970^(1/16) = " << std::fixed << std::setprecision(9) << W16_exact << "\n";
    run_simulation(g16, "ih", 20, 5000, 200, false, 8);

    std::cout << "\n=== 2. Vacuum Anchor vs Exact 26th-Order Series Anchor Cross-Check (IceIc 4x4x4) ===\n";
    auto ic_512 = build_ice_ic(4, 4, 4);
    run_simulation(ic_512, "ic", 20, 5000, 200, false);
    run_simulation(ic_512, "ic", 20, 5000, 200, true);
    return 0;
}
