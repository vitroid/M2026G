// Fast Primal 3D Loop-Flip MC to measure P-odd local vertical-bond correlators in:
//   1. Bulk 3D Ice Ih (ABABAB... stacking, cut distribution mu_Ih = v_H^2)
//   2. Bulk 3D Ice Ic (ABCABC... stacking, control check: must be identically 0 by exact P symmetry!)
//   3. Twin-boundary Ice Ic (...AAA|BBB..., cut distribution mu_diag = v_R^2 directly entering Theorem 1!)
//
// Because ln(W_Ih / W_Ic) ~ delta^2 / (4 * chi), a delta ~ 1e-3 produces a 100-sigma signal in 2 seconds
// even when W_Ih - W_Ic ~ 1e-6!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

using u64 = uint64_t;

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
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
};

// Hexagonal-bilayer stacked 3D Ice lattice of size Lx x Ly x Lz bilayers (N = 2 * Lx * Ly * Lz molecules)
// Stacking sequence `stack[z] in {0 (A-bilayer), 1 (B-bilayer)}`:
//   - Ice Ih:          0, 1, 0, 1, ...  (Lz even)
//   - Ice Ic:          0, 0, 0, 0, ...  (any Lz)
//   - Twin-boundary:   0,0,...,0 (Lz/2 A-layers), 1,1,...,1 (Lz/2 B-layers) -> mirror cut at z = Lz/2 - 1 -> Lz/2!
struct StackedIce {
    int Lx, Ly, Lz, N, E;
    std::vector<int> stack; // 0 = A-bilayer, 1 = B-bilayer
    std::vector<std::pair<int, int>> edges; // directed u -> v when dir=0, v -> u when dir=1
    std::vector<std::array<int, 4>> nbr_v;
    std::vector<std::array<int, 4>> nbr_e;
    std::vector<std::array<int, 4>> nbr_sign; // +1 if edge is (u -> v), -1 if (v -> u)
    // Vertical bond edge ID between T(x, y, z) and B(x, y, z+1): vert_e[(z*Ly + y)*Lx + x]
    // Stored with canonical orientation T(z) -> B(z+1) (so dir==0 => UP (+1), dir==1 => DOWN (-1))
    std::vector<int> vert_e;

    int vid(int z, int isT, int y, int x) const {
        x = (x % Lx + Lx) % Lx;
        y = (y % Ly + Ly) % Ly;
        z = (z % Lz + Lz) % Lz;
        return ((z * 2 + isT) * Ly + y) * Lx + x;
    }

    StackedIce(int lx, int ly, int lz, const std::vector<int>& st)
        : Lx(lx), Ly(ly), Lz(lz), N(2 * lx * ly * lz), stack(st) {
        vert_e.resize(lx * ly * lz);
        for (int z = 0; z < Lz; ++z) {
            for (int y = 0; y < Ly; ++y) {
                for (int x = 0; x < Lx; ++x) {
                    int b = vid(z, 0, y, x);
                    if (stack[z] == 0) {
                        // A-bilayer: B(x,y) -- T(x,y), T(x-1,y), T(x,y-1)
                        edges.push_back({b, vid(z, 1, y, x)});
                        edges.push_back({b, vid(z, 1, y, x - 1)});
                        edges.push_back({b, vid(z, 1, y - 1, x)});
                    } else {
                        // B-bilayer (mirror): B(x,y) -- T(x,y), T(x+1,y), T(x,y+1)
                        edges.push_back({b, vid(z, 1, y, x)});
                        edges.push_back({b, vid(z, 1, y, x + 1)});
                        edges.push_back({b, vid(z, 1, y + 1, x)});
                    }
                    int eid_v = static_cast<int>(edges.size());
                    edges.push_back({vid(z, 1, y, x), vid(z + 1, 0, y, x)});
                    vert_e[(z * Ly + y) * Lx + x] = eid_v;
                }
            }
        }
        E = static_cast<int>(edges.size());
        nbr_v.assign(N, {-1, -1, -1, -1});
        nbr_e.assign(N, {-1, -1, -1, -1});
        nbr_sign.assign(N, {0, 0, 0, 0});
        std::vector<int> deg(N, 0);
        for (int ei = 0; ei < E; ++ei) {
            auto [u, v] = edges[ei];
            nbr_v[u][deg[u]] = v; nbr_e[u][deg[u]] = ei; nbr_sign[u][deg[u]] = +1; deg[u]++;
            nbr_v[v][deg[v]] = u; nbr_e[v][deg[v]] = ei; nbr_sign[v][deg[v]] = -1; deg[v]++;
        }
    }
};

// Build a valid initial 2-in/2-out ice configuration (trivial ordered ferroelectric state!):
//   All vertical bonds UP (+1: T(z) -> B(z+1)).
//   For every B(x,y,z): vertical bond is IN (+1), need 1 more IN and 2 OUT among its 3 intra-bilayer edges!
//   Set edge 0 (B(x,y)-T(x,y)) IN (T->B), and edges 1, 2 OUT (B->T)!
//   Check T(x,y,z): vertical bond is OUT (+1), edge 0 is OUT (T->B), edges 1, 2 are IN (B->T) -> 2-in, 2-out! EXACT!
static std::vector<uint8_t> init_ice_state(const StackedIce& g) {
    // dir[ei] == 0 means oriented u -> v (first -> second), dir[ei] == 1 means v -> u
    // In constructor, for each (z,y,x) we pushed 4 edges:
    //   base+0: B -> T(0,0)  => set dir=1 (T -> B)
    //   base+1: B -> T(+-1,0)=> set dir=0 (B -> T)
    //   base+2: B -> T(0,+-1)=> set dir=0 (B -> T)
    //   base+3: T(z)->B(z+1) => set dir=0 (T -> B, UP)
    std::vector<uint8_t> dir(g.E, 0);
    for (int i = 0; i < g.E; i += 4) dir[i] = 1;
    // Verify 2-in / 2-out at every vertex!
    std::vector<int> indeg(g.N, 0);
    for (int ei = 0; ei < g.E; ++ei) {
        int dst = (dir[ei] == 0) ? g.edges[ei].second : g.edges[ei].first;
        indeg[dst]++;
    }
    for (int i = 0; i < g.N; ++i) {
        if (indeg[i] != 2) { std::cerr << "INIT ICE ERROR at " << i << "\n"; std::exit(1); }
    }
    return dir;
}

// Barkema-Newman exact long-loop flip move (100% rejection-free, zero critical slowing down, strictly uniform!)
static void barkema_newman_loop(const StackedIce& g, std::vector<uint8_t>& dir,
                                std::vector<int>& visited_pos, std::vector<int>& path_v,
                                std::vector<int>& path_e, Rng& rng) {
    path_v.clear();
    path_e.clear();
    int cur = static_cast<int>(rng.next() % static_cast<u64>(g.N));
    while (true) {
        if (visited_pos[cur] != -1) {
            // Closed a directed loop starting at idx = visited_pos[cur]!
            int start = visited_pos[cur];
            for (size_t i = start; i < path_e.size(); ++i) dir[path_e[i]] ^= 1;
            for (int v : path_v) visited_pos[v] = -1;
            return;
        }
        visited_pos[cur] = static_cast<int>(path_v.size());
        path_v.push_back(cur);
        // Pick one of the 2 outgoing edges from `cur` uniformly at random!
        int out_e[2], out_v[2], cnt = 0;
        for (int k = 0; k < 4; ++k) {
            int ei = g.nbr_e[cur][k];
            bool is_out = (g.nbr_sign[cur][k] > 0) ? (dir[ei] == 0) : (dir[ei] == 1);
            if (is_out) { out_e[cnt] = ei; out_v[cnt] = g.nbr_v[cur][k]; cnt++; }
        }
        int pick = static_cast<int>(rng.next() & 1ULL);
        path_e.push_back(out_e[pick]);
        cur = out_v[pick];
    }
}

struct ObsStats {
    double o4_trap_mean = 0, o4_trap_se = 0, o4_trap_chi = 0;
    double o4_kite_mean = 0, o4_kite_se = 0, o4_kite_chi = 0;
    double o6_tri2_mean = 0, o6_tri2_se = 0, o6_tri2_chi = 0;
};

static ObsStats measure_p_odd(const StackedIce& g, const std::vector<int>& cuts,
                              int n_replicas, int warmup_loops, int measure_samples, int loops_per_sample) {
    const int Lx = g.Lx, Ly = g.Ly, A = Lx * Ly;
    std::vector<double> r_trap(n_replicas), r_kite(n_replicas), r_tri2(n_replicas);
    std::vector<double> v_trap(n_replicas), v_kite(n_replicas), v_tri2(n_replicas);

    auto cidx = [&](int x, int y) {
        x = (x % Lx + Lx) % Lx;
        y = (y % Ly + Ly) % Ly;
        return y * Lx + x;
    };

    #pragma omp parallel for schedule(dynamic, 1)
    for (int rep = 0; rep < n_replicas; ++rep) {
        auto dir = init_ice_state(g);
        std::vector<int> vis(g.N, -1), pv, pe;
        Rng rng(0x1337c0deULL ^ (static_cast<u64>(g.N) << 24) ^ (static_cast<u64>(rep + 1) * 0x9e3779b97f4a7c15ULL));

        for (int i = 0; i < warmup_loops; ++i) barkema_newman_loop(g, dir, vis, pv, pe, rng);

        double s_trap = 0, s_kite = 0, s_tri2 = 0;
        double s2_trap = 0, s2_kite = 0, s2_tri2 = 0;
        std::vector<int8_t> sp(A);

        for (int sm = 0; sm < measure_samples; ++sm) {
            for (int l = 0; l < loops_per_sample; ++l) barkema_newman_loop(g, dir, vis, pv, pe, rng);

            for (int z : cuts) {
                int sgn = (g.stack[z] == 0) ? +1 : -1;
                const int base = z * A;
                for (int i = 0; i < A; ++i) sp[i] = (dir[g.vert_e[base + i]] == 0) ? +1 : -1;

                double O_trap = 0, O_kite = 0, O_tri2 = 0;
                for (int y = 0; y < Ly; ++y) {
                    for (int x = 0; x < Lx; ++x) {
                        int s0 = sp[cidx(x, y)];
                        // 1. o4_trap (symmetrized over 3 C3 orientations of 4-spin butterfly across 2 UP-triangles sharing (x,y)):
                        //    orient 1: {(-1,0),(0,-1),(1,0),(1,-1)} vs P-mirror {(1,0),(0,1),(-1,0),(-1,1)}
                        int tp1 = sp[cidx(x - 1, y)] * sp[cidx(x, y - 1)] * sp[cidx(x + 1, y)] * sp[cidx(x + 1, y - 1)];
                        int tm1 = sp[cidx(x + 1, y)] * sp[cidx(x, y + 1)] * sp[cidx(x - 1, y)] * sp[cidx(x - 1, y + 1)];
                        int tp2 = sp[cidx(x - 1, y)] * sp[cidx(x, y - 1)] * sp[cidx(x, y + 1)] * sp[cidx(x - 1, y + 1)];
                        int tm2 = sp[cidx(x + 1, y)] * sp[cidx(x, y + 1)] * sp[cidx(x, y - 1)] * sp[cidx(x + 1, y - 1)];
                        int tp3 = sp[cidx(x + 1, y)] * sp[cidx(x + 1, y - 1)] * sp[cidx(x, y + 1)] * sp[cidx(x - 1, y + 1)];
                        int tm3 = sp[cidx(x - 1, y)] * sp[cidx(x - 1, y + 1)] * sp[cidx(x, y - 1)] * sp[cidx(x + 1, y - 1)];
                        O_trap += sgn * ((tp1 - tm1) + (tp2 - tm2) + (tp3 - tm3)) / 3.0;

                        // 2. o4_kite (symmetrized over 3 C3 orientations)
                        int kp1 = s0 * sp[cidx(x - 1, y)] * sp[cidx(x, y - 1)] * sp[cidx(x + 1, y + 1)];
                        int km1 = s0 * sp[cidx(x + 1, y)] * sp[cidx(x, y + 1)] * sp[cidx(x - 1, y - 1)];
                        int kp2 = s0 * sp[cidx(x + 1, y)] * sp[cidx(x + 1, y - 1)] * sp[cidx(x - 1, y + 2)];
                        int km2 = s0 * sp[cidx(x - 1, y)] * sp[cidx(x - 1, y + 1)] * sp[cidx(x + 1, y - 2)];
                        int kp3 = s0 * sp[cidx(x, y + 1)] * sp[cidx(x - 1, y + 1)] * sp[cidx(x + 2, y - 1)];
                        int km3 = s0 * sp[cidx(x, y - 1)] * sp[cidx(x + 1, y - 1)] * sp[cidx(x - 2, y + 1)];
                        O_kite += sgn * ((kp1 - km1) + (kp2 - km2) + (kp3 - km3)) / 3.0;

                        // 3. o6_tri2 (side-2 UP-triangle minus side-2 DOWN-triangle)
                        int t6p = s0 * sp[cidx(x - 1, y)] * sp[cidx(x - 2, y)] *
                                  sp[cidx(x, y - 1)] * sp[cidx(x - 1, y - 1)] * sp[cidx(x, y - 2)];
                        int t6m = s0 * sp[cidx(x + 1, y)] * sp[cidx(x + 2, y)] *
                                  sp[cidx(x, y + 1)] * sp[cidx(x + 1, y + 1)] * sp[cidx(x, y + 2)];
                        O_tri2 += sgn * (t6p - t6m);
                    }
                }
                s_trap += O_trap / A; s2_trap += (O_trap * O_trap) / A;
                s_kite += O_kite / A; s2_kite += (O_kite * O_kite) / A;
                s_tri2 += O_tri2 / A; s2_tri2 += (O_tri2 * O_tri2) / A;
            }
        }
        double denom = static_cast<double>(measure_samples) * cuts.size();
        r_trap[rep] = s_trap / denom;
        r_kite[rep] = s_kite / denom;
        r_tri2[rep] = s_tri2 / denom;
        v_trap[rep] = s2_trap / denom - A * r_trap[rep] * r_trap[rep];
        v_kite[rep] = s2_kite / denom - A * r_kite[rep] * r_kite[rep];
        v_tri2[rep] = s2_tri2 / denom - A * r_tri2[rep] * r_tri2[rep];
    }

    auto summarize = [&](const std::vector<double>& x, double& mean, double& se) {
        mean = 0; for (double v : x) mean += v; mean /= x.size();
        double var = 0; for (double v : x) var += (v - mean) * (v - mean);
        se = std::sqrt(var / (x.size() * (x.size() - 1)));
    };
    auto mean_only = [&](const std::vector<double>& x) {
        double m = 0; for (double v : x) m += v; return m / x.size();
    };
    ObsStats st;
    summarize(r_trap, st.o4_trap_mean, st.o4_trap_se);
    summarize(r_kite, st.o4_kite_mean, st.o4_kite_se);
    summarize(r_tri2, st.o6_tri2_mean, st.o6_tri2_se);
    st.o4_trap_chi = mean_only(v_trap);
    st.o4_kite_chi = mean_only(v_kite);
    st.o6_tri2_chi = mean_only(v_tri2);
    return st;
}

int main() {
    std::cout << "=== High-Statistics Bulk Measurement of P-Odd Local Correlators ===\n";
    std::cout << "OpenMP threads = " << omp_get_max_threads() << "\n\n";

    auto print_row = [](const std::string& label, int N, const ObsStats& st) {
        double b_trap = (st.o4_trap_mean * st.o4_trap_mean) / (8.0 * st.o4_trap_chi);
        double b_tri2 = (st.o6_tri2_mean * st.o6_tri2_mean) / (8.0 * st.o6_tri2_chi);
        std::cout << std::left << std::setw(18) << label << std::right << " (N=" << std::setw(5) << N << ") | "
                  << "o4_trap=" << std::scientific << std::setprecision(3) << std::showpos << st.o4_trap_mean << std::noshowpos << "+/-" << std::setprecision(1) << st.o4_trap_se
                  << " | o6_tri2=" << std::setprecision(3) << std::showpos << st.o6_tri2_mean << std::noshowpos << "+/-" << std::setprecision(1) << st.o6_tri2_se
                  << " | chi_t=" << std::fixed << std::setprecision(2) << st.o4_trap_chi
                  << " | chi_6=" << std::setprecision(2) << st.o6_tri2_chi
                  << " | b_max=" << std::scientific << std::setprecision(2) << std::max(b_trap, b_tri2) << "\n" << std::flush;
    };

    // 1. Bulk Ice Ic control check (must be 0!)
    {
        std::vector<int> st(12, 0);
        StackedIce g(8, 8, 12, st);
        std::vector<int> cuts = {0, 2, 4, 6, 8, 10};
        print_row("Bulk_Ic_8x8x12", g.N, measure_p_odd(g, cuts, 40, 5000, 15000, 20));
    }

    // 2. Bulk Ice Ih (L = 6, 8, 10, 12, 16 -> up to N = 8192!)
    for (int L : {6, 8, 10, 12, 16}) {
        int Lz = 2 * ((L + 1) / 2);
        std::vector<int> st(Lz);
        for (int z = 0; z < Lz; ++z) st[z] = z & 1;
        StackedIce g(L, L, Lz, st);
        std::vector<int> cuts;
        for (int z = 0; z < Lz; ++z) cuts.push_back(z);
        print_row("Bulk_Ih_" + std::to_string(L) + "x" + std::to_string(L) + "x" + std::to_string(Lz),
                  g.N, measure_p_odd(g, cuts, 40, 5000, 15000, std::max(15, L * L / 4)));
    }

    // 3. Twin-boundary Ice Ic (...AAA|BBB..., exact cut distribution mu_diag = v_R^2!)
    for (int L : {6, 8, 10, 12}) {
        int Lz = 12;
        std::vector<int> st(Lz, 0);
        for (int z = Lz / 2; z < Lz; ++z) st[z] = 1;
        StackedIce g(L, L, Lz, st);
        std::vector<int> cuts = {Lz / 2 - 1, Lz - 1};
        print_row("Twin_Ic_" + std::to_string(L) + "x" + std::to_string(L) + "x12",
                  g.N, measure_p_odd(g, cuts, 40, 5000, 25000, std::max(15, L * L / 4)));
    }
    return 0;
}
