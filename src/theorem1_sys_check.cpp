// Comprehensive Systematic-Error & Strict Q=0 Sector Verification Suite for Theorem 1
//
// Addresses all methodological checks:
//   Part 1: Exact 3x4 periodic bilayer transfer-matrix audit of finite-Lz bias
//           (Lz = 4, 8, 12, 16, 24, 32 vs Lz = inf) to machine precision.
//   Part 2: Ergodicity cross-check at L = 6, 8, 10 comparing strict Q=0 sector MC
//           (rejecting only delta_Q != 0 z-winding loops) against full-Q MC
//           post-selected on Q = 0.
//   Part 3: Strict Q=0 MC Lz-convergence audit at L = 10 across ALL Lz = 8, 12, 16, 24, 32.
//   Part 4: Fresh independent-seed strict Q=0 production audit for L = 6..24 (Lz = 16, 40 replicas)
//           reporting:
//             - delta_hk +/- SE and chi_hk +/- SE (strictly in Q=0 sector matching Theorem 1)
//             - Bulk Ice Ic zero control WITH standard error (+/- SE)
//             - Non-perturbative RR bounds at fixed eta1 = -0.0015 and pre-fixed eta* = -0.0048
//             - Pooled leave-one-out Jackknife estimators vs replica means (direct Jensen-bias check)
//             - Single-replica integrated autocorrelation time tau_int (in sample-block units)
//             - Constant-plateau chi^2/dof and 1/L linear-regression extrapolation for L >= 10.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <set>
#include <string>
#include <vector>

using u64 = uint64_t;
using Pt = std::pair<int, int>;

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

static Pt apply_d3(Pt p, int g) {
    int x = p.first, y = p.second;
    switch (g) {
        case 0: return {x, y};
        case 1: return {-x - y, x};
        case 2: return {y, -x - y};
        case 3: return {y, x};
        case 4: return {x, -x - y};
        default: return {-x - y, y};
    }
}

static std::vector<Pt> canonical_trans(std::vector<Pt> s) {
    std::sort(s.begin(), s.end());
    int x0 = s[0].first, y0 = s[0].second;
    for (auto& p : s) { p.first -= x0; p.second -= y0; }
    return s;
}

struct SymMotif {
    std::vector<std::array<Pt, 4>> orb_p;
    std::vector<std::array<Pt, 4>> orb_m;
    double scale = 1.0;

    explicit SymMotif(const std::vector<Pt>& base) {
        std::set<std::vector<Pt>> ops;
        for (int g = 0; g < 6; ++g) {
            std::vector<Pt> t;
            for (auto p : base) t.push_back(apply_d3(p, g));
            ops.insert(canonical_trans(std::move(t)));
        }
        for (const auto& op : ops) {
            std::array<Pt, 4> ap, am;
            std::vector<Pt> om;
            for (auto p : op) om.push_back({-p.first, -p.second});
            om = canonical_trans(std::move(om));
            for (int i = 0; i < 4; ++i) { ap[i] = op[i]; am[i] = om[i]; }
            orb_p.push_back(ap);
            orb_m.push_back(am);
        }
        scale = 1.0 / static_cast<double>(orb_p.size());
    }
};

// ============================================================================
// Part 1: Exact 3x4 Bilayer Transfer Matrix Finite-Lz Audit (Q=0 sector)
// ============================================================================
struct RowTrans { uint16_t e2_up, t_row; double weight; };

static std::vector<std::vector<RowTrans>> build_row_table(int Lx) {
    const int Sx = 1 << Lx;
    std::vector<std::vector<RowTrans>> table(Sx * Sx);
    for (int e2_down = 0; e2_down < Sx; ++e2_down) {
        for (int b_row = 0; b_row < Sx; ++b_row) {
            std::vector<std::pair<int, int>> valid_e01;
            for (int e1 = 0; e1 < Sx; ++e1) {
                int e0 = 0; bool ok = true;
                for (int x = 0; x < Lx; ++x) {
                    int d0 = ((b_row >> x) & 1) + 1 - ((e2_down >> x) & 1) - ((e1 >> x) & 1);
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
                    if (counts[t_row] > 0)
                        out.push_back({static_cast<uint16_t>(e2_up), static_cast<uint16_t>(t_row), static_cast<double>(counts[t_row])});
            }
        }
    }
    return table;
}

static void run_exact_tm_lz_audit(const SymMotif& hk) {
    const int Lx = 3, Ly = 4, A = 12, half = 6, Sx = 1 << Lx;
    std::vector<int> states;
    std::vector<int> mask_to_id(1 << A, -1);
    for (int m = 0; m < (1 << A); ++m) {
        if (__builtin_popcount(m) == half) {
            mask_to_id[m] = static_cast<int>(states.size());
            states.push_back(m);
        }
    }
    const int D = static_cast<int>(states.size()); // 924
    auto rtab = build_row_table(Lx);

    std::vector<double> M(D * D, 0.0);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int bi = 0; bi < D; ++bi) {
        int bmask = states[bi];
        int br[4];
        for (int y = 0; y < Ly; ++y) br[y] = (bmask >> (y * Lx)) & (Sx - 1);
        for (int e2_0 = 0; e2_0 < Sx; ++e2_0) {
            std::vector<std::vector<std::pair<int, double>>> dp(Sx), ndp(Sx);
            dp[e2_0].push_back({0, 1.0});
            for (int y = 0; y < Ly; ++y) {
                for (int e = 0; e < Sx; ++e) ndp[e].clear();
                for (int e2c = 0; e2c < Sx; ++e2c) {
                    if (dp[e2c].empty()) continue;
                    const auto& trs = rtab[(e2c << Lx) | br[y]];
                    for (const auto& [tpart, w] : dp[e2c]) {
                        for (const auto& tr : trs) {
                            ndp[tr.e2_up].push_back({tpart | (static_cast<int>(tr.t_row) << (y * Lx)), w * tr.weight});
                        }
                    }
                }
                dp.swap(ndp);
            }
            for (const auto& [tmask, w] : dp[e2_0]) {
                int ti = mask_to_id[tmask];
                if (ti >= 0) M[ti * D + bi] += w;
            }
        }
    }

    std::vector<double> Ohk(D, 0.0);
    auto cidx = [Lx, Ly](int x, int y) {
        x %= Lx; if (x < 0) x += Lx;
        y %= Ly; if (y < 0) y += Ly;
        return y * Lx + x;
    };
    for (int si = 0; si < D; ++si) {
        int m = states[si];
        int8_t sp[12];
        for (int i = 0; i < A; ++i) sp[i] = ((m >> i) & 1) ? +1 : -1;
        int sum = 0;
        for (int y = 0; y < Ly; ++y)
            for (int x = 0; x < Lx; ++x)
                for (size_t oi = 0; oi < hk.orb_p.size(); ++oi) {
                    const auto& ap = hk.orb_p[oi];
                    const auto& am = hk.orb_m[oi];
                    int vp = sp[cidx(x + ap[0].first, y + ap[0].second)] *
                             sp[cidx(x + ap[1].first, y + ap[1].second)] *
                             sp[cidx(x + ap[2].first, y + ap[2].second)] *
                             sp[cidx(x + ap[3].first, y + ap[3].second)];
                    int vm = sp[cidx(x + am[0].first, y + am[0].second)] *
                             sp[cidx(x + am[1].first, y + am[1].second)] *
                             sp[cidx(x + am[2].first, y + am[2].second)] *
                             sp[cidx(x + am[3].first, y + am[3].second)];
                    sum += (vp - vm);
                }
        Ohk[si] = sum * hk.scale;
    }

    std::vector<double> vR(D, 1.0 / std::sqrt(static_cast<double>(D))), tmp(D);
    double rho = 1.0;
    for (int it = 0; it < 200; ++it) {
        std::fill(tmp.begin(), tmp.end(), 0.0);
        for (int i = 0; i < D; ++i) {
            double s = 0.0;
            for (int j = 0; j < D; ++j) s += M[i * D + j] * vR[j];
            tmp[i] = s;
        }
        double nrm = 0.0;
        for (double x : tmp) nrm += x * x;
        rho = std::sqrt(nrm);
        for (int i = 0; i < D; ++i) vR[i] = tmp[i] / rho;
    }
    double rho_exact = 0.0;
    for (int i = 0; i < D; ++i) {
        double s = 0.0;
        for (int j = 0; j < D; ++j) s += M[i * D + j] * vR[j];
        rho_exact += vR[i] * s;
    }
    std::vector<double> MTvR(D, 0.0);
    for (int j = 0; j < D; ++j) {
        double s = 0.0;
        for (int i = 0; i < D; ++i) s += M[i * D + j] * vR[i];
        MTvR[j] = s;
    }
    double o_diag_inf = 0.0, o_trans_inf = 0.0;
    for (int i = 0; i < D; ++i) {
        o_diag_inf += vR[i] * vR[i] * Ohk[i] / A;
        o_trans_inf += (vR[i] * MTvR[i] / rho_exact) * Ohk[i] / A;
    }
    double delta_inf = o_diag_inf - o_trans_inf;
    double sign_fix = (delta_inf >= 0.0) ? +1.0 : -1.0;
    delta_inf *= sign_fix;

    auto matmul = [D](const std::vector<double>& X, const std::vector<double>& Y) {
        std::vector<double> Z(D * D, 0.0);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < D; ++i) {
            for (int k = 0; k < D; ++k) {
                double xik = X[i * D + k];
                if (xik == 0.0) continue;
                for (int j = 0; j < D; ++j) Z[i * D + j] += xik * Y[k * D + j];
            }
        }
        return Z;
    };

    std::vector<double> Mh(D * D);
    for (size_t i = 0; i < Mh.size(); ++i) Mh[i] = M[i] / rho_exact;

    std::vector<std::vector<double>> Mp(17);
    Mp[1] = Mh;
    for (int p = 2; p <= 16; ++p) Mp[p] = matmul(Mp[p - 1], Mh);

    std::cout << "=== Part 1: Exact 3x4 Periodic Bilayer Transfer-Matrix Finite-Lz Audit (Q=0, D=924) ===\n";
    std::cout << "  Exact Lz = inf: delta_hk = " << std::scientific << std::setprecision(6) << delta_inf << "\n";
    for (int Lz : {4, 8, 12, 16, 24, 32}) {
        int K = Lz / 2;
        const auto& AK = Mp[K];
        const auto& AKm1 = Mp[K - 1];
        double Z = 0.0;
        std::vector<double> p_diag(D, 0.0);
        for (int m = 0; m < D; ++m) {
            double s = 0.0;
            for (int x = 0; x < D; ++x) s += AK[m * D + x] * AK[m * D + x];
            p_diag[m] = s;
            Z += s;
        }
        double o_d = 0.0, o_t = 0.0;
        for (int m = 0; m < D; ++m) o_d += (p_diag[m] / Z) * (sign_fix * Ohk[m] / A);
        #pragma omp parallel for reduction(+:o_t) schedule(static)
        for (int l = 0; l < D; ++l) {
            double pl_num = 0.0;
            for (int x = 0; x < D; ++x) {
                double mta = 0.0;
                for (int m = 0; m < D; ++m) mta += Mh[m * D + l] * AK[m * D + x];
                pl_num += AKm1[l * D + x] * mta;
            }
            o_t += (pl_num / Z) * (sign_fix * Ohk[l] / A);
        }
        double del_Lz = o_d - o_t;
        double rel_err = (del_Lz - delta_inf) / delta_inf;
        std::cout << "  Lz=" << std::setw(2) << Lz << " (mirror sep " << std::setw(2) << K
                  << "): delta_hk = " << std::scientific << std::setprecision(6) << del_Lz
                  << " | rel diff vs inf = " << std::showpos << std::setprecision(3) << rel_err << std::noshowpos << "\n";
    }
    std::cout << "\n" << std::flush;
}

// ============================================================================
// Parts 2, 3, 4: Monte Carlo Twin-Boundary Audit (Strict Q=0 & Full-Q Post-Sel)
// ============================================================================
struct StackedIce {
    int Lx, Ly, Lz, N, E;
    std::vector<int> stack;
    std::vector<std::pair<int, int>> edges;
    std::vector<std::array<int, 4>> nbr_v, nbr_e, nbr_sign;
    std::vector<int> vert_e;
    std::vector<uint8_t> is_z0_vert; // marks vertical bonds on cut z=0 for exact delta_Q check

    int vid(int z, int isT, int y, int x) const {
        x = (x % Lx + Lx) % Lx; y = (y % Ly + Ly) % Ly; z = (z % Lz + Lz) % Lz;
        return ((z * 2 + isT) * Ly + y) * Lx + x;
    }

    StackedIce(int lx, int ly, int lz, const std::vector<int>& st)
        : Lx(lx), Ly(ly), Lz(lz), N(2 * lx * ly * lz), stack(st) {
        vert_e.resize(lx * ly * lz);
        for (int z = 0; z < Lz; ++z)
            for (int y = 0; y < Ly; ++y)
                for (int x = 0; x < Lx; ++x) {
                    int b = vid(z, 0, y, x);
                    if (stack[z] == 0) {
                        edges.push_back({b, vid(z, 1, y, x)});
                        edges.push_back({b, vid(z, 1, y, x - 1)});
                        edges.push_back({b, vid(z, 1, y - 1, x)});
                    } else {
                        edges.push_back({b, vid(z, 1, y, x)});
                        edges.push_back({b, vid(z, 1, y, x + 1)});
                        edges.push_back({b, vid(z, 1, y + 1, x)});
                    }
                    int eid_v = static_cast<int>(edges.size());
                    edges.push_back({vid(z, 1, y, x), vid(z + 1, 0, y, x)});
                    vert_e[(z * Ly + y) * Lx + x] = eid_v;
                }
        E = static_cast<int>(edges.size());
        is_z0_vert.assign(E, 0);
        for (int i = 0; i < Lx * Ly; ++i) is_z0_vert[vert_e[i]] = 1;

        nbr_v.assign(N, {-1,-1,-1,-1}); nbr_e.assign(N, {-1,-1,-1,-1}); nbr_sign.assign(N, {0,0,0,0});
        std::vector<int> deg(N, 0);
        for (int ei = 0; ei < E; ++ei) {
            auto [u, v] = edges[ei];
            nbr_v[u][deg[u]] = v; nbr_e[u][deg[u]] = ei; nbr_sign[u][deg[u]] = +1; deg[u]++;
            nbr_v[v][deg[v]] = u; nbr_e[v][deg[v]] = ei; nbr_sign[v][deg[v]] = -1; deg[v]++;
        }
    }
};

// Constructive exact Q=0 initial 2-in/2-out ice configuration (valid for any even Lx and any stack):
//   Set vertical spin sigma(x,y) = +1 (dir=0) for even x, -1 (dir=1) for odd x;
//   Set e0(z,y,x) to match sigma(x,y) -> 1-in/1-out at every B and T vertex;
//   Set e1 = 0 (B->T) and e2 = 1 (T->B) -> additional 1-in/1-out at every B and T vertex!
static std::vector<uint8_t> init_zero_flux_ice(const StackedIce& g) {
    assert(g.Lx % 2 == 0);
    std::vector<uint8_t> dir(g.E, 0);
    for (int z = 0; z < g.Lz; ++z) {
        for (int y = 0; y < g.Ly; ++y) {
            for (int x = 0; x < g.Lx; ++x) {
                int cell = (z * g.Ly + y) * g.Lx + x;
                uint8_t s = static_cast<uint8_t>(x & 1); // 0 => +1 (up), 1 => -1 (down)
                dir[4 * cell + 0] = s; // e0 matches vertical bond
                dir[4 * cell + 1] = 0; // e1: B -> T
                dir[4 * cell + 2] = 1; // e2: T -> B
                dir[4 * cell + 3] = s; // vertical bond
            }
        }
    }
    // Verify exact 2-in/2-out at every vertex and Q = 0 on every cut
    for (int v = 0; v < g.N; ++v) {
        int out_cnt = 0;
        for (int k = 0; k < 4; ++k) {
            int ei = g.nbr_e[v][k];
            bool out = (g.nbr_sign[v][k] > 0) ? (dir[ei] == 0) : (dir[ei] == 1);
            if (out) out_cnt++;
        }
        assert(out_cnt == 2);
    }
    int A = g.Lx * g.Ly;
    for (int z = 0; z < g.Lz; ++z) {
        int Q = 0;
        for (int i = 0; i < A; ++i) Q += (dir[g.vert_e[z * A + i]] == 0) ? +1 : -1;
        assert(Q == 0);
    }
    return dir;
}

// Barkema-Newman loop update; if restrict_q0 == true, rejects loops with delta_Q != 0
// (exact detailed balance inside the Q=0 sector!). Returns true if accepted.
static inline bool barkema_newman_loop(const StackedIce& g, std::vector<uint8_t>& dir,
                                       std::vector<int>& vis, std::vector<int>& pv, std::vector<int>& pe,
                                       Rng& rng, bool restrict_q0) {
    pv.clear(); pe.clear();
    int cur = static_cast<int>(rng.next() % static_cast<u64>(g.N));
    while (true) {
        if (vis[cur] != -1) {
            size_t start = static_cast<size_t>(vis[cur]);
            bool accept = true;
            if (restrict_q0) {
                int dQ = 0;
                for (size_t i = start; i < pe.size(); ++i) {
                    int ei = pe[i];
                    if (g.is_z0_vert[ei]) dQ += (dir[ei] == 0) ? -2 : +2;
                }
                if (dQ != 0) accept = false;
            }
            if (accept) {
                for (size_t i = start; i < pe.size(); ++i) dir[pe[i]] ^= 1;
            }
            for (int v : pv) vis[v] = -1;
            return accept;
        }
        vis[cur] = static_cast<int>(pv.size());
        pv.push_back(cur);
        int oe[2], ov[2], c = 0;
        for (int k = 0; k < 4; ++k) {
            int ei = g.nbr_e[cur][k];
            bool out = (g.nbr_sign[cur][k] > 0) ? (dir[ei] == 0) : (dir[ei] == 1);
            if (out) { oe[c] = ei; ov[c] = g.nbr_v[cur][k]; c++; }
        }
        int p = static_cast<int>(rng.next() & 1ULL);
        pe.push_back(oe[p]); cur = ov[p];
    }
}

static inline double eval_motif_cut(const StackedIce& g, const std::vector<uint8_t>& dir,
                                    int z, const SymMotif& m, std::vector<int8_t>& sp) {
    const int Lx = g.Lx, Ly = g.Ly, A = Lx * Ly;
    const int base = z * A;
    for (int i = 0; i < A; ++i) sp[i] = (dir[g.vert_e[base + i]] == 0) ? +1 : -1;
    auto cidx = [Lx, Ly](int x, int y) {
        x %= Lx; if (x < 0) x += Lx;
        y %= Ly; if (y < 0) y += Ly;
        return y * Lx + x;
    };
    int sum = 0;
    const size_t no = m.orb_p.size();
    for (int y = 0; y < Ly; ++y) {
        for (int x = 0; x < Lx; ++x) {
            for (size_t oi = 0; oi < no; ++oi) {
                const auto& ap = m.orb_p[oi];
                const auto& am = m.orb_m[oi];
                int vp = sp[cidx(x + ap[0].first, y + ap[0].second)] *
                         sp[cidx(x + ap[1].first, y + ap[1].second)] *
                         sp[cidx(x + ap[2].first, y + ap[2].second)] *
                         sp[cidx(x + ap[3].first, y + ap[3].second)];
                int vm = sp[cidx(x + am[0].first, y + am[0].second)] *
                         sp[cidx(x + am[1].first, y + am[1].second)] *
                         sp[cidx(x + am[2].first, y + am[2].second)] *
                         sp[cidx(x + am[3].first, y + am[3].second)];
                sum += (vp - vm);
            }
        }
    }
    return sum * m.scale;
}

struct SizeResult {
    int L, Lz, N;
    double del, se_del;
    double chi, se_chi;
    double blk, se_blk;
    double rr1_rep, rr1_jk, se_rr1;
    double rr2_rep, rr2_jk, se_rr2;
    double tau_int;
    double acc_rate;
};

static SizeResult run_mc_point(int L, int Lz, const SymMotif& hk,
                               double lam1, double lam2,
                               int n_replicas, int warmup_loops, int samples, int loops_per_sample,
                               u64 seed_salt, bool restrict_q0, bool postselect_q0 = false) {
    std::vector<int> st(Lz, 0);
    for (int z = Lz / 2; z < Lz; ++z) st[z] = 1;
    StackedIce g(L, L, Lz, st);
    const int A = L * L;

    const int zm1 = Lz / 2 - 1, zl1 = Lz / 2 - 2, zr1 = Lz / 2;
    const int zm2 = Lz - 1,     zl2 = Lz - 2,     zr2 = 0;
    const int zb1 = Lz / 4,     zb2 = (3 * Lz) / 4;

    std::vector<double> del_v(n_replicas), chi_v(n_replicas), blk_v(n_replicas);
    std::vector<double> err1_n(n_replicas), err1_d(n_replicas);
    std::vector<double> err2_n(n_replicas), err2_d(n_replicas);
    std::vector<double> rr1_rep_v(n_replicas), rr2_rep_v(n_replicas);
    std::vector<double> tau_v(n_replicas, 0.0), acc_v(n_replicas, 0.0);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int rep = 0; rep < n_replicas; ++rep) {
        auto dir = init_zero_flux_ice(g);
        std::vector<int> vis(g.N, -1), pv, pe;
        std::vector<int8_t> sp(A);
        Rng rng(seed_salt ^ (static_cast<u64>(L) << 32) ^ (static_cast<u64>(Lz) << 20)
                ^ (static_cast<u64>(rep + 1) * 0x9e3779b97f4a7c15ULL));
        for (int i = 0; i < warmup_loops; ++i) barkema_newman_loop(g, dir, vis, pv, pe, rng, restrict_q0);

        double s_dm = 0, s_tr = 0, s_bk = 0, s_h2 = 0;
        double s_rr1_n = 0, s_rr1_d = 0;
        double s_rr2_n = 0, s_rr2_d = 0;
        u64 n_acc = 0, n_tot = 0, n_kept = 0;

        std::vector<double> ts;
        if (rep < 8 && !postselect_q0) ts.reserve(samples);

        for (int sm = 0; sm < samples; ++sm) {
            for (int l = 0; l < loops_per_sample; ++l) {
                n_tot++;
                if (barkema_newman_loop(g, dir, vis, pv, pe, rng, restrict_q0)) n_acc++;
            }

            if (restrict_q0 || postselect_q0) {
                int Q = 0;
                for (int i = 0; i < A; ++i) Q += (dir[g.vert_e[i]] == 0) ? +1 : -1;
                if (restrict_q0) {
                    assert(Q == 0);
                } else if (Q != 0) {
                    continue;
                }
            }
            n_kept++;

            double hm1 = eval_motif_cut(g, dir, zm1, hk, sp);
            double hl1 = eval_motif_cut(g, dir, zl1, hk, sp);
            double hr1 = eval_motif_cut(g, dir, zr1, hk, sp);

            double hm2 = -eval_motif_cut(g, dir, zm2, hk, sp);
            double hl2 = -eval_motif_cut(g, dir, zl2, hk, sp);
            double hr2 = -eval_motif_cut(g, dir, zr2, hk, sp);

            s_dm += (hm1 + hm2) / A;
            s_h2 += (hm1 * hm1 + hm2 * hm2) / A;
            s_tr += 0.5 * (hl1 + hr1 + hl2 + hr2) / A;

            s_rr1_n += std::exp(0.5 * lam1 * (hl1 + hr1)) + std::exp(0.5 * lam1 * (hl2 + hr2));
            s_rr1_d += std::exp(lam1 * hm1) + std::exp(lam1 * hm2);

            s_rr2_n += std::exp(0.5 * lam2 * (hl1 + hr1)) + std::exp(0.5 * lam2 * (hl2 + hr2));
            s_rr2_d += std::exp(lam2 * hm1) + std::exp(lam2 * hm2);

            double b1 = eval_motif_cut(g, dir, zb1, hk, sp);
            double b2 = -eval_motif_cut(g, dir, zb2, hk, sp);
            s_bk += 0.5 * (b1 + b2) / A;

            if (rep < 8 && !postselect_q0)
                ts.push_back(0.5 * ((hm1 - 0.5 * (hl1 + hr1)) + (hm2 - 0.5 * (hl2 + hr2))) / A);
        }

        double nd = 2.0 * static_cast<double>(n_kept);
        double m_dm = s_dm / nd;
        double m_tr = s_tr / nd;
        del_v[rep] = m_dm - m_tr;
        chi_v[rep] = s_h2 / nd - A * m_dm * m_dm;
        blk_v[rep] = s_bk / static_cast<double>(n_kept);
        err1_n[rep] = s_rr1_n / nd;
        err1_d[rep] = s_rr1_d / nd;
        err2_n[rep] = s_rr2_n / nd;
        err2_d[rep] = s_rr2_d / nd;
        acc_v[rep] = static_cast<double>(n_acc) / static_cast<double>(n_tot);

        rr1_rep_v[rep] = 0.25 * (std::log(err1_n[rep]) - std::log(err1_d[rep])) / A;
        rr2_rep_v[rep] = 0.25 * (std::log(err2_n[rep]) - std::log(err2_d[rep])) / A;

        if (rep < 8 && !postselect_q0) {
            double mu = 0.0;
            for (double x : ts) mu += x;
            mu /= ts.size();
            double c0 = 0.0;
            for (double x : ts) c0 += (x - mu) * (x - mu);
            c0 /= ts.size();
            double tau = 0.5;
            for (int lag = 1; lag <= 50; ++lag) {
                double cl = 0.0;
                for (size_t i = 0; i + lag < ts.size(); ++i) cl += (ts[i] - mu) * (ts[i + lag] - mu);
                cl /= (ts.size() - lag);
                double rho_l = cl / c0;
                if (rho_l <= 0.0) break;
                tau += rho_l;
            }
            tau_v[rep] = tau;
        }
    }

    auto stat = [](const std::vector<double>& v) {
        double m = 0; for (double x : v) m += x; m /= v.size();
        double s2 = 0; for (double x : v) s2 += (x - m) * (x - m);
        return std::pair{m, std::sqrt(s2 / (v.size() * (v.size() - 1)))};
    };

    auto jk_rr = [&](const std::vector<double>& en, const std::vector<double>& ed) {
        int R = static_cast<int>(en.size());
        double sn = 0, sd = 0;
        for (int i = 0; i < R; ++i) { sn += en[i]; sd += ed[i]; }
        double full = 0.25 * (std::log(sn / R) - std::log(sd / R)) / A;
        std::vector<double> loo(R);
        double mean_loo = 0.0;
        for (int i = 0; i < R; ++i) {
            double n_i = (sn - en[i]) / (R - 1);
            double d_i = (sd - ed[i]) / (R - 1);
            loo[i] = 0.25 * (std::log(n_i) - std::log(d_i)) / A;
            mean_loo += loo[i];
        }
        mean_loo /= R;
        double var_jk = 0.0;
        for (int i = 0; i < R; ++i) var_jk += (loo[i] - mean_loo) * (loo[i] - mean_loo);
        var_jk *= static_cast<double>(R - 1) / R;
        double bc = R * full - (R - 1) * mean_loo;
        return std::pair{bc, std::sqrt(var_jk)};
    };

    auto [mdel, sdel] = stat(del_v);
    auto [mchi, schi] = stat(chi_v);
    auto [mblk, sblk] = stat(blk_v);
    auto [mrr1_r, _2] = stat(rr1_rep_v);
    auto [mrr2_r, _3] = stat(rr2_rep_v);
    auto [macc, _4] = stat(acc_v);
    (void)_2; (void)_3; (void)_4;

    auto [mrr1_j, srr1_j] = jk_rr(err1_n, err1_d);
    auto [mrr2_j, srr2_j] = jk_rr(err2_n, err2_d);

    double tau_avg = 0.0;
    for (int i = 0; i < 8; ++i) tau_avg += tau_v[i] / 8.0;

    const double W0 = 1.50747;
    return SizeResult{
        L, Lz, g.N, mdel, sdel, mchi, schi, mblk, sblk,
        W0 * mrr1_r, W0 * mrr1_j, W0 * srr1_j,
        W0 * mrr2_r, W0 * mrr2_j, W0 * srr2_j,
        tau_avg, macc
    };
}

static void print_row(const SizeResult& r) {
    std::cout << "L=" << std::setw(2) << r.L << " Lz=" << std::setw(2) << r.Lz
              << " (N=" << std::setw(5) << r.N << ") | "
              << "del=" << std::scientific << std::setprecision(3) << std::showpos << r.del << std::noshowpos
              << "+/-" << std::setprecision(2) << r.se_del
              << " (" << std::fixed << std::setprecision(1) << std::setw(4) << (r.del / r.se_del) << "s)"
              << " | chi=" << std::setprecision(4) << r.chi << "+/-" << r.se_chi
              << " | blk=" << std::scientific << std::setprecision(2) << std::showpos << r.blk << std::noshowpos
              << "+/-" << r.se_blk
              << " | RR(eta1)JK=" << std::setprecision(3) << r.rr1_jk << "+/-" << std::setprecision(2) << r.se_rr1
              << " (dRep=" << std::showpos << std::setprecision(1) << (r.rr1_rep - r.rr1_jk) << std::noshowpos << ")"
              << " | RR(eta*)JK=" << std::setprecision(3) << r.rr2_jk << "+/-" << std::setprecision(2) << r.se_rr2
              << " (dRep=" << std::showpos << std::setprecision(1) << (r.rr2_rep - r.rr2_jk) << std::noshowpos << ")"
              << " | acc=" << std::fixed << std::setprecision(3) << r.acc_rate
              << " | tau=" << std::setprecision(2) << r.tau_int
              << "\n" << std::flush;
}

int main() {
    SymMotif hk({{0,0}, {0,1}, {0,2}, {1,0}});
    const double lam1 = -0.0030; // eta1 = -0.0015 (fixed from exact 4x5 TM)
    const double lam2 = -0.0096; // eta2 = -0.0048 (pre-fixed optimal tilt)

    std::cout << "OpenMP threads = " << omp_get_max_threads() << "\n\n";

    // Part 1: Exact 3x4 TM finite-Lz audit (Q=0 sector)
    run_exact_tm_lz_audit(hk);

    // Part 2: Ergodicity cross-check: strict Q=0 restricted MC vs full-Q MC post-selected on Q=0
    std::cout << "=== Part 2: Q=0 Ergodicity Cross-Check (Strict Q=0 vs Full-Q Post-Selected on Q=0, Lz=16) ===\n";
    for (int L : {6, 8, 10}) {
        int samp = 20000;
        int loops_ps = std::max(20, (L * L) / 3);
        auto r_q0 = run_mc_point(L, 16, hk, lam1, lam2, 40, 10000, samp, loops_ps, 0x1122334455667788ULL, true, false);
        auto r_ps = run_mc_point(L, 16, hk, lam1, lam2, 40, 10000, samp * 2, loops_ps, 0x8877665544332211ULL, false, true);
        double z_del = (r_q0.del - r_ps.del) / std::sqrt(r_q0.se_del * r_q0.se_del + r_ps.se_del * r_ps.se_del);
        double z_chi = (r_q0.chi - r_ps.chi) / std::sqrt(r_q0.se_chi * r_q0.se_chi + r_ps.se_chi * r_ps.se_chi);
        std::cout << "  L=" << std::setw(2) << L
                  << " | Strict Q=0: del=" << std::scientific << std::setprecision(3) << r_q0.del << "+/-" << std::setprecision(2) << r_q0.se_del
                  << ", chi=" << std::fixed << std::setprecision(4) << r_q0.chi << "+/-" << r_q0.se_chi
                  << " | Full-Q(Q=0 ps): del=" << std::scientific << std::setprecision(3) << r_ps.del << "+/-" << std::setprecision(2) << r_ps.se_del
                  << ", chi=" << std::fixed << std::setprecision(4) << r_ps.chi << "+/-" << r_ps.se_chi
                  << " | diff=" << std::showpos << std::setprecision(2) << z_del << "s (del), " << z_chi << "s (chi)" << std::noshowpos << "\n" << std::flush;
    }
    std::cout << "\n";

    // Part 3: Strict Q=0 MC Lz-convergence audit at L = 10 across ALL Lz = 8, 12, 16, 24, 32
    std::cout << "=== Part 3: Strict Q=0 MC Lz-Convergence Audit at L = 10 (40 independent replicas) ===\n";
    for (int Lz : {8, 12, 16, 24, 32}) {
        int samp = (Lz <= 16) ? 20000 : 15000;
        int loops_ps = std::max(25, (10 * 10 * Lz) / (3 * 16));
        int warmup = std::max(10000, 1000 * Lz);
        auto r = run_mc_point(10, Lz, hk, lam1, lam2, 40, warmup, samp, loops_ps, 0xCAFEBABE11223344ULL, true, false);
        print_row(r);
    }
    std::cout << "\n";

    // Part 4: Full out-of-sample strict Q=0 production audit (L = 6..24, Lz = 16, 40 replicas)
    std::cout << "=== Part 4: Fresh Independent-Seed Strict Q=0 Production Audit (Lz = 16, 40 replicas) ===\n";
    std::vector<SizeResult> prod;
    for (int L : {6, 8, 10, 12, 16, 20, 24}) {
        int samp = (L <= 12) ? 24000 : ((L <= 16) ? 16000 : 10000);
        int loops_ps = std::max(20, (L * L) / 3);
        auto r = run_mc_point(L, 16, hk, lam1, lam2, 40, 10000, samp, loops_ps, 0xDEADBEEF87654321ULL, true, false);
        print_row(r);
        prod.push_back(r);
    }

    // Statistical plateau tests for L >= 10: constant fit chi^2/dof and 1/L regression
    double sw = 0, swy = 0, swx = 0, swxx = 0, swxy = 0;
    double sw_chi = 0, swy_chi = 0, sw_blk = 0, swy_blk = 0;
    double sw_rr1 = 0, swy_rr1 = 0, sw_rr2 = 0, swy_rr2 = 0;
    int n_plat = 0;
    for (const auto& r : prod) {
        if (r.L < 10) continue;
        double w = 1.0 / (r.se_del * r.se_del);
        double x = 1.0 / r.L;
        sw += w; swy += w * r.del;
        swx += w * x; swxx += w * x * x; swxy += w * x * r.del;
        double wc = 1.0 / (r.se_chi * r.se_chi); sw_chi += wc; swy_chi += wc * r.chi;
        double wb = 1.0 / (r.se_blk * r.se_blk); sw_blk += wb; swy_blk += wb * r.blk;
        double w1 = 1.0 / (r.se_rr1 * r.se_rr1); sw_rr1 += w1; swy_rr1 += w1 * r.rr1_jk;
        double w2 = 1.0 / (r.se_rr2 * r.se_rr2); sw_rr2 += w2; swy_rr2 += w2 * r.rr2_jk;
        n_plat++;
    }
    double y_bar = swy / sw, se_bar = std::sqrt(1.0 / sw);
    double chi_bar = swy_chi / sw_chi, se_chi_bar = std::sqrt(1.0 / sw_chi);
    double blk_bar = swy_blk / sw_blk, se_blk_bar = std::sqrt(1.0 / sw_blk);
    double rr1_bar = swy_rr1 / sw_rr1, se_rr1_bar = std::sqrt(1.0 / sw_rr1);
    double rr2_bar = swy_rr2 / sw_rr2, se_rr2_bar = std::sqrt(1.0 / sw_rr2);
    double chi2 = 0.0, chi2_rr2 = 0.0;
    for (const auto& r : prod) {
        if (r.L < 10) continue;
        double d = (r.del - y_bar) / r.se_del; chi2 += d * d;
        double d2 = (r.rr2_jk - rr2_bar) / r.se_rr2; chi2_rr2 += d2 * d2;
    }
    double det = sw * swxx - swx * swx;
    double c0 = (swxx * swy - swx * swxy) / det;
    double c1 = (sw * swxy - swx * swy) / det;
    double se_c0 = std::sqrt(swxx / det);
    double se_c1 = std::sqrt(sw / det);

    std::cout << "\n=== Strict Q=0 Plateau Statistical Tests (L = 10, 12, 16, 20, 24; 5 independent runs) ===\n";
    std::cout << "  Constant plateau delta_hk = " << std::scientific << std::setprecision(4) << y_bar
              << " +/- " << se_bar << " (" << std::fixed << std::setprecision(1) << (y_bar / se_bar) << " sigma)"
              << " | chi2/dof = " << std::setprecision(2) << chi2 << "/" << (n_plat - 1) << "\n";
    std::cout << "  Pooled chi_hk = " << std::fixed << std::setprecision(4) << chi_bar << " +/- " << se_chi_bar
              << " | Pooled bulk ctrl = " << std::scientific << std::setprecision(2) << std::showpos << blk_bar << std::noshowpos
              << " +/- " << se_blk_bar << "\n";
    std::cout << "  Linear 1/L fit: delta(inf) = " << std::scientific << std::setprecision(4) << c0
              << " +/- " << se_c0 << " (" << std::fixed << std::setprecision(1) << (c0 / se_c0) << " sigma)"
              << " | slope c1 = " << std::scientific << std::setprecision(3) << c1 << " +/- " << se_c1
              << " (" << std::fixed << std::setprecision(2) << (c1 / se_c1) << " sigma from 0)\n";
    std::cout << "  Direct RR(eta1=-0.0015) plateau dW >= " << std::scientific << std::setprecision(4)
              << rr1_bar << " +/- " << se_rr1_bar << " (" << std::fixed << std::setprecision(1) << (rr1_bar / se_rr1_bar) << " sigma)\n";
    std::cout << "  Direct RR(eta*=-0.0048) plateau dW >= " << std::scientific << std::setprecision(4)
              << rr2_bar << " +/- " << se_rr2_bar << " (" << std::fixed << std::setprecision(1) << (rr2_bar / se_rr2_bar) << " sigma)"
              << " | chi2/dof = " << std::setprecision(2) << chi2_rr2 << "/" << (n_plat - 1) << "\n";
    return 0;
}
