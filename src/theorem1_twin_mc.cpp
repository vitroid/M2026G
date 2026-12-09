// Direct Thermodynamic-Limit Evaluation of Theorem 1 (Rényi-2 / Donsker-Varadhan Bound on S_Ih - S_Ic)
//
// On Twin-Boundary Ice Ic (...AAA|BBB... with Lz = 16 bilayers: 8 A-layers, 8 B-layers):
//   - Cut z = 7  (A|B) and z = 15 (B|A): EXACT equilibrium distribution mu_diag = v_R^2  (with sign +1, -1)
//   - Cut z = 6  (A|A|B) and z = 14 (B|B|A): EXACT equilibrium distribution mu_trans = v_R (M^T v_R) / rho!
//   - Cut z = 3  (deep bulk A|A) and z = 11 (deep bulk B|B): control check (must be 0 by exact P symmetry!)
//
// Evaluates BOTH delta = <o>_diag - <o>_trans AND the full 2x2 covariance matrix Sigma of (o4_trap, o6_tri2),
// yielding the rigorous Theorem 1 lower bound:
//   ln(W_Ih / W_Ic) >= (1/8) * delta^T Sigma^{-1} delta  (and exact non-perturbative Donsker-Varadhan bound!)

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

struct StackedIce {
    int Lx, Ly, Lz, N, E;
    std::vector<int> stack;
    std::vector<std::pair<int, int>> edges;
    std::vector<std::array<int, 4>> nbr_v, nbr_e, nbr_sign;
    std::vector<int> vert_e;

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
        nbr_v.assign(N, {-1,-1,-1,-1}); nbr_e.assign(N, {-1,-1,-1,-1}); nbr_sign.assign(N, {0,0,0,0});
        std::vector<int> deg(N, 0);
        for (int ei = 0; ei < E; ++ei) {
            auto [u, v] = edges[ei];
            nbr_v[u][deg[u]] = v; nbr_e[u][deg[u]] = ei; nbr_sign[u][deg[u]] = +1; deg[u]++;
            nbr_v[v][deg[v]] = u; nbr_e[v][deg[v]] = ei; nbr_sign[v][deg[v]] = -1; deg[v]++;
        }
    }
};

static std::vector<uint8_t> init_ice_state(const StackedIce& g) {
    std::vector<uint8_t> dir(g.E, 0);
    for (int i = 0; i < g.E; i += 4) dir[i] = 1;
    return dir;
}

static void barkema_newman_loop(const StackedIce& g, std::vector<uint8_t>& dir,
                                std::vector<int>& vis, std::vector<int>& pv, std::vector<int>& pe, Rng& rng) {
    pv.clear(); pe.clear();
    int cur = static_cast<int>(rng.next() % static_cast<u64>(g.N));
    while (true) {
        if (vis[cur] != -1) {
            for (size_t i = vis[cur]; i < pe.size(); ++i) dir[pe[i]] ^= 1;
            for (int v : pv) vis[v] = -1;
            return;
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

// Compute extensive (O_trap, O_tri2) on cut z with sign sgn
static inline std::pair<double, double> eval_cut(const StackedIce& g, const std::vector<uint8_t>& dir,
                                                 int z, int sgn, std::vector<int8_t>& sp) {
    const int Lx = g.Lx, Ly = g.Ly, A = Lx * Ly;
    const int base = z * A;
    for (int i = 0; i < A; ++i) sp[i] = (dir[g.vert_e[base + i]] == 0) ? +1 : -1;
    auto cidx = [&](int x, int y) {
        if (x < 0) x += Lx; else if (x >= Lx) x -= Lx;
        if (x < 0) x += Lx; else if (x >= Lx) x -= Lx;
        if (y < 0) y += Ly; else if (y >= Ly) y -= Ly;
        if (y < 0) y += Ly; else if (y >= Ly) y -= Ly;
        return y * Lx + x;
    };
    double Ot = 0.0, O6 = 0.0;
    for (int y = 0; y < Ly; ++y) {
        for (int x = 0; x < Lx; ++x) {
            int s0 = sp[cidx(x, y)];
            int s_xm1 = sp[cidx(x - 1, y)], s_xp1 = sp[cidx(x + 1, y)];
            int s_ym1 = sp[cidx(x, y - 1)], s_yp1 = sp[cidx(x, y + 1)];
            int s_xp1_ym1 = sp[cidx(x + 1, y - 1)], s_xm1_yp1 = sp[cidx(x - 1, y + 1)];
            int tp1 = s_xm1 * s_ym1 * s_xp1 * s_xp1_ym1;
            int tm1 = s_xp1 * s_yp1 * s_xm1 * s_xm1_yp1;
            int tp2 = s_xm1 * s_ym1 * s_yp1 * s_xm1_yp1;
            int tm2 = s_xp1 * s_yp1 * s_ym1 * s_xp1_ym1;
            int tp3 = s_xp1 * s_xp1_ym1 * s_yp1 * s_xm1_yp1;
            int tm3 = s_xm1 * s_xm1_yp1 * s_ym1 * s_xp1_ym1;
            Ot += ((tp1 - tm1) + (tp2 - tm2) + (tp3 - tm3));

            int t6p = s0 * s_xm1 * sp[cidx(x - 2, y)] * s_ym1 * sp[cidx(x - 1, y - 1)] * sp[cidx(x, y - 2)];
            int t6m = s0 * s_xp1 * sp[cidx(x + 2, y)] * s_yp1 * sp[cidx(x + 1, y + 1)] * sp[cidx(x, y + 2)];
            O6 += (t6p - t6m);
        }
    }
    return {sgn * (Ot / 3.0), sgn * O6};
}

static void run_twin_theorem1(int L, int Lz, int n_replicas, int warmup_loops, int samples, int loops_per_sample) {
    std::vector<int> st(Lz, 0);
    for (int z = Lz / 2; z < Lz; ++z) st[z] = 1;
    StackedIce g(L, L, Lz, st);
    const int A = L * L;
    // Mirror cuts (mu_diag = v_R^2): z = Lz/2 - 1 (A|B, +1) and z = Lz - 1 (B|A, -1)
    // Adjacent cuts (mu_trans = v_R (M^T v_R) / rho):
    //   z = Lz/2 - 2 (A|A|B, +1), z = Lz/2 (A|B|B, -1), z = Lz - 2 (B|B|A, -1), z = 0 (B|A|A, +1) -> 4 symmetry-equivalent cuts!
    // Deep bulk cuts (mu_Ic): z = Lz/4 (+1) and z = 3*Lz/4 (-1)
    const int z_d1 = Lz / 2 - 1, z_d2 = Lz - 1;
    const int z_t[4] = {Lz / 2 - 2, Lz / 2, Lz - 2, 0};
    const int s_t[4] = {+1, -1, -1, +1};
    const int z_b1 = Lz / 4, z_b2 = (3 * Lz) / 4;

    std::vector<double> d_t(n_replicas), d_6(n_replicas);
    std::vector<double> tr_t(n_replicas), tr_6(n_replicas);
    std::vector<double> bk_t(n_replicas), bk_6(n_replicas);
    std::vector<double> c_tt(n_replicas), c_66(n_replicas), c_t6(n_replicas);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int rep = 0; rep < n_replicas; ++rep) {
        auto dir = init_ice_state(g);
        std::vector<int> vis(g.N, -1), pv, pe;
        std::vector<int8_t> sp(A);
        Rng rng(0xabcdef0123456789ULL ^ (static_cast<u64>(L) << 32) ^ (static_cast<u64>(rep + 1) * 0x9e3779b97f4a7c15ULL));

        for (int i = 0; i < warmup_loops; ++i) barkema_newman_loop(g, dir, vis, pv, pe, rng);

        double sd_t = 0, sd_6 = 0, str_t = 0, str_6 = 0, sb_t = 0, sb_6 = 0;
        double s_tt = 0, s_66 = 0, s_t6 = 0;
        for (int sm = 0; sm < samples; ++sm) {
            for (int l = 0; l < loops_per_sample; ++l) barkema_newman_loop(g, dir, vis, pv, pe, rng);

            // mu_diag cuts (2 cuts)
            for (auto [z, sgn] : {std::pair{z_d1, +1}, std::pair{z_d2, -1}}) {
                auto [Ot, O6] = eval_cut(g, dir, z, sgn, sp);
                sd_t += Ot / A; sd_6 += O6 / A;
                s_tt += (Ot * Ot) / A; s_66 += (O6 * O6) / A; s_t6 += (Ot * O6) / A;
            }
            // mu_trans cuts (4 cuts)
            for (int k = 0; k < 4; ++k) {
                auto [Ot, O6] = eval_cut(g, dir, z_t[k], s_t[k], sp);
                str_t += Ot / A; str_6 += O6 / A;
            }
            // bulk Ic cuts (2 cuts)
            for (auto [z, sgn] : {std::pair{z_b1, +1}, std::pair{z_b2, -1}}) {
                auto [Ot, O6] = eval_cut(g, dir, z, sgn, sp);
                sb_t += Ot / A; sb_6 += O6 / A;
            }
        }
        double nd = 2.0 * samples, nt = 4.0 * samples;
        d_t[rep] = sd_t / nd; d_6[rep] = sd_6 / nd;
        tr_t[rep] = str_t / nt; tr_6[rep] = str_6 / nt;
        bk_t[rep] = sb_t / nd; bk_6[rep] = sb_6 / nd;
        c_tt[rep] = s_tt / nd - A * d_t[rep] * d_t[rep];
        c_66[rep] = s_66 / nd - A * d_6[rep] * d_6[rep];
        c_t6[rep] = s_t6 / nd - A * d_t[rep] * d_6[rep];
    }

    auto stat = [](const std::vector<double>& v) {
        double m = 0; for (double x : v) m += x; m /= v.size();
        double s2 = 0; for (double x : v) s2 += (x - m) * (x - m);
        return std::pair{m, std::sqrt(s2 / (v.size() * (v.size() - 1)))};
    };

    // Per-replica difference delta = <o>_diag - <o>_trans
    std::vector<double> del_t(n_replicas), del_6(n_replicas);
    for (int r = 0; r < n_replicas; ++r) {
        del_t[r] = d_t[r] - tr_t[r];
        del_6[r] = d_6[r] - tr_6[r];
    }
    auto [mdt, sedt] = stat(del_t);
    auto [md6, sed6] = stat(del_6);
    auto [mtt, _1] = stat(c_tt);
    auto [m66, _2] = stat(c_66);
    auto [mt6, _3] = stat(c_t6);
    auto [mbt, sebt] = stat(bk_t);
    auto [mb6, seb6] = stat(bk_6);
    auto [mtr6, setr6] = stat(tr_6);
    (void)_1; (void)_2; (void)_3;

    // 2x2 Hotelling / Donsker-Varadhan lower bound (1/8) delta^T Sigma^{-1} delta on ln(W_Ih / W_Ic)
    double det = mtt * m66 - mt6 * mt6;
    double qform = (m66 * mdt * mdt - 2.0 * mt6 * mdt * md6 + mtt * md6 * md6) / det;
    double bound_ln = qform / 8.0;
    double bound_W = 1.50747 * bound_ln;
    double z_t_sig = mdt / sedt, z_6_sig = md6 / sed6;

    std::cout << "L=" << std::setw(2) << L << " (N=" << std::setw(4) << g.N << ") | "
              << "del_t=" << std::scientific << std::setprecision(3) << std::showpos << mdt << std::noshowpos << "+/-" << std::setprecision(1) << sedt << " (" << std::fixed << std::setprecision(1) << z_t_sig << "s)"
              << " | del_6=" << std::scientific << std::setprecision(3) << std::showpos << md6 << std::noshowpos << "+/-" << std::setprecision(1) << sed6 << " (" << std::fixed << std::setprecision(1) << z_6_sig << "s)"
              << " | tr_6=" << std::scientific << std::setprecision(2) << std::showpos << mtr6 << std::noshowpos
              << " | bulk_6=" << std::showpos << mb6 << std::noshowpos << "+/-" << std::setprecision(1) << seb6
              << " | Thm1 dW>=" << std::setprecision(2) << bound_W << "\n" << std::flush;
    (void)mbt; (void)sebt;
}

int main() {
    std::cout << "=== Theorem 1 Direct Evaluation on Twin-Ic (...AAA|BBB..., Lz=16): mu_diag vs mu_trans ===\n";
    std::cout << "Theorem 1: ln(W_Ih / W_Ic) >= (1/8) * delta^T * Sigma^{-1} * delta,  delta = <o>_diag - <o>_trans\n\n";
    for (int L : {6, 8, 10, 12, 16}) {
        run_twin_theorem1(L, 16, 40, 8000, 25000, std::max(20, L * L / 3));
    }
    return 0;
}
