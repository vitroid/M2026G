#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <omp.h>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

// ============================================================================
// Theorem 2B-Block: Multi-Cell Domino / Strip Conditional-Entropy Convex Dual
// on the 24-edge, 6-interior-T-site RosetteExt Bilayer Patch (400,242 states).
//
// Supports arbitrary pure-translation-tiling blocks B_0 of size m in {1, 2, 3}:
//   - m=1: single cell {(0,0)} [fwd+rev], {(0,1)} [fwd]
//   - m=2: 2-cell horizontal dominoes {(0,0),(1,0)} [fwd+rev], {(-1,1),(0,1)} [fwd]
//   - m=3: 3-cell horizontal strip {(-1,0),(0,0),(1,0)} [fwd+rev]
// Averaging over all m tiling phases + D3 rotations + convex blend weights
// yields a 100% rigorous upper bound on 2 ln W_Ih (and 2 ln W_Ic) for EVERY
// arbitrary sigma_bot on the infinite 2D bilayer torus!
// ============================================================================

struct LBFGS {
    int m, n;
    vector<vector<double>> s_hist, y_hist;
    vector<double> rho_hist;

    LBFGS(int dim, int mem = 25) : m(mem), n(dim) {}

    template <typename Func>
    double minimize(vector<double>& x, Func&& fg, int max_iter = 300, double gtol = 1e-10) {
        if (n == 0) return fg(x, x);
        s_hist.clear(); y_hist.clear(); rho_hist.clear();
        vector<double> g(n), x_new(n), g_new(n), q(n), d(n);
        double f = fg(x, g);

        for (int iter = 0; iter < max_iter; ++iter) {
            double gnorm = 0.0;
            for (int i = 0; i < n; ++i) gnorm += g[i] * g[i];
            gnorm = sqrt(gnorm);
            if (gnorm < gtol) break;

            q = g;
            int k = (int)s_hist.size();
            vector<double> alpha(k);
            for (int i = k - 1; i >= 0; --i) {
                double dot = 0.0;
                for (int j = 0; j < n; ++j) dot += s_hist[i][j] * q[j];
                alpha[i] = rho_hist[i] * dot;
                for (int j = 0; j < n; ++j) q[j] -= alpha[i] * y_hist[i][j];
            }
            double gamma = 1.0;
            if (k > 0) {
                double sy = 0.0, yy = 0.0;
                for (int j = 0; j < n; ++j) {
                    sy += s_hist[k - 1][j] * y_hist[k - 1][j];
                    yy += y_hist[k - 1][j] * y_hist[k - 1][j];
                }
                if (yy > 1e-30) gamma = sy / yy;
            }
            for (int j = 0; j < n; ++j) d[j] = -gamma * q[j];
            for (int i = 0; i < k; ++i) {
                double dot = 0.0;
                for (int j = 0; j < n; ++j) dot += y_hist[i][j] * d[j];
                double beta = rho_hist[i] * dot;
                for (int j = 0; j < n; ++j) d[j] += s_hist[i][j] * (alpha[i] - beta);
            }

            double dg = 0.0;
            for (int j = 0; j < n; ++j) dg += d[j] * g[j];
            if (dg >= 0.0) {
                s_hist.clear(); y_hist.clear(); rho_hist.clear();
                for (int j = 0; j < n; ++j) d[j] = -g[j];
                dg = -gnorm * gnorm;
            }

            double step = 1.0, f_new = f;
            bool ok = false;
            for (int ls = 0; ls < 35; ++ls) {
                for (int j = 0; j < n; ++j) x_new[j] = x[j] + step * d[j];
                f_new = fg(x_new, g_new);
                if (isfinite(f_new) && f_new <= f + 1e-4 * step * dg) { ok = true; break; }
                step *= 0.5;
            }
            if (!ok) break;

            vector<double> s(n), y(n);
            double sy = 0.0;
            for (int j = 0; j < n; ++j) {
                s[j] = x_new[j] - x[j];
                y[j] = g_new[j] - g[j];
                sy += s[j] * y[j];
            }
            x.swap(x_new); g.swap(g_new); f = f_new;
            if (sy > 1e-24) {
                if ((int)s_hist.size() == m) {
                    s_hist.erase(s_hist.begin()); y_hist.erase(y_hist.begin()); rho_hist.erase(rho_hist.begin());
                }
                s_hist.push_back(move(s)); y_hist.push_back(move(y)); rho_hist.push_back(1.0 / sy);
            }
        }
        return f;
    }
};

struct EdgeKey {
    int x, y, k;
    bool operator==(const EdgeKey& o) const { return x == o.x && y == o.y && k == o.k; }
    bool operator<(const EdgeKey& o) const {
        if (x != o.x) return x < o.x;
        if (y != o.y) return y < o.y;
        return k < o.k;
    }
};

struct BlockSpec {
    vector<pair<int, int>> block_cells; // all on same row y0, contiguous x = x_min .. x_max (pure-translation tile!)
    bool rev;
    double wt; // sum of wt over all specs == 1.0; per-cell weight is wt / block_cells.size()!
};

struct RosetteBlockSolver {
    vector<pair<int, int>> b_cells;
    map<pair<int, int>, int> b_id;
    vector<EdgeKey> edges;
    map<EdgeKey, int> e_id;
    int nB, nE;
    vector<pair<int, int>> t_sites;
    map<pair<int, int>, int> t_id;
    vector<array<int, 3>> t_eids;

    struct SymOp { int M[2][2]; int pi[3]; int flip; vector<int> dst_eid; };
    vector<SymOp> G;
    vector<uint64_t> states, orb_rep;
    vector<int> orb_size;
    int N, nO, nG;

    RosetteBlockSolver() {
        b_cells = {{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}};
        sort(b_cells.begin(), b_cells.end());
        nB = (int)b_cells.size();
        for (int i = 0; i < nB; ++i) b_id[b_cells[i]] = i;

        for (int i = 0; i < nB; ++i)
            for (int k = 0; k < 3; ++k)
                edges.push_back({b_cells[i].first, b_cells[i].second, k});
        edges.push_back({-1, -1, 0});
        edges.push_back({ 2, -1, 1});
        edges.push_back({-1,  2, 2});
        nE = (int)edges.size();
        for (int i = 0; i < nE; ++i) e_id[edges[i]] = i;

        for (int tx = -2; tx <= 2; ++tx)
            for (int ty = -2; ty <= 2; ++ty) {
                auto i0 = e_id.find({tx, ty, 0});
                auto i1 = e_id.find({tx + 1, ty, 1});
                auto i2 = e_id.find({tx, ty + 1, 2});
                if (i0 != e_id.end() && i1 != e_id.end() && i2 != e_id.end()) {
                    t_id[{tx, ty}] = (int)t_sites.size();
                    t_sites.push_back({tx, ty});
                    t_eids.push_back({i0->second, i1->second, i2->second});
                }
            }

        // Build D3 x Z2
        const int v[3][2] = {{0, 0}, {-1, 0}, {0, -1}};
        int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        for (int p = 0; p < 6; ++p) {
            int M[2][2];
            M[0][0] = v[perms[p][0]][0] - v[perms[p][1]][0];
            M[1][0] = v[perms[p][0]][1] - v[perms[p][1]][1];
            M[0][1] = v[perms[p][0]][0] - v[perms[p][2]][0];
            M[1][1] = v[perms[p][0]][1] - v[perms[p][2]][1];
            vector<int> dst(nE);
            for (int ei = 0; ei < nE; ++ei) {
                int nx = M[0][0] * edges[ei].x + M[0][1] * edges[ei].y;
                int ny = M[1][0] * edges[ei].x + M[1][1] * edges[ei].y;
                dst[ei] = e_id.at({nx, ny, perms[p][edges[ei].k]});
            }
            for (int fl : {0, 1}) {
                SymOp op{};
                op.M[0][0] = M[0][0]; op.M[0][1] = M[0][1];
                op.M[1][0] = M[1][0]; op.M[1][1] = M[1][1];
                for (int k = 0; k < 3; ++k) op.pi[k] = perms[p][k];
                op.flip = fl; op.dst_eid = dst;
                G.push_back(move(op));
            }
        }
        nG = (int)G.size();

        // Enumerate all 400,242 valid states & 33,415 orbits ONCE!
        vector<int> inner_T, outer_T;
        for (int ti = 0; ti < (int)t_sites.size(); ++ti) {
            if (max({t_eids[ti][0], t_eids[ti][1], t_eids[ti][2]}) < 21) inner_T.push_back(ti);
            else outer_T.push_back(ti);
        }
        vector<vector<int>> t_at_b(nB);
        for (int ti : inner_T) t_at_b[max({t_eids[ti][0] / 3, t_eids[ti][1] / 3, t_eids[ti][2] / 3})].push_back(ti);
        vector<uint64_t> base;
        const int valid6[6] = {1, 2, 4, 3, 5, 6};
        auto dfs = [&](auto& self, int ci, uint64_t cur) -> void {
            if (ci == nB) { base.push_back(cur); return; }
            for (int m : valid6) {
                uint64_t nxt = cur | ((uint64_t)m << (3 * ci));
                bool ok = true;
                for (int ti : t_at_b[ci]) {
                    int s = ((nxt >> t_eids[ti][0]) & 1) + ((nxt >> t_eids[ti][1]) & 1) + ((nxt >> t_eids[ti][2]) & 1);
                    if (s == 0 || s == 3) { ok = false; break; }
                }
                if (ok) self(self, ci + 1, nxt);
            }
        };
        dfs(dfs, 0, 0ULL);
        states.reserve(base.size() * 4);
        for (uint64_t s : base) {
            for (int ex = 0; ex < 8; ++ex) {
                uint64_t ns = s | ((uint64_t)ex << 21);
                bool ok = true;
                for (int ti : outer_T) {
                    int sum = ((ns >> t_eids[ti][0]) & 1) + ((ns >> t_eids[ti][1]) & 1) + ((ns >> t_eids[ti][2]) & 1);
                    if (sum == 0 || sum == 3) { ok = false; break; }
                }
                if (ok) states.push_back(ns);
            }
        }
        N = (int)states.size();
        unordered_map<uint64_t, int> state_idx;
        state_idx.reserve(N * 2);
        for (int i = 0; i < N; ++i) state_idx[states[i]] = i;

        vector<int> orbit_of(N, -1);
        for (int i = 0; i < N; ++i) {
            if (orbit_of[i] != -1) continue;
            int oid = (int)orb_rep.size();
            orb_rep.push_back(states[i]);
            int cnt = 0;
            for (const auto& op : G) {
                uint64_t t = apply_sym(states[i], op);
                int idx = state_idx.at(t);
                if (orbit_of[idx] == -1) { orbit_of[idx] = oid; cnt++; }
            }
            orb_size.push_back(cnt);
        }
        nO = (int)orb_rep.size();
        printf("RosetteBlockSolver ready: |Omega|=%d, orbits=%d\n\n", N, nO);
    }

    int get_b_spin(uint64_t s, int bi) const {
        int m = (s >> (3 * bi)) & 7;
        return (__builtin_popcount(m) == 2) ? +1 : -1;
    }
    int get_t_spin(uint64_t s, int ti) const {
        int sum = ((s >> t_eids[ti][0]) & 1) + ((s >> t_eids[ti][1]) & 1) + ((s >> t_eids[ti][2]) & 1);
        return (sum == 2) ? +1 : -1;
    }
    uint64_t apply_sym(uint64_t s, const SymOp& op) const {
        uint64_t out = 0;
        for (int e = 0; e < nE; ++e) {
            int b = ((s >> e) & 1) ^ op.flip;
            if (b) out |= (1ULL << op.dst_eid[e]);
        }
        return out;
    }

    static int state_to_choice(int m3) {
        if (m3 == 1 || m3 == 6) return 0;
        if (m3 == 2 || m3 == 5) return 1;
        if (m3 == 4 || m3 == 3) return 2;
        return -1;
    }

    double solve(const string& tag, const vector<BlockSpec>& specs, bool polish_hard = false) {
        double t0 = omp_get_wtime();
        double inv_nG = 1.0 / nG;

        // Verify weights sum to 1
        double wsum = 0.0;
        for (const auto& sp : specs) wsum += sp.wt;
        if (fabs(wsum - 1.0) > 1e-12) { cerr << "FATAL: weights don't sum to 1\n"; exit(1); }

        struct QRef { int cid; int slot; double wt; };
        vector<vector<QRef>> orb_qrefs(nO);
        vector<int> ctx_u_offset;
        vector<int> ctx_k;
        int n_u = 0;

        for (const auto& sp : specs) {
            int m = (int)sp.block_cells.size();
            int y0 = sp.block_cells[0].second;
            int xmin = sp.block_cells[0].first, xmax = sp.block_cells[0].first;
            vector<int> bis(m);
            for (int j = 0; j < m; ++j) {
                if (sp.block_cells[j].second != y0) { cerr << "FATAL: block must be on single row y0\n"; exit(1); }
                xmin = min(xmin, sp.block_cells[j].first);
                xmax = max(xmax, sp.block_cells[j].first);
                bis[j] = b_id.at(sp.block_cells[j]);
            }
            if (xmax - xmin + 1 != m) { cerr << "FATAL: block must be contiguous\n"; exit(1); }

            // Strict past edges of the entire row-block [xmin..xmax] at row y0:
            uint64_t mask_past_e = 0;
            for (int ei = 0; ei < nE; ++ei) {
                int ex = edges[ei].x, ey = edges[ei].y;
                bool is_past = sp.rev
                    ? (ey > y0 || (ey == y0 && ex > xmax))
                    : (ey < y0 || (ey == y0 && ex < xmin));
                if (is_past) mask_past_e |= (1ULL << ei);
            }

            auto make_ctx = [&](uint64_t s) -> pair<uint64_t, uint64_t> {
                uint64_t kp = s & mask_past_e;
                uint64_t kb = 0;
                for (int bi = 0; bi < nB; ++bi) if (get_b_spin(s, bi) > 0) kb |= (1ULL << bi);
                uint64_t kpf = (~kp) & mask_past_e;
                uint64_t kbf = (~kb) & ((1ULL << nB) - 1ULL);
                if (make_pair(kbf, kpf) < make_pair(kb, kp)) return {kbf, kpf};
                return {kb, kp};
            };
            auto get_joint_choice = [&](uint64_t s) -> int {
                int code = 0;
                for (int j = 0; j < m; ++j) code = code * 3 + state_to_choice((s >> (3 * bis[j])) & 7);
                return code; // in 0 .. 3^m - 1 (invariant under arrow flip!)
            };

            int max_ch = 1;
            for (int j = 0; j < m; ++j) max_ch *= 3;

            map<pair<uint64_t, uint64_t>, int> local_ctx;
            vector<uint32_t> local_vm;
            for (int i = 0; i < N; ++i) {
                auto key = make_ctx(states[i]);
                int ch = get_joint_choice(states[i]);
                auto it = local_ctx.find(key);
                int lcid;
                if (it == local_ctx.end()) { lcid = (int)local_vm.size(); local_ctx[key] = lcid; local_vm.push_back(0); }
                else lcid = it->second;
                local_vm[lcid] |= (1U << ch);
            }

            int base_cid = (int)ctx_k.size();
            vector<vector<int>> local_slot(local_vm.size(), vector<int>(max_ch, -1));
            for (size_t l = 0; l < local_vm.size(); ++l) {
                uint32_t vm = local_vm[l];
                int k = __builtin_popcount(vm);
                ctx_k.push_back(k);
                if (k >= 2) {
                    ctx_u_offset.push_back(n_u);
                    int sl = 0;
                    for (int c = 0; c < max_ch; ++c) if ((vm >> c) & 1U) local_slot[l][c] = sl++;
                    n_u += k;
                } else ctx_u_offset.push_back(-1);
            }

            double eff_wt = (sp.wt / (double)m) * inv_nG;
            for (int o = 0; o < nO; ++o) {
                uint64_t s0 = orb_rep[o];
                for (const auto& op : G) {
                    uint64_t s = apply_sym(s0, op);
                    int lcid = local_ctx.at(make_ctx(s));
                    int gcid = base_cid + lcid;
                    if (ctx_k[gcid] >= 2) {
                        int ch = get_joint_choice(s);
                        orb_qrefs[o].push_back({gcid, local_slot[lcid][ch], eff_wt});
                    }
                }
            }
        }

        // Schur P-even potentials J1, J2, J3, K4 + pure translation shifts (1,0), (1,1), (2,0)
        struct FEntry { int feat; double coef; };
        vector<vector<FEntry>> orb_feats(nO);
        int n_theta = 0;
        const double pot_scale = 0.05;
        int feat_J1 = n_theta++, feat_J2 = n_theta++, feat_J3 = n_theta++, feat_K4 = n_theta++;

        int b1[3][2] = {{b_id[{0,0}], b_id[{1,0}]}, {b_id[{0,0}], b_id[{0,1}]}, {b_id[{0,0}], b_id[{1,-1}]}};
        int t1[3][2] = {{t_id[{-1,0}], t_id[{0,0}]}, {t_id[{0,-1}], t_id[{0,0}]}, {t_id[{-1,0}], t_id[{0,-1}]}};
        int b2[3][2] = {{b_id[{-1,0}], b_id[{0,1}]}, {b_id[{-1,1}], b_id[{1,0}]}, {b_id[{0,1}], b_id[{1,-1}]}};
        int t2[3][2] = {{t_id[{-1,-1}], t_id[{0,0}]}, {t_id[{-1,0}], t_id[{1,-1}]}, {t_id[{-1,1}], t_id[{0,-1}]}};
        int b3[3][2] = {{b_id[{-1,0}], b_id[{1,0}]}, {b_id[{0,-1}], b_id[{0,1}]}, {b_id[{-1,1}], b_id[{1,-1}]}};
        int t3[3][2] = {{t_id[{-1,-1}], t_id[{1,-1}]}, {t_id[{-1,-1}], t_id[{-1,1}]}, {t_id[{-1,1}], t_id[{1,-1}]}};
        int b4[3][4] = {
            {b_id[{0,0}], b_id[{1,0}],  b_id[{0,1}],  b_id[{1,-1}]},
            {b_id[{0,0}], b_id[{0,1}],  b_id[{1,0}],  b_id[{-1,1}]},
            {b_id[{0,0}], b_id[{1,-1}], b_id[{1,0}],  b_id[{0,-1}]}
        };
        int t4[3][4] = {
            {t_id[{-1,0}], t_id[{0,0}],  t_id[{-1,1}], t_id[{0,-1}]},
            {t_id[{0,-1}], t_id[{0,0}],  t_id[{1,-1}], t_id[{-1,0}]},
            {t_id[{-1,0}], t_id[{0,-1}], t_id[{0,0}],  t_id[{-1,-1}]}
        };

        for (int o = 0; o < nO; ++o) {
            uint64_t s0 = orb_rep[o];
            double a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0;
            for (const auto& op : G) {
                uint64_t s = apply_sym(s0, op);
                for (int d = 0; d < 3; ++d) {
                    a1 += (get_t_spin(s, t1[d][0]) * get_t_spin(s, t1[d][1])
                         - get_b_spin(s, b1[d][0]) * get_b_spin(s, b1[d][1])) * inv_nG;
                    a2 += (get_t_spin(s, t2[d][0]) * get_t_spin(s, t2[d][1])
                         - get_b_spin(s, b2[d][0]) * get_b_spin(s, b2[d][1])) * inv_nG;
                    a3 += (get_t_spin(s, t3[d][0]) * get_t_spin(s, t3[d][1])
                         - get_b_spin(s, b3[d][0]) * get_b_spin(s, b3[d][1])) * inv_nG;
                    int pt = get_t_spin(s, t4[d][0]) * get_t_spin(s, t4[d][1])
                           * get_t_spin(s, t4[d][2]) * get_t_spin(s, t4[d][3]);
                    int pb = get_b_spin(s, b4[d][0]) * get_b_spin(s, b4[d][1])
                           * get_b_spin(s, b4[d][2]) * get_b_spin(s, b4[d][3]);
                    a4 += (pt - pb) * inv_nG;
                }
            }
            if (fabs(a1) > 1e-12) orb_feats[o].push_back({feat_J1, a1 * pot_scale});
            if (fabs(a2) > 1e-12) orb_feats[o].push_back({feat_J2, a2 * pot_scale});
            if (fabs(a3) > 1e-12) orb_feats[o].push_back({feat_J3, a3 * pot_scale});
            if (fabs(a4) > 1e-12) orb_feats[o].push_back({feat_K4, a4 * pot_scale});
        }

        for (auto [tx, ty] : vector<pair<int, int>>{{1, 0}, {1, 1}, {2, 0}}) {
            vector<int> eA, eB;
            for (int ei = 0; ei < nE; ++ei) {
                auto it = e_id.find({edges[ei].x + tx, edges[ei].y + ty, edges[ei].k});
                if (it != e_id.end()) { eA.push_back(ei); eB.push_back(it->second); }
            }
            int klen = (int)eA.size();
            uint64_t full_m = (1ULL << klen) - 1ULL;
            unordered_map<uint64_t, int> f_map;
            for (int o = 0; o < nO; ++o) {
                uint64_t s0 = orb_rep[o];
                unordered_map<int, double> acc;
                for (const auto& op : G) {
                    uint64_t s = apply_sym(s0, op);
                    uint64_t a = 0, b = 0;
                    for (int j = 0; j < klen; ++j) {
                        if ((s >> eA[j]) & 1ULL) a |= (1ULL << j);
                        if ((s >> eB[j]) & 1ULL) b |= (1ULL << j);
                    }
                    uint64_t af = (~a) & full_m; if (af < a) a = af;
                    uint64_t bf = (~b) & full_m; if (bf < b) b = bf;
                    if (a == b) continue;
                    auto get_f = [&](uint64_t key) {
                        auto it = f_map.find(key);
                        if (it != f_map.end()) return it->second;
                        int id = n_theta++;
                        f_map[key] = id;
                        return id;
                    };
                    acc[get_f(a)] += inv_nG;
                    acc[get_f(b)] -= inv_nG;
                }
                for (auto& [fid, val] : acc)
                    if (fabs(val) > 1e-12) orb_feats[o].push_back({fid, val});
            }
        }

        printf("[%s] u=%d th=%d\n", tag.c_str(), n_u, n_theta);
        fflush(stdout);

        vector<double> u(n_u, 0.0), theta(n_theta, 0.0);
        theta[feat_J1] = -0.025 / pot_scale;
        vector<double> c_u(nO, 0.0), phi_th(nO, 0.0), p_orb(nO, 0.0);

        auto compute_c_u = [&](const vector<double>& uu, vector<double>& out_c) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = 0.0;
                for (const auto& qr : orb_qrefs[o]) {
                    int off = ctx_u_offset[qr.cid];
                    int k = ctx_k[qr.cid];
                    double mx = uu[off];
                    for (int j = 1; j < k; ++j) if (uu[off + j] > mx) mx = uu[off + j];
                    double se = 0.0;
                    for (int j = 0; j < k; ++j) se += exp(uu[off + j] - mx);
                    val += (mx + log(se) - uu[off + qr.slot]) * qr.wt;
                }
                out_c[o] = val;
            }
        };

        auto compute_phi = [&](const vector<double>& th, vector<double>& out_phi) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = 0.0;
                for (const auto& fe : orb_feats[o]) val += th[fe.feat] * fe.coef;
                out_phi[o] = val;
            }
        };

        auto eval_exact_cert = [&]() -> double {
            compute_c_u(u, c_u);
            compute_phi(theta, phi_th);
            double mx = -1e300;
            for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
            return mx;
        };

        auto run_theta_lbfgs = [&](double eps, int max_it) -> double {
            LBFGS opt_th(n_theta, 25);
            auto fg_th = [&](const vector<double>& th, vector<double>& grad) -> double {
                compute_phi(th, phi_th);
                double mx = -1e300;
                for (int o = 0; o < nO; ++o) {
                    double f = c_u[o] + phi_th[o];
                    if (f > mx) mx = f;
                }
                double sum_w = 0.0;
                for (int o = 0; o < nO; ++o) {
                    double wi = orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps);
                    p_orb[o] = wi;
                    sum_w += wi;
                }
                double inv_s = 1.0 / sum_w;
                fill(grad.begin(), grad.end(), 0.0);
                int nT = omp_get_max_threads();
                vector<vector<double>> lgrad(nT, vector<double>(n_theta, 0.0));
                #pragma omp parallel
                {
                    auto& lg = lgrad[omp_get_thread_num()];
                    #pragma omp for schedule(static)
                    for (int o = 0; o < nO; ++o) {
                        double p = p_orb[o] * inv_s;
                        if (p < 1e-300) continue;
                        for (const auto& fe : orb_feats[o]) lg[fe.feat] += p * fe.coef;
                    }
                }
                for (int t = 0; t < nT; ++t)
                    for (int j = 0; j < n_theta; ++j) grad[j] += lgrad[t][j];
                return mx + eps * log(sum_w);
            };
            return opt_th.minimize(theta, fg_th, max_it, 1e-10);
        };

        double best_cert = eval_exact_cert();
        vector<double> best_th = theta;
        vector<double> ba_eps = {0.1, 0.04, 0.015, 0.005, 0.002, 0.0007};
        for (double eps : ba_eps) {
            int n_alt = (eps >= 0.015) ? 5 : 6;
            for (int r = 0; r < n_alt; ++r) {
                compute_c_u(u, c_u);
                double D_cur = run_theta_lbfgs(eps, (r == 0 ? 300 : 150));
                compute_phi(theta, phi_th);
                double mx = -1e300;
                for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
                double sum_w = 0.0;
                for (int o = 0; o < nO; ++o) {
                    p_orb[o] = orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps);
                    sum_w += p_orb[o];
                }
                double inv_s = 1.0 / sum_w;
                vector<double> w_slot(n_u, 0.0);
                for (int o = 0; o < nO; ++o) {
                    double p = p_orb[o] * inv_s;
                    if (p < 1e-300) continue;
                    for (const auto& qr : orb_qrefs[o]) w_slot[ctx_u_offset[qr.cid] + qr.slot] += p * qr.wt;
                }
                double reg = 0.005 / max(1, n_u);
                vector<double> u_tgt(n_u, 0.0);
                for (size_t cid = 0; cid < ctx_k.size(); ++cid) {
                    int k = ctx_k[cid];
                    if (k < 2) continue;
                    int off = ctx_u_offset[cid];
                    double mean_l = 0.0;
                    for (int j = 0; j < k; ++j) {
                        u_tgt[off + j] = log(w_slot[off + j] + reg);
                        mean_l += u_tgt[off + j];
                    }
                    mean_l /= k;
                    for (int j = 0; j < k; ++j)
                        u_tgt[off + j] = max(-6.0, min(6.0, u_tgt[off + j] - mean_l));
                }
                vector<double> u_try(n_u);
                double step = 1.0;
                for (int ls = 0; ls < 14; ++ls) {
                    for (int j = 0; j < n_u; ++j) u_try[j] = (1.0 - step) * u[j] + step * u_tgt[j];
                    compute_c_u(u_try, c_u);
                    double mx2 = -1e300;
                    for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx2) mx2 = c_u[o] + phi_th[o];
                    double sw2 = 0.0;
                    for (int o = 0; o < nO; ++o) sw2 += orb_size[o] * exp((c_u[o] + phi_th[o] - mx2) / eps);
                    double D_try = mx2 + eps * log(sw2);
                    if (D_try < D_cur) { u.swap(u_try); break; }
                    step *= 0.5;
                }
                double cert = eval_exact_cert();
                if (cert < best_cert) { best_cert = cert; best_th = theta; }
            }
        }
        compute_c_u(u, c_u);
        for (double eps : (polish_hard ? vector<double>{0.00025, 0.00006, 0.000015, 0.000004}
                                       : vector<double>{0.00025, 0.00006, 0.000015})) {
            run_theta_lbfgs(eps, polish_hard ? 1400 : 800);
            double cert = eval_exact_cert();
            if (cert < best_cert) { best_cert = cert; best_th = theta; }
        }
        double W_ub = exp(0.5 * best_cert);
        printf("  >>> [%s] CERTIFIED W_Ic <= W_Ih <= %.8f (2lnW<=%.8f | J1=%.5f J2=%.5f J3=%.5f K4=%.5f) [%.2fs]\n\n",
               tag.c_str(), W_ub, best_cert,
               best_th[feat_J1] * pot_scale, best_th[feat_J2] * pot_scale,
               best_th[feat_J3] * pot_scale, best_th[feat_K4] * pot_scale,
               omp_get_wtime() - t0);
        fflush(stdout);
        return W_ub;
    }
};

int main() {
    RosetteBlockSolver rbs;
    // 1. Check alpha=0.82 single-cell baseline first
    rbs.solve("1cell_alpha=0.82", {
        {{{0,0}}, false, 0.41}, {{{0,0}}, true, 0.41}, {{{0,1}}, false, 0.18}
    });
    // 2. 2-cell top domino {(-1,1),(0,1)} fwd ONLY (sees ALL 6 interior T-sites!)
    rbs.solve("2cell_domino_top", {
        {{{-1,1},{0,1}}, false, 1.0}
    });
    // 3. 2-cell mid domino {(0,0),(1,0)} fwd + {(-1,0),(0,0)} rev
    rbs.solve("2cell_domino_mid_fwdrev", {
        {{{0,0},{1,0}}, false, 0.5}, {{{-1,0},{0,0}}, true, 0.5}
    });
    // 4. 3-cell mid strip {(-1,0),(0,0),(1,0)} fwd+rev
    rbs.solve("3cell_strip_mid_fwdrev", {
        {{{-1,0},{0,0},{1,0}}, false, 0.5}, {{{-1,0},{0,0},{1,0}}, true, 0.5}
    });
    // 5. Blend of 1-cell (0,0)[fwd+rev] + 2-cell top domino {(-1,1),(0,1)}[fwd]
    rbs.solve("blend_1cell(0,0)+2cell_top", {
        {{{0,0}}, false, 0.30}, {{{0,0}}, true, 0.30}, {{{-1,1},{0,1}}, false, 0.40}
    });
    // 6. Blend of 2-cell mid domino + 2-cell top domino
    rbs.solve("blend_2cell_mid+2cell_top", {
        {{{0,0},{1,0}}, false, 0.30}, {{{-1,0},{0,0}}, true, 0.30}, {{{-1,1},{0,1}}, false, 0.40}
    });
    return 0;
}
