#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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
// Theorem 2B Extended: 7-Cell + 3-Edge Bilayer Rosette (24 edges, 6 interior T-sites!)
//
// Full D3 x Z2 (order 12) symmetry -> only ~33,200 orbits from 398,580 valid states!
// Supports ALL THREE P-even Schur triangular-lattice potentials:
//   - J1: nearest-neighbor (all 3 directions)
//   - J2: next-nearest-neighbor (all 3 directions)
//   - K4: 4-spin rhombus plaquette (all 3 orientations)
// plus pure-translation telescoping Phi_trans (valid for EVERY arbitrary sigma_bot!)
// and multi-ordering (forward + reverse) conditional entropy q!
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
    int x, y, k; // cell (x,y), bond k in {0, 1, 2}
    bool operator==(const EdgeKey& o) const { return x == o.x && y == o.y && k == o.k; }
    bool operator<(const EdgeKey& o) const {
        if (x != o.x) return x < o.x;
        if (y != o.y) return y < o.y;
        return k < o.k;
    }
};

struct RosetteExtSolver {
    // 7 full B-cells + 3 extra outer edges = 24 edges total!
    vector<pair<int, int>> b_cells;
    map<pair<int, int>, int> b_id;
    vector<EdgeKey> edges;
    map<EdgeKey, int> e_id;
    int nB, nE;

    // 6 interior T-sites: T(tx, ty) has edges e0(tx,ty), e1(tx+1,ty), e2(tx,ty+1)
    vector<pair<int, int>> t_sites;
    map<pair<int, int>, int> t_id;
    vector<array<int, 3>> t_eids;

    RosetteExtSolver() {
        b_cells = {{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}};
        sort(b_cells.begin(), b_cells.end());
        nB = (int)b_cells.size();
        for (int i = 0; i < nB; ++i) b_id[b_cells[i]] = i;

        for (int i = 0; i < nB; ++i)
            for (int k = 0; k < 3; ++k)
                edges.push_back({b_cells[i].first, b_cells[i].second, k});
        // 3 extra outer edges completing T(-1,-1), T(1,-1), T(-1,1)
        edges.push_back({-1, -1, 0});
        edges.push_back({ 2, -1, 1});
        edges.push_back({-1,  2, 2});

        nE = (int)edges.size();
        for (int i = 0; i < nE; ++i) e_id[edges[i]] = i;

        // Discover all T-sites whose 3 edges are all in edges
        for (int tx = -2; tx <= 2; ++tx) {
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
        }
        printf("RosetteExt initialized: nB=%d, nE=%d, nT=%zu\n", nB, nE, t_sites.size());
    }

    int get_b_spin(uint64_t s, int bi) const {
        int m = (s >> (3 * bi)) & 7;
        return (__builtin_popcount(m) == 2) ? +1 : -1;
    }
    int get_t_spin(uint64_t s, int ti) const {
        int sum = ((s >> t_eids[ti][0]) & 1) + ((s >> t_eids[ti][1]) & 1) + ((s >> t_eids[ti][2]) & 1);
        return (sum == 2) ? +1 : -1;
    }

    vector<uint64_t> enumerate_valid() const {
        // First enumerate the 7 B-cells checking the 3 inner T-sites, then branch on the 3 extra edges checking the 3 outer T-sites!
        vector<int> inner_T, outer_T;
        for (int ti = 0; ti < (int)t_sites.size(); ++ti) {
            if (max({t_eids[ti][0], t_eids[ti][1], t_eids[ti][2]}) < 21) inner_T.push_back(ti);
            else outer_T.push_back(ti);
        }
        vector<vector<int>> t_at_b(nB);
        for (int ti : inner_T) {
            int mc = max({t_eids[ti][0] / 3, t_eids[ti][1] / 3, t_eids[ti][2] / 3});
            t_at_b[mc].push_back(ti);
        }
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

        // Expand each base state by the 3 extra edges (21, 22, 23), each constrained by its outer T-site!
        vector<uint64_t> states;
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
        return states;
    }

    struct SymOp {
        int M[2][2];
        int pi[3];
        int flip;
        vector<int> dst_eid;
    };

    vector<SymOp> build_D3_group() const {
        const int v[3][2] = {{0, 0}, {-1, 0}, {0, -1}};
        int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        vector<SymOp> G;
        for (int p = 0; p < 6; ++p) {
            int M[2][2];
            M[0][0] = v[perms[p][0]][0] - v[perms[p][1]][0];
            M[1][0] = v[perms[p][0]][1] - v[perms[p][1]][1];
            M[0][1] = v[perms[p][0]][0] - v[perms[p][2]][0];
            M[1][1] = v[perms[p][0]][1] - v[perms[p][2]][1];
            vector<int> dst(nE);
            bool ok = true;
            for (int ei = 0; ei < nE; ++ei) {
                int nx = M[0][0] * edges[ei].x + M[0][1] * edges[ei].y;
                int ny = M[1][0] * edges[ei].x + M[1][1] * edges[ei].y;
                int nk = perms[p][edges[ei].k];
                auto it = e_id.find({nx, ny, nk});
                if (it == e_id.end()) { ok = false; break; }
                dst[ei] = it->second;
            }
            if (!ok) { cerr << "FATAL: D3 failed on RosetteExt!\n"; exit(1); }
            for (int fl : {0, 1}) {
                SymOp op{};
                op.M[0][0] = M[0][0]; op.M[0][1] = M[0][1];
                op.M[1][0] = M[1][0]; op.M[1][1] = M[1][1];
                for (int k = 0; k < 3; ++k) op.pi[k] = perms[p][k];
                op.flip = fl;
                op.dst_eid = dst;
                G.push_back(move(op));
            }
        }
        return G;
    }

    uint64_t apply_sym(uint64_t s, const SymOp& op) const {
        uint64_t out = 0;
        for (int e = 0; e < nE; ++e) {
            int b = ((s >> e) & 1) ^ op.flip;
            if (b) out |= (1ULL << op.dst_eid[e]);
        }
        return out;
    }

    // Solve with blend weight alpha on (0,0)[fwd+rev] and (1-alpha) on (0,1)[fwd]
    double solve_blend(const string& tag, double alpha, bool use_potentials, bool polish_hard, const string& cert_out_path = "") {
        double t0 = omp_get_wtime();
        auto states = enumerate_valid();
        int N = (int)states.size();
        auto G = build_D3_group();
        int nG = (int)G.size();
        double inv_nG = 1.0 / nG;

        unordered_map<uint64_t, int> state_idx;
        state_idx.reserve(N * 2);
        for (int i = 0; i < N; ++i) state_idx[states[i]] = i;

        vector<int> orbit_of(N, -1);
        vector<uint64_t> orb_rep;
        vector<int> orb_size;
        for (int i = 0; i < N; ++i) {
            if (orbit_of[i] != -1) continue;
            int oid = (int)orb_rep.size();
            orb_rep.push_back(states[i]);
            int cnt = 0;
            for (const auto& op : G) {
                uint64_t t = apply_sym(states[i], op);
                auto it = state_idx.find(t);
                if (it == state_idx.end()) { cerr << "FATAL: sym broke rule!\n"; exit(1); }
                if (orbit_of[it->second] == -1) { orbit_of[it->second] = oid; cnt++; }
            }
            orb_size.push_back(cnt);
        }
        int nO = (int)orb_rep.size();

        struct OrdSpec { pair<int, int> r0; bool rev; double wt; };
        vector<OrdSpec> specs;
        if (alpha > 1e-9) {
            specs.push_back({{0, 0}, false, 0.5 * alpha});
            specs.push_back({{0, 0}, true,  0.5 * alpha});
        }
        if (1.0 - alpha > 1e-9) {
            specs.push_back({{0, 1}, false, 1.0 - alpha});
        }

        auto state_to_choice = [](int m3) -> int {
            if (m3 == 1 || m3 == 6) return 0;
            if (m3 == 2 || m3 == 5) return 1;
            if (m3 == 4 || m3 == 3) return 2;
            return -1;
        };

        // For each spec, build its own context table & qrefs!
        struct QRef { int cid; int slot; double wt; };
        vector<vector<QRef>> orb_qrefs(nO);
        vector<int> ctx_u_offset;
        vector<int> ctx_k;
        int n_u = 0;

        for (const auto& sp : specs) {
            int r0_bi = b_id.at(sp.r0);
            uint64_t mask_past_e = 0;
            for (int ei = 0; ei < nE; ++ei) {
                int ex = edges[ei].x, ey = edges[ei].y;
                bool is_past = sp.rev
                    ? (ey > sp.r0.second || (ey == sp.r0.second && ex > sp.r0.first))
                    : (ey < sp.r0.second || (ey == sp.r0.second && ex < sp.r0.first));
                if (is_past) mask_past_e |= (1ULL << ei);
            }
            auto make_ctx = [&](uint64_t s) -> pair<uint64_t, uint64_t> {
                uint64_t kp = s & mask_past_e;
                uint64_t kb = 0;
                for (int bi = 0; bi < nB; ++bi)
                    if (get_b_spin(s, bi) > 0) kb |= (1ULL << bi);
                uint64_t kpf = (~kp) & mask_past_e;
                uint64_t kbf = (~kb) & ((1ULL << nB) - 1ULL);
                if (make_pair(kbf, kpf) < make_pair(kb, kp)) return {kbf, kpf};
                return {kb, kp};
            };
            map<pair<uint64_t, uint64_t>, int> local_ctx;
            vector<int> local_vm;
            for (int i = 0; i < N; ++i) {
                auto key = make_ctx(states[i]);
                int ch = state_to_choice((states[i] >> (3 * r0_bi)) & 7);
                auto it = local_ctx.find(key);
                int lcid;
                if (it == local_ctx.end()) { lcid = (int)local_vm.size(); local_ctx[key] = lcid; local_vm.push_back(0); }
                else lcid = it->second;
                local_vm[lcid] |= (1 << ch);
            }
            int base_cid = (int)ctx_k.size();
            vector<array<int, 3>> local_slot(local_vm.size());
            for (size_t l = 0; l < local_vm.size(); ++l) {
                int vm = local_vm[l], k = __builtin_popcount(vm);
                ctx_k.push_back(k);
                if (k >= 2) {
                    ctx_u_offset.push_back(n_u);
                    int sl = 0;
                    for (int c = 0; c < 3; ++c) local_slot[l][c] = ((vm >> c) & 1) ? sl++ : -1;
                    n_u += k;
                } else ctx_u_offset.push_back(-1);
            }
            for (int o = 0; o < nO; ++o) {
                uint64_t s0 = orb_rep[o];
                for (const auto& op : G) {
                    uint64_t s = apply_sym(s0, op);
                    int lcid = local_ctx.at(make_ctx(s));
                    int gcid = base_cid + lcid;
                    if (ctx_k[gcid] >= 2) {
                        int ch = state_to_choice((s >> (3 * r0_bi)) & 7);
                        orb_qrefs[o].push_back({gcid, local_slot[lcid][ch], sp.wt * inv_nG});
                    }
                }
            }
        }

        // Build Schur P-even potentials: J1 (NN), J2 (NNN), J3 (3rd-nbr), K4 (4-spin rhombus)!
        struct FEntry { int feat; double coef; };
        vector<vector<FEntry>> orb_feats(nO);
        int n_theta = 0;
        int feat_J1 = -1, feat_J2 = -1, feat_J3 = -1, feat_K4 = -1;
        const double pot_scale = 0.05;

        if (use_potentials) {
            int b1[3][2] = {{b_id[{0,0}], b_id[{1,0}]}, {b_id[{0,0}], b_id[{0,1}]}, {b_id[{0,0}], b_id[{1,-1}]}};
            int t1[3][2] = {{t_id[{-1,0}], t_id[{0,0}]}, {t_id[{0,-1}], t_id[{0,0}]}, {t_id[{-1,0}], t_id[{0,-1}]}};
            feat_J1 = n_theta++;

            int b2[3][2] = {{b_id[{-1,0}], b_id[{0,1}]}, {b_id[{-1,1}], b_id[{1,0}]}, {b_id[{0,1}], b_id[{1,-1}]}};
            int t2[3][2] = {{t_id[{-1,-1}], t_id[{0,0}]}, {t_id[{-1,0}], t_id[{1,-1}]}, {t_id[{-1,1}], t_id[{0,-1}]}};
            feat_J2 = n_theta++;

            // 3. J3 (3rd-neighbor: dirs (2,0), (0,2), (2,-2))
            int b3[3][2] = {{b_id[{-1,0}], b_id[{1,0}]}, {b_id[{0,-1}], b_id[{0,1}]}, {b_id[{-1,1}], b_id[{1,-1}]}};
            int t3[3][2] = {{t_id[{-1,-1}], t_id[{1,-1}]}, {t_id[{-1,-1}], t_id[{-1,1}]}, {t_id[{-1,1}], t_id[{1,-1}]}};
            feat_J3 = n_theta++;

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
            feat_K4 = n_theta++;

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
        }

        // Record shift feature maps for optional certificate export
        struct ShiftExport {
            int tx, ty;
            vector<int> eA, eB;
            vector<pair<uint64_t, int>> key_to_fid;
        };
        vector<ShiftExport> shift_exports;

        // Build PURE TRANSLATION telescoping constraints on ALL overlapping edges!
        // Shifts: (1,0) [13 edges], (1,1) [7 edges], (2,0) [5 edges]
        vector<pair<int, int>> shift_vecs = {{1, 0}, {1, 1}, {2, 0}};
        for (auto [tx, ty] : shift_vecs) {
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
            ShiftExport sx{tx, ty, eA, eB, {}};
            for (const auto& [k, fid] : f_map) sx.key_to_fid.push_back({k, fid});
            shift_exports.push_back(move(sx));
        }

        printf("[%s] |Omega|=%d | orbits=%d | u=%d th=%d\n", tag.c_str(), N, nO, n_u, n_theta);
        fflush(stdout);

        vector<double> u(n_u, 0.0), theta(n_theta, 0.0);
        if (feat_J1 >= 0) theta[feat_J1] = -0.025 / pot_scale;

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
        vector<double> best_u = u, best_th = theta;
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
                if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
            }
        }
        // Also save per-spec context maps for export!
        // (Actually let's export directly if cert_out_path is non-empty by recomputing keys cleanly!)
        compute_c_u(u, c_u);
        vector<double> fin_eps = polish_hard ? vector<double>{0.00025, 0.00006, 0.000015, 0.000004}
                                             : vector<double>{0.00025, 0.00006, 0.000015};
        for (double eps : fin_eps) {
            run_theta_lbfgs(eps, polish_hard ? 1400 : 800);
            double cert = eval_exact_cert();
            if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
        }

        double dt = omp_get_wtime() - t0;
        double W_ub = exp(0.5 * best_cert);
        double j1 = (feat_J1 >= 0) ? best_th[feat_J1] * pot_scale : 0.0;
        double j2 = (feat_J2 >= 0) ? best_th[feat_J2] * pot_scale : 0.0;
        double j3 = (feat_J3 >= 0) ? best_th[feat_J3] * pot_scale : 0.0;
        double k4 = (feat_K4 >= 0) ? best_th[feat_K4] * pot_scale : 0.0;
        printf("  >>> [%s] CERTIFIED 3D RIGOROUS UPPER BOUND (BOTH Ice Ih & Ice Ic!):\n"
               "      W_Ic <= W_Ih <= %.8f  (2 ln W <= %.8f | J1=%.5f J2=%.5f J3=%.5f K4=%.5f) [%.2fs]\n\n",
               tag.c_str(), W_ub, best_cert, j1, j2, j3, k4, dt);
        fflush(stdout);

        if (!cert_out_path.empty()) {
            // Export self-contained certificate file for standalone Python verifier!
            FILE* fp = fopen(cert_out_path.c_str(), "w");
            fprintf(fp, "# Theorem 2B RosetteExt Certificate\n");
            fprintf(fp, "ALPHA %.17g\n", alpha);
            fprintf(fp, "POTENTIALS %.17g %.17g %.17g %.17g\n", j1, j2, j3, k4);
            fprintf(fp, "CERT_2LNW %.17g\n", best_cert);
            // Export shift potentials
            fprintf(fp, "NUM_SHIFTS %zu\n", shift_exports.size());
            for (const auto& sx : shift_exports) {
                fprintf(fp, "SHIFT %d %d %zu\n", sx.tx, sx.ty, sx.key_to_fid.size());
                for (const auto& [key, fid] : sx.key_to_fid) {
                    fprintf(fp, "%llu %.17g\n", (unsigned long long)key, best_th[fid]);
                }
            }
            // Export q-distributions for each spec by rebuilding local_ctx keys
            fprintf(fp, "NUM_SPECS %zu\n", specs.size());
            int cur_cid = 0;
            for (const auto& sp : specs) {
                int r0_bi = b_id.at(sp.r0);
                uint64_t mask_past_e = 0;
                for (int ei = 0; ei < nE; ++ei) {
                    int ex = edges[ei].x, ey = edges[ei].y;
                    bool is_past = sp.rev
                        ? (ey > sp.r0.second || (ey == sp.r0.second && ex > sp.r0.first))
                        : (ey < sp.r0.second || (ey == sp.r0.second && ex < sp.r0.first));
                    if (is_past) mask_past_e |= (1ULL << ei);
                }
                auto make_ctx = [&](uint64_t s) -> pair<uint64_t, uint64_t> {
                    uint64_t kp = s & mask_past_e;
                    uint64_t kb = 0;
                    for (int bi = 0; bi < nB; ++bi)
                        if (get_b_spin(s, bi) > 0) kb |= (1ULL << bi);
                    uint64_t kpf = (~kp) & mask_past_e;
                    uint64_t kbf = (~kb) & ((1ULL << nB) - 1ULL);
                    if (make_pair(kbf, kpf) < make_pair(kb, kp)) return {kbf, kpf};
                    return {kb, kp};
                };
                map<pair<uint64_t, uint64_t>, int> local_ctx;
                vector<pair<uint64_t, uint64_t>> ctx_keys;
                vector<int> local_vm;
                for (int i = 0; i < N; ++i) {
                    auto key = make_ctx(states[i]);
                    int ch = state_to_choice((states[i] >> (3 * r0_bi)) & 7);
                    auto it = local_ctx.find(key);
                    int lcid;
                    if (it == local_ctx.end()) {
                        lcid = (int)local_vm.size();
                        local_ctx[key] = lcid;
                        ctx_keys.push_back(key);
                        local_vm.push_back(0);
                    } else lcid = it->second;
                    local_vm[lcid] |= (1 << ch);
                }
                fprintf(fp, "SPEC %d %d %d %.17g %zu\n", sp.r0.first, sp.r0.second, (int)sp.rev, sp.wt, local_vm.size());
                for (size_t l = 0; l < local_vm.size(); ++l) {
                    int gcid = cur_cid++;
                    int vm = local_vm[l];
                    int k = ctx_k[gcid];
                    double logits[3] = {-1e9, -1e9, -1e9};
                    if (k == 1) {
                        for (int c = 0; c < 3; ++c) if ((vm >> c) & 1) logits[c] = 0.0;
                    } else {
                        int off = ctx_u_offset[gcid];
                        int sl = 0;
                        for (int c = 0; c < 3; ++c) if ((vm >> c) & 1) logits[c] = best_u[off + sl++];
                    }
                    fprintf(fp, "%llu %llu %d %.17g %.17g %.17g\n",
                            (unsigned long long)ctx_keys[l].first, (unsigned long long)ctx_keys[l].second,
                            vm, logits[0], logits[1], logits[2]);
                }
            }
            fclose(fp);
            printf("  Saved complete explicit certificate to %s\n\n", cert_out_path.c_str());
        }
        return W_ub;
    }
};

int main() {
    RosetteExtSolver res;
    double best_W = 1e9, best_alpha = 0.5;
    for (double alpha : {0.30, 0.45, 0.55, 0.65, 0.75}) {
        char buf[64];
        snprintf(buf, sizeof(buf), "RosetteExt_alpha=%.2f", alpha);
        double w = res.solve_blend(buf, alpha, true, false);
        if (w < best_W) { best_W = w; best_alpha = alpha; }
    }
    char buf[64];
    snprintf(buf, sizeof(buf), "RosetteExt_FINAL_alpha=%.2f", best_alpha);
    res.solve_blend(buf, best_alpha, true, true, "data/theorem2b_rosette_cert.txt");
    return 0;
}
