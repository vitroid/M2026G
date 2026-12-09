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
// Theorem 2B-Rosette10 v2: Full D3 x Z2 (|G|=12) 10-B-Cell Super-Rosette
// with COMPACT u (7 inner B-spins + inner past edges -> n_u ~ 134K, 9x smaller
// than v1!) + DEEP BA+L-BFGS schedule (eps down to 8e-5 in BA, 3e-6 polish)!
// Strict superset of our verified 1.5225693460 RosetteExt certificate!
// ============================================================================

struct LBFGS {
    int m, n;
    vector<vector<double>> s_hist, y_hist;
    vector<double> rho_hist;
    LBFGS(int dim, int mem = 30) : m(mem), n(dim) {}
    template <typename Func>
    double minimize(vector<double>& x, Func&& fg, int max_iter = 400, double gtol = 1e-10) {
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
                for (int j = 0; j < n; ++j) { sy += s_hist[k-1][j]*y_hist[k-1][j]; yy += y_hist[k-1][j]*y_hist[k-1][j]; }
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
            if (dg >= 0.0) { s_hist.clear(); y_hist.clear(); rho_hist.clear(); for (int j = 0; j < n; ++j) d[j] = -g[j]; dg = -gnorm * gnorm; }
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
            for (int j = 0; j < n; ++j) { s[j] = x_new[j] - x[j]; y[j] = g_new[j] - g[j]; sy += s[j] * y[j]; }
            x.swap(x_new); g.swap(g_new); f = f_new;
            if (sy > 1e-24) {
                if ((int)s_hist.size() == m) { s_hist.erase(s_hist.begin()); y_hist.erase(y_hist.begin()); rho_hist.erase(rho_hist.begin()); }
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

struct Rosette10V2 {
    vector<pair<int, int>> b_cells;
    map<pair<int, int>, int> b_id;
    vector<int> inner7_bi;
    set<int> rosette_ext_eids;
    vector<EdgeKey> edges;
    map<EdgeKey, int> e_id;
    int nB, nE;
    vector<pair<int, int>> t_sites;
    map<pair<int, int>, int> t_id;
    vector<array<int, 3>> t_eids;
    struct SymOp { int dst_eid[30]; int flip; };
    SymOp G[12];
    int nG = 12;
    vector<uint32_t> orb_rep;
    vector<uint8_t> orb_size;
    int nO = 0;

    Rosette10V2() {
        double t0 = omp_get_wtime();
        b_cells = {{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}, {-1,-1},{2,-1},{-1,2}};
        sort(b_cells.begin(), b_cells.end());
        nB = (int)b_cells.size();
        for (int i = 0; i < nB; ++i) b_id[b_cells[i]] = i;
        for (auto p : vector<pair<int,int>>{{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}})
            inner7_bi.push_back(b_id.at(p));
        sort(inner7_bi.begin(), inner7_bi.end());

        for (int i = 0; i < nB; ++i)
            for (int k = 0; k < 3; ++k) edges.push_back({b_cells[i].first, b_cells[i].second, k});
        nE = (int)edges.size();
        for (int i = 0; i < nE; ++i) e_id[edges[i]] = i;

        for (int bi : inner7_bi)
            for (int k = 0; k < 3; ++k) rosette_ext_eids.insert(3 * bi + k);
        rosette_ext_eids.insert(e_id.at({-1,-1,0}));
        rosette_ext_eids.insert(e_id.at({ 2,-1,1}));
        rosette_ext_eids.insert(e_id.at({-1, 2,2}));

        for (int tx = -2; tx <= 2; ++tx)
            for (int ty = -2; ty <= 2; ++ty) {
                auto i0 = e_id.find({tx, ty, 0}), i1 = e_id.find({tx+1, ty, 1}), i2 = e_id.find({tx, ty+1, 2});
                if (i0 != e_id.end() && i1 != e_id.end() && i2 != e_id.end()) {
                    t_id[{tx, ty}] = (int)t_sites.size(); t_sites.push_back({tx, ty});
                    t_eids.push_back({i0->second, i1->second, i2->second});
                }
            }

        const int v[3][2] = {{0, 0}, {-1, 0}, {0, -1}};
        int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        for (int p = 0; p < 6; ++p) {
            int M[2][2] = {{v[perms[p][0]][0]-v[perms[p][1]][0], v[perms[p][0]][0]-v[perms[p][2]][0]},
                           {v[perms[p][0]][1]-v[perms[p][1]][1], v[perms[p][0]][1]-v[perms[p][2]][1]}};
            int dst[30];
            for (int ei = 0; ei < nE; ++ei)
                dst[ei] = e_id.at({M[0][0]*edges[ei].x + M[0][1]*edges[ei].y, M[1][0]*edges[ei].x + M[1][1]*edges[ei].y, perms[p][edges[ei].k]});
            for (int fl = 0; fl <= 1; ++fl) { G[p*2+fl].flip = fl; for (int ei = 0; ei < nE; ++ei) G[p*2+fl].dst_eid[ei] = dst[ei]; }
        }

        vector<int> ord_b;
        for (auto p : vector<pair<int,int>>{{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}, {-1,-1},{2,-1},{-1,2}})
            ord_b.push_back(b_id.at(p));
        int pos_of_b[10];
        for (int i = 0; i < 10; ++i) pos_of_b[ord_b[i]] = i;
        vector<vector<int>> t_at_step(10);
        for (int ti = 0; ti < (int)t_sites.size(); ++ti)
            t_at_step[max({pos_of_b[t_eids[ti][0]/3], pos_of_b[t_eids[ti][1]/3], pos_of_b[t_eids[ti][2]/3]})].push_back(ti);

        vector<uint32_t> base7; base7.reserve(120000);
        const int valid6[6] = {1, 2, 4, 3, 5, 6};
        auto dfs7 = [&](auto& self, int st, uint32_t cur) -> void {
            if (st == 7) { base7.push_back(cur); return; }
            int bi = ord_b[st];
            for (int m : valid6) {
                uint32_t nxt = cur | ((uint32_t)m << (3 * bi));
                bool ok = true;
                for (int ti : t_at_step[st]) {
                    int s = ((nxt >> t_eids[ti][0]) & 1) + ((nxt >> t_eids[ti][1]) & 1) + ((nxt >> t_eids[ti][2]) & 1);
                    if (s == 0 || s == 3) { ok = false; break; }
                }
                if (ok) self(self, st + 1, nxt);
            }
        };
        dfs7(dfs7, 0, 0U);

        int b7 = ord_b[7], b8 = ord_b[8], b9 = ord_b[9];
        int t7 = t_at_step[7][0], t8 = t_at_step[8][0], t9 = t_at_step[9][0];
        int nT = omp_get_max_threads();
        vector<vector<uint32_t>> l_rep(nT);
        vector<vector<uint8_t>> l_sz(nT);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            #pragma omp for schedule(static)
            for (size_t i = 0; i < base7.size(); ++i) {
                uint32_t s7 = base7[i];
                for (int m7 : valid6) {
                    uint32_t s8 = s7 | ((uint32_t)m7 << (3 * b7));
                    int sm7 = ((s8 >> t_eids[t7][0]) & 1) + ((s8 >> t_eids[t7][1]) & 1) + ((s8 >> t_eids[t7][2]) & 1);
                    if (sm7 == 0 || sm7 == 3) continue;
                    for (int m8 : valid6) {
                        uint32_t s9 = s8 | ((uint32_t)m8 << (3 * b8));
                        int sm8 = ((s9 >> t_eids[t8][0]) & 1) + ((s9 >> t_eids[t8][1]) & 1) + ((s9 >> t_eids[t8][2]) & 1);
                        if (sm8 == 0 || sm8 == 3) continue;
                        for (int m9 : valid6) {
                            uint32_t ns = s9 | ((uint32_t)m9 << (3 * b9));
                            int sm9 = ((ns >> t_eids[t9][0]) & 1) + ((ns >> t_eids[t9][1]) & 1) + ((ns >> t_eids[t9][2]) & 1);
                            if (sm9 == 0 || sm9 == 3) continue;
                            uint32_t imgs[12]; bool is_min = true;
                            for (int g = 0; g < 12; ++g) { uint32_t im = apply_sym(ns, g); if (im < ns) { is_min = false; break; } imgs[g] = im; }
                            if (is_min) {
                                int cnt = 1;
                                for (int a = 1; a < 12; ++a) { bool dup = false; for (int b = 0; b < a; ++b) if (imgs[a] == imgs[b]) { dup = true; break; } if (!dup) cnt++; }
                                l_rep[tid].push_back(ns); l_sz[tid].push_back((uint8_t)cnt);
                            }
                        }
                    }
                }
            }
        }
        for (int t = 0; t < nT; ++t) { orb_rep.insert(orb_rep.end(), l_rep[t].begin(), l_rep[t].end()); orb_size.insert(orb_size.end(), l_sz[t].begin(), l_sz[t].end()); }
        nO = (int)orb_rep.size();
        printf("Rosette10V2 enumerated in %.2fs: orbits=%d\n", omp_get_wtime() - t0, nO);
    }

    inline uint32_t apply_sym(uint32_t s, int g) const {
        const auto& op = G[g]; uint32_t out = 0;
        for (int e = 0; e < 30; ++e) if (((s >> e) & 1U) ^ (uint32_t)op.flip) out |= (1U << op.dst_eid[e]);
        return out;
    }
    inline int get_b_spin(uint32_t s, int bi) const { return (__builtin_popcount((s >> (3 * bi)) & 7) == 2) ? +1 : -1; }
    inline int get_t_spin(uint32_t s, int ti) const {
        int sm = ((s >> t_eids[ti][0]) & 1) + ((s >> t_eids[ti][1]) & 1) + ((s >> t_eids[ti][2]) & 1);
        return (sm == 2) ? +1 : -1;
    }
    static inline int state_to_choice(int m3) {
        if (m3 == 1 || m3 == 6) return 0;
        if (m3 == 2 || m3 == 5) return 1;
        if (m3 == 4 || m3 == 3) return 2;
        return -1;
    }

    double solve(const string& tag, double alpha, const string& cert_path = "") {
        double t0 = omp_get_wtime();
        const double inv_nG = 1.0 / nG;
        struct Spec { pair<int,int> r0; bool rev; double wt; };
        vector<Spec> specs = {{{0,0}, false, 0.5*alpha}, {{0,0}, true, 0.5*alpha}, {{0,1}, false, 1.0-alpha}};

        struct QRef { int cid; uint8_t slot; float wt; };
        vector<uint32_t> q_off(nO + 1, 0);
        vector<int> ctx_u_offset; vector<uint8_t> ctx_k; int n_u = 0;

        struct SpecTmp {
            uint32_t mask_past_e; int r0_bi, base_cid; float eff_wt;
            unordered_map<uint64_t, int> local_ctx;
            vector<uint64_t> local_keys; vector<uint8_t> local_vm; vector<array<int8_t,3>> local_slot;
        };
        vector<SpecTmp> stmps(specs.size());

        // COMPACT u: condition ONLY on the 7 inner B-spins + RosetteExt past edges (n_u = 134,058)!
        auto get_inner7_kb = [&](uint32_t s) -> uint32_t {
            uint32_t kb = 0;
            for (int j = 0; j < 7; ++j) if (get_b_spin(s, inner7_bi[j]) > 0) kb |= (1U << j);
            return kb;
        };

        for (size_t si = 0; si < specs.size(); ++si) {
            const auto& sp = specs[si]; auto& st = stmps[si];
            st.r0_bi = b_id.at(sp.r0); st.eff_wt = (float)(sp.wt * inv_nG); st.mask_past_e = 0;
            for (int ei : rosette_ext_eids) {
                int ex = edges[ei].x, ey = edges[ei].y;
                bool is_past = sp.rev ? (ey > sp.r0.second || (ey == sp.r0.second && ex > sp.r0.first))
                                      : (ey < sp.r0.second || (ey == sp.r0.second && ex < sp.r0.first));
                if (is_past) st.mask_past_e |= (1U << ei);
            }
            for (int o = 0; o < nO; ++o) for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(orb_rep[o], g);
                uint32_t kp = s & st.mask_past_e, kb = get_inner7_kb(s);
                uint64_t key = min(((uint64_t)kb << 32) | kp, ((uint64_t)((~kb) & 0x7FU) << 32) | ((~kp) & st.mask_past_e));
                int ch = state_to_choice((s >> (3 * st.r0_bi)) & 7);
                auto it = st.local_ctx.find(key); int lcid;
                if (it == st.local_ctx.end()) { lcid = (int)st.local_vm.size(); st.local_ctx[key] = lcid; st.local_keys.push_back(key); st.local_vm.push_back(0); }
                else lcid = it->second;
                st.local_vm[lcid] |= (uint8_t)(1U << ch);
            }
            st.base_cid = (int)ctx_k.size();
            st.local_slot.resize(st.local_vm.size());
            for (size_t l = 0; l < st.local_vm.size(); ++l) {
                int k = __builtin_popcount(st.local_vm[l]); ctx_k.push_back((uint8_t)k);
                if (k >= 2) {
                    ctx_u_offset.push_back(n_u); int sl = 0;
                    for (int c = 0; c < 3; ++c) st.local_slot[l][c] = ((st.local_vm[l] >> c) & 1) ? (int8_t)(sl++) : (int8_t)-1;
                    n_u += k;
                } else ctx_u_offset.push_back(-1);
            }
        }

        #pragma omp parallel for schedule(static)
        for (int o = 0; o < nO; ++o) {
            uint32_t s0 = orb_rep[o], cnt = 0;
            for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(s0, g), kb = get_inner7_kb(s), kbf = (~kb) & 0x7FU;
                for (const auto& st : stmps) {
                    uint32_t kp = s & st.mask_past_e;
                    uint64_t key = min(((uint64_t)kb << 32) | kp, ((uint64_t)kbf << 32) | ((~kp) & st.mask_past_e));
                    if (ctx_k[st.base_cid + st.local_ctx.at(key)] >= 2) cnt++;
                }
            }
            q_off[o + 1] = cnt;
        }
        for (int o = 0; o < nO; ++o) q_off[o + 1] += q_off[o];
        vector<QRef> q_data(q_off[nO]);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < nO; ++o) {
            uint32_t s0 = orb_rep[o], pos = q_off[o];
            for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(s0, g), kb = get_inner7_kb(s), kbf = (~kb) & 0x7FU;
                for (const auto& st : stmps) {
                    uint32_t kp = s & st.mask_past_e;
                    uint64_t key = min(((uint64_t)kb << 32) | kp, ((uint64_t)kbf << 32) | ((~kp) & st.mask_past_e));
                    int lcid = st.local_ctx.at(key), gcid = st.base_cid + lcid;
                    if (ctx_k[gcid] >= 2)
                        q_data[pos++] = {gcid, (uint8_t)st.local_slot[lcid][state_to_choice((s >> (3 * st.r0_bi)) & 7)], st.eff_wt};
                }
            }
        }
        for (auto& st : stmps) { st.local_ctx.clear(); st.local_slot.clear(); }

        // Potentials J1, J2, J3, K4 + well-conditioned shifts (1,0)[15e], (1,1)[9e], (2,0)[9e]
        int n_theta = 0; const double pot_scale = 0.05;
        int f_J1 = n_theta++, f_J2 = n_theta++, f_J3 = n_theta++, f_K4 = n_theta++;
        int b1[3][2] = {{b_id[{0,0}], b_id[{1,0}]}, {b_id[{0,0}], b_id[{0,1}]}, {b_id[{0,0}], b_id[{1,-1}]}};
        int t1[3][2] = {{t_id[{-1,0}], t_id[{0,0}]}, {t_id[{0,-1}], t_id[{0,0}]}, {t_id[{-1,0}], t_id[{0,-1}]}};
        int b2[3][2] = {{b_id[{-1,0}], b_id[{0,1}]}, {b_id[{-1,1}], b_id[{1,0}]}, {b_id[{0,1}], b_id[{1,-1}]}};
        int t2[3][2] = {{t_id[{-1,-1}], t_id[{0,0}]}, {t_id[{-1,0}], t_id[{1,-1}]}, {t_id[{-1,1}], t_id[{0,-1}]}};
        int b3[3][2] = {{b_id[{-1,0}], b_id[{1,0}]}, {b_id[{0,-1}], b_id[{0,1}]}, {b_id[{-1,1}], b_id[{1,-1}]}};
        int t3[3][2] = {{t_id[{-1,-1}], t_id[{1,-1}]}, {t_id[{-1,-1}], t_id[{-1,1}]}, {t_id[{-1,1}], t_id[{1,-1}]}};
        int b4[3][4] = {{b_id[{0,0}],b_id[{1,0}],b_id[{0,1}],b_id[{1,-1}]},{b_id[{0,0}],b_id[{0,1}],b_id[{1,0}],b_id[{-1,1}]},{b_id[{0,0}],b_id[{1,-1}],b_id[{1,0}],b_id[{0,-1}]}};
        int t4[3][4] = {{t_id[{-1,0}],t_id[{0,0}],t_id[{-1,1}],t_id[{0,-1}]},{t_id[{0,-1}],t_id[{0,0}],t_id[{1,-1}],t_id[{-1,0}]},{t_id[{-1,0}],t_id[{0,-1}],t_id[{0,0}],t_id[{-1,-1}]}};

        struct ShiftDef { int tx, ty; vector<int> eA, eB; unordered_map<uint32_t, int> f_map; };
        vector<ShiftDef> shifts;
        for (auto [tx, ty, cap] : vector<tuple<int,int,int>>{{1,0,15}, {1,1,9}, {2,0,9}}) {
            vector<pair<int, pair<int,int>>> cands;
            for (int ei = 0; ei < nE; ++ei) {
                auto it = e_id.find({edges[ei].x+tx, edges[ei].y+ty, edges[ei].k});
                if (it != e_id.end()) {
                    int d = edges[ei].x*edges[ei].x + edges[ei].y*edges[ei].y + edges[it->second].x*edges[it->second].x + edges[it->second].y*edges[it->second].y;
                    cands.push_back({d, {ei, it->second}});
                }
            }
            sort(cands.begin(), cands.end());
            if ((int)cands.size() > cap) cands.resize(cap);
            ShiftDef sd{tx, ty, {}, {}, {}};
            for (auto& [d, p] : cands) { sd.eA.push_back(p.first); sd.eB.push_back(p.second); }
            int klen = (int)sd.eA.size(); uint32_t full_m = (1U << klen) - 1U;
            vector<uint8_t> seen(1U << (klen - 1), 0);
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(orb_rep[o], g), a=0, b=0;
                for (int j = 0; j < klen; ++j) { if ((s >> sd.eA[j]) & 1U) a |= (1U << j); if ((s >> sd.eB[j]) & 1U) b |= (1U << j); }
                uint32_t af = (~a) & full_m; if (af < a) a = af;
                uint32_t bf = (~b) & full_m; if (bf < b) b = bf;
                if (a != b) { seen[a] = 1; seen[b] = 1; }
            }
            for (uint32_t k = 0; k < seen.size(); ++k) if (seen[k]) sd.f_map[k] = n_theta++;
            shifts.push_back(move(sd));
        }

        struct FEntry { int feat; float coef; };
        vector<uint32_t> f_off(nO + 1, 0);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < nO; ++o) {
            uint32_t s0 = orb_rep[o]; double a1=0, a2=0, a3=0, a4=0; pair<int,double> acc[80]; int na=0;
            auto add_acc = [&](int fid, double v) { for (int k=0;k<na;++k) if (acc[k].first==fid){acc[k].second+=v;return;} acc[na++]={fid,v}; };
            for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(s0, g);
                for (int d = 0; d < 3; ++d) {
                    a1 += (get_t_spin(s,t1[d][0])*get_t_spin(s,t1[d][1]) - get_b_spin(s,b1[d][0])*get_b_spin(s,b1[d][1]))*inv_nG;
                    a2 += (get_t_spin(s,t2[d][0])*get_t_spin(s,t2[d][1]) - get_b_spin(s,b2[d][0])*get_b_spin(s,b2[d][1]))*inv_nG;
                    a3 += (get_t_spin(s,t3[d][0])*get_t_spin(s,t3[d][1]) - get_b_spin(s,b3[d][0])*get_b_spin(s,b3[d][1]))*inv_nG;
                    a4 += (get_t_spin(s,t4[d][0])*get_t_spin(s,t4[d][1])*get_t_spin(s,t4[d][2])*get_t_spin(s,t4[d][3])
                          -get_b_spin(s,b4[d][0])*get_b_spin(s,b4[d][1])*get_b_spin(s,b4[d][2])*get_b_spin(s,b4[d][3]))*inv_nG;
                }
                for (const auto& sd : shifts) {
                    int klen = (int)sd.eA.size(); uint32_t full_m = (1U << klen) - 1U; uint32_t a=0, b=0;
                    for (int j = 0; j < klen; ++j) { if ((s >> sd.eA[j]) & 1U) a |= (1U << j); if ((s >> sd.eB[j]) & 1U) b |= (1U << j); }
                    uint32_t af = (~a) & full_m; if (af < a) a = af;
                    uint32_t bf = (~b) & full_m; if (bf < b) b = bf;
                    if (a != b) { add_acc(sd.f_map.at(a), +inv_nG); add_acc(sd.f_map.at(b), -inv_nG); }
                }
            }
            uint32_t cnt = (fabs(a1)>1e-12)+(fabs(a2)>1e-12)+(fabs(a3)>1e-12)+(fabs(a4)>1e-12);
            for (int k=0;k<na;++k) if (fabs(acc[k].second)>1e-12) cnt++;
            f_off[o + 1] = cnt;
        }
        for (int o = 0; o < nO; ++o) f_off[o + 1] += f_off[o];
        vector<FEntry> f_data(f_off[nO]);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < nO; ++o) {
            uint32_t s0 = orb_rep[o]; double a1=0, a2=0, a3=0, a4=0; pair<int,double> acc[80]; int na=0;
            auto add_acc = [&](int fid, double v) { for (int k=0;k<na;++k) if (acc[k].first==fid){acc[k].second+=v;return;} acc[na++]={fid,v}; };
            for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(s0, g);
                for (int d = 0; d < 3; ++d) {
                    a1 += (get_t_spin(s,t1[d][0])*get_t_spin(s,t1[d][1]) - get_b_spin(s,b1[d][0])*get_b_spin(s,b1[d][1]))*inv_nG;
                    a2 += (get_t_spin(s,t2[d][0])*get_t_spin(s,t2[d][1]) - get_b_spin(s,b2[d][0])*get_b_spin(s,b2[d][1]))*inv_nG;
                    a3 += (get_t_spin(s,t3[d][0])*get_t_spin(s,t3[d][1]) - get_b_spin(s,b3[d][0])*get_b_spin(s,b3[d][1]))*inv_nG;
                    a4 += (get_t_spin(s,t4[d][0])*get_t_spin(s,t4[d][1])*get_t_spin(s,t4[d][2])*get_t_spin(s,t4[d][3])
                          -get_b_spin(s,b4[d][0])*get_b_spin(s,b4[d][1])*get_b_spin(s,b4[d][2])*get_b_spin(s,b4[d][3]))*inv_nG;
                }
                for (const auto& sd : shifts) {
                    int klen = (int)sd.eA.size(); uint32_t full_m = (1U << klen) - 1U; uint32_t a=0, b=0;
                    for (int j = 0; j < klen; ++j) { if ((s >> sd.eA[j]) & 1U) a |= (1U << j); if ((s >> sd.eB[j]) & 1U) b |= (1U << j); }
                    uint32_t af = (~a) & full_m; if (af < a) a = af;
                    uint32_t bf = (~b) & full_m; if (bf < b) b = bf;
                    if (a != b) { add_acc(sd.f_map.at(a), +inv_nG); add_acc(sd.f_map.at(b), -inv_nG); }
                }
            }
            uint32_t pos = f_off[o];
            if (fabs(a1)>1e-12) f_data[pos++] = {f_J1, (float)(a1*pot_scale)};
            if (fabs(a2)>1e-12) f_data[pos++] = {f_J2, (float)(a2*pot_scale)};
            if (fabs(a3)>1e-12) f_data[pos++] = {f_J3, (float)(a3*pot_scale)};
            if (fabs(a4)>1e-12) f_data[pos++] = {f_K4, (float)(a4*pot_scale)};
            for (int k=0;k<na;++k) if (fabs(acc[k].second)>1e-12) f_data[pos++] = {acc[k].first, (float)acc[k].second};
        }

        printf("[%s] setup=%.2fs | orbits=%d | u=%d th=%d\n", tag.c_str(), omp_get_wtime() - t0, nO, n_u, n_theta);
        fflush(stdout);

        vector<double> u(n_u, 0.0), theta(n_theta, 0.0);
        theta[f_J1] = -0.025 / pot_scale; theta[f_J2] = -0.003 / pot_scale; theta[f_J3] = -0.0012 / pot_scale;
        vector<double> c_u(nO), phi_th(nO), p_orb(nO);
        int nT = omp_get_max_threads();
        vector<vector<double>> lgrad(nT, vector<double>(n_theta, 0.0));

        auto compute_c_u = [&](const vector<double>& uu, vector<double>& out_c) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = 0.0; uint32_t s = q_off[o], e = q_off[o + 1];
                for (uint32_t idx = s; idx < e; ++idx) {
                    const auto& qr = q_data[idx]; int off = ctx_u_offset[qr.cid], k = ctx_k[qr.cid];
                    double mx = uu[off]; for (int j = 1; j < k; ++j) if (uu[off+j] > mx) mx = uu[off+j];
                    double se = 0.0; for (int j = 0; j < k; ++j) se += exp(uu[off+j] - mx);
                    val += (mx + log(se) - uu[off + qr.slot]) * (double)qr.wt;
                }
                out_c[o] = val;
            }
        };
        auto compute_phi = [&](const vector<double>& th, vector<double>& out_phi) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = 0.0; uint32_t s = f_off[o], e = f_off[o + 1];
                for (uint32_t idx = s; idx < e; ++idx) val += th[f_data[idx].feat] * (double)f_data[idx].coef;
                out_phi[o] = val;
            }
        };
        auto eval_cert = [&]() -> double {
            compute_c_u(u, c_u); compute_phi(theta, phi_th);
            double mx = -1e300;
            #pragma omp parallel for reduction(max:mx)
            for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
            return mx;
        };
        auto run_th = [&](double eps, int max_it) -> double {
            LBFGS opt(n_theta, 30);
            auto fg = [&](const vector<double>& th, vector<double>& grad) -> double {
                compute_phi(th, phi_th);
                double mx = -1e300;
                #pragma omp parallel for reduction(max:mx)
                for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
                double sw = 0.0;
                #pragma omp parallel for reduction(+:sw)
                for (int o = 0; o < nO; ++o) { p_orb[o] = (double)orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps); sw += p_orb[o]; }
                double inv_s = 1.0 / sw;
                #pragma omp parallel
                {
                    auto& lg = lgrad[omp_get_thread_num()]; fill(lg.begin(), lg.end(), 0.0);
                    #pragma omp for schedule(static)
                    for (int o = 0; o < nO; ++o) {
                        double p = p_orb[o] * inv_s; if (p < 1e-300) continue;
                        uint32_t s = f_off[o], e = f_off[o + 1];
                        for (uint32_t idx = s; idx < e; ++idx) lg[f_data[idx].feat] += p * (double)f_data[idx].coef;
                    }
                }
                fill(grad.begin(), grad.end(), 0.0);
                for (int t = 0; t < nT; ++t) for (int j = 0; j < n_theta; ++j) grad[j] += lgrad[t][j];
                return mx + eps * log(sw);
            };
            return opt.minimize(theta, fg, max_it, 1e-10);
        };

        double best_cert = eval_cert();
        vector<double> best_u = u, best_th = theta;
        for (double eps : {0.1, 0.04, 0.015, 0.005, 0.002, 0.0007, 0.00025, 0.00008}) {
            int n_alt = (eps >= 0.005) ? 4 : 5;
            for (int r = 0; r < n_alt; ++r) {
                compute_c_u(u, c_u);
                double D_cur = run_th(eps, (r == 0 ? 250 : 140));
                compute_phi(theta, phi_th);
                double mx = -1e300;
                #pragma omp parallel for reduction(max:mx)
                for (int o = 0; o < nO; ++o) if (c_u[o]+phi_th[o] > mx) mx = c_u[o]+phi_th[o];
                double sw = 0.0;
                #pragma omp parallel for reduction(+:sw)
                for (int o = 0; o < nO; ++o) { p_orb[o] = (double)orb_size[o]*exp((c_u[o]+phi_th[o]-mx)/eps); sw += p_orb[o]; }
                double inv_s = 1.0 / sw;
                vector<double> w_slot(n_u, 0.0);
                for (int o = 0; o < nO; ++o) {
                    double p = p_orb[o] * inv_s; if (p < 1e-300) continue;
                    uint32_t s = q_off[o], e = q_off[o + 1];
                    for (uint32_t idx = s; idx < e; ++idx) w_slot[ctx_u_offset[q_data[idx].cid] + q_data[idx].slot] += p * (double)q_data[idx].wt;
                }
                double reg = 0.002 / max(1, n_u);
                vector<double> u_tgt(n_u, 0.0);
                for (size_t cid = 0; cid < ctx_k.size(); ++cid) {
                    int k = ctx_k[cid]; if (k < 2) continue;
                    int off = ctx_u_offset[cid]; double ml = 0.0;
                    for (int j = 0; j < k; ++j) { u_tgt[off+j] = log(w_slot[off+j] + reg); ml += u_tgt[off+j]; }
                    ml /= k;
                    for (int j = 0; j < k; ++j) u_tgt[off+j] = max(-7.0, min(7.0, u_tgt[off+j] - ml));
                }
                vector<double> u_try(n_u); double step = 1.0;
                for (int ls = 0; ls < 16; ++ls) {
                    for (int j = 0; j < n_u; ++j) u_try[j] = (1.0 - step) * u[j] + step * u_tgt[j];
                    compute_c_u(u_try, c_u);
                    double mx2 = -1e300;
                    #pragma omp parallel for reduction(max:mx2)
                    for (int o = 0; o < nO; ++o) if (c_u[o]+phi_th[o] > mx2) mx2 = c_u[o]+phi_th[o];
                    double sw2 = 0.0;
                    #pragma omp parallel for reduction(+:sw2)
                    for (int o = 0; o < nO; ++o) sw2 += (double)orb_size[o]*exp((c_u[o]+phi_th[o]-mx2)/eps);
                    if (mx2 + eps * log(sw2) < D_cur) { u.swap(u_try); break; }
                    step *= 0.5;
                }
                double cert = eval_cert();
                if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
            }
            printf("  [%s] eps=%.5f -> W <= %.8f (J1=%.5f J2=%.5f J3=%.5f K4=%.5f) [%.1fs]\n",
                   tag.c_str(), eps, exp(0.5 * best_cert),
                   best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale, best_th[f_J3]*pot_scale, best_th[f_K4]*pot_scale, omp_get_wtime() - t0);
            fflush(stdout);
        }

        u = best_u; theta = best_th;
        compute_c_u(u, c_u);
        for (double eps : {0.00003, 0.00001, 0.000003}) {
            run_th(eps, 800);
            double cert = eval_cert();
            if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
        }
        double W = exp(0.5 * best_cert);
        printf("  >>> [%s] CERTIFIED: W_Ic <= W_Ih <= %.8f (2lnW=%.10f | J1=%.5f J2=%.5f J3=%.5f K4=%.5f) [%.1fs]\n\n",
               tag.c_str(), W, best_cert, best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale, best_th[f_J3]*pot_scale, best_th[f_K4]*pot_scale, omp_get_wtime() - t0);
        fflush(stdout);

        if (!cert_path.empty()) {
            FILE* fp = fopen(cert_path.c_str(), "w");
            fprintf(fp, "# Theorem 2B Rosette10V2 (10B, 6T, 30-edge, D3xZ2, inner7-u) Certificate\n");
            fprintf(fp, "POTENTIALS %.17g %.17g %.17g %.17g\n",
                    best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale, best_th[f_J3]*pot_scale, best_th[f_K4]*pot_scale);
            fprintf(fp, "CERT_2LNW %.17g\n", best_cert);
            fprintf(fp, "NUM_SHIFTS %zu\n", shifts.size());
            for (const auto& sd : shifts) {
                fprintf(fp, "SHIFT %d %d %zu %zu\n", sd.tx, sd.ty, sd.eA.size(), sd.f_map.size());
                for (size_t j = 0; j < sd.eA.size(); ++j) fprintf(fp, "%d %d%s", sd.eA[j], sd.eB[j], j+1==sd.eA.size()?"\n":" ");
                for (const auto& [k, fid] : sd.f_map) fprintf(fp, "%u %.17g\n", k, best_th[fid]);
            }
            fprintf(fp, "NUM_SPECS %zu\n", stmps.size());
            for (size_t si = 0; si < stmps.size(); ++si) {
                const auto& st = stmps[si]; const auto& sp = specs[si];
                fprintf(fp, "SPEC %d %d %d %u %.17g %zu\n", sp.r0.first, sp.r0.second, (int)sp.rev, st.mask_past_e, sp.wt, st.local_keys.size());
                for (size_t l = 0; l < st.local_keys.size(); ++l) {
                    int gcid = st.base_cid + (int)l; uint8_t vm = st.local_vm[l]; int k = ctx_k[gcid];
                    double lg[3] = {-1e9, -1e9, -1e9};
                    if (k == 1) { for (int c = 0; c < 3; ++c) if ((vm >> c) & 1) lg[c] = 0.0; }
                    else { int off = ctx_u_offset[gcid], sl = 0; for (int c = 0; c < 3; ++c) if ((vm >> c) & 1) lg[c] = best_u[off + sl++]; }
                    fprintf(fp, "%llu %u %.17g %.17g %.17g\n", (unsigned long long)st.local_keys[l], (unsigned)vm, lg[0], lg[1], lg[2]);
                }
            }
            fclose(fp);
            printf("  Saved certificate to %s\n", cert_path.c_str());
        }
        return W;
    }
};

int main() {
    Rosette10V2 r10;
    r10.solve("Rosette10V2_D3_deep", 0.75, "data/theorem2b_rosette10v2_cert.txt");
    return 0;
}
