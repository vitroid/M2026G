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
// Theorem 2B-T7: Full D3 x Z2 (|G|=12) T-Centered Patch (6B + 6 stubs = 24E, 7T!)
// Exact dual of RosetteExt with 7 interior T-sites (full centered hexagon on sigma_top)!
// |Omega| = 400,242 valid states -> 33,415 D3 x Z2 orbits (~25s!)
// ============================================================================

struct LBFGS {
    int m, n;
    vector<vector<double>> s_hist, y_hist;
    vector<double> rho_hist;

    LBFGS(int dim, int mem = 25) : m(mem), n(dim) {}

    template <typename Func>
    double minimize(vector<double>& x, Func&& fg, int max_iter = 250, double gtol = 1e-9) {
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
            for (int ls = 0; ls < 30; ++ls) {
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

struct T7Solver {
    vector<pair<int, int>> b_cells;
    map<pair<int, int>, int> b_id;
    vector<EdgeKey> edges;
    map<EdgeKey, int> e_id;
    int nB, nE;

    vector<pair<int, int>> t_sites;
    map<pair<int, int>, int> t_id;
    vector<array<int, 3>> t_eids;

    struct SymOp { int dst_eid[24]; int flip; };
    SymOp G[12];
    int nG = 12;

    vector<uint32_t> orb_rep;
    vector<int> orb_size;
    int nO = 0;

    T7Solver() {
        b_cells = {{-1,1}, {0,0}, {0,1}, {1,-1}, {1,0}, {1,1}};
        sort(b_cells.begin(), b_cells.end());
        nB = (int)b_cells.size();
        for (int i = 0; i < nB; ++i) b_id[b_cells[i]] = i;

        set<EdgeKey> eset;
        for (auto [bx, by] : b_cells)
            for (int k = 0; k < 3; ++k) {
                edges.push_back({bx, by, k});
                eset.insert({bx, by, k});
            }
        vector<pair<int, int>> T7 = {{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}};
        for (auto [tx, ty] : T7) {
            for (EdgeKey ek : vector<EdgeKey>{{tx,ty,0},{tx+1,ty,1},{tx,ty+1,2}})
                if (!eset.count(ek)) { edges.push_back(ek); eset.insert(ek); }
        }
        nE = (int)edges.size();
        for (int i = 0; i < nE; ++i) e_id[edges[i]] = i;

        for (auto [tx, ty] : T7) {
            t_id[{tx, ty}] = (int)t_sites.size();
            t_sites.push_back({tx, ty});
            t_eids.push_back({e_id.at({tx,ty,0}), e_id.at({tx+1,ty,1}), e_id.at({tx,ty+1,2})});
        }
        printf("T7_6B initialized: nB=%d, nE=%d, nT=%zu\n", nB, nE, t_sites.size());

        // D3 x Z2 centered at T(0,0)
        const int w[3][2] = {{0,0}, {1,0}, {0,1}};
        int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        for (int p = 0; p < 6; ++p) {
            int dst[24];
            for (int ei = 0; ei < nE; ++ei) {
                int x = edges[ei].x, y = edges[ei].y, k = edges[ei].k;
                int nx = w[perms[p][0]][0] + x * (w[perms[p][1]][0] - w[perms[p][0]][0]) + y * (w[perms[p][2]][0] - w[perms[p][0]][0]);
                int ny = w[perms[p][0]][1] + x * (w[perms[p][1]][1] - w[perms[p][0]][1]) + y * (w[perms[p][2]][1] - w[perms[p][0]][1]);
                dst[ei] = e_id.at({nx, ny, perms[p][k]});
            }
            for (int fl = 0; fl <= 1; ++fl) {
                int idx = p * 2 + fl;
                G[idx].flip = fl;
                for (int ei = 0; ei < nE; ++ei) G[idx].dst_eid[ei] = dst[ei];
            }
        }

        // Enumerate all 6 full B-cells + 6 outer stubs with 7 T-site checks
        vector<int> inner_T, outer_T;
        for (int ti = 0; ti < (int)t_sites.size(); ++ti) {
            if (max({t_eids[ti][0], t_eids[ti][1], t_eids[ti][2]}) < 18) inner_T.push_back(ti);
            else outer_T.push_back(ti);
        }
        vector<vector<int>> t_at_b(6);
        for (int ti : inner_T) t_at_b[max({t_eids[ti][0], t_eids[ti][1], t_eids[ti][2]}) / 3].push_back(ti);

        const int valid6[6] = {1, 2, 4, 3, 5, 6};
        vector<uint32_t> base6;
        auto dfs = [&](auto& self, int ci, uint32_t cur) -> void {
            if (ci == 6) { base6.push_back(cur); return; }
            for (int m : valid6) {
                uint32_t nxt = cur | ((uint32_t)m << (3 * ci));
                bool ok = true;
                for (int ti : t_at_b[ci]) {
                    int s = ((nxt >> t_eids[ti][0]) & 1) + ((nxt >> t_eids[ti][1]) & 1) + ((nxt >> t_eids[ti][2]) & 1);
                    if (s == 0 || s == 3) { ok = false; break; }
                }
                if (ok) self(self, ci + 1, nxt);
            }
        };
        dfs(dfs, 0, 0U);

        // Expand 6 outer stubs (each belongs to one of the 6 outer T-sites!)
        size_t n_valid = 0;
        for (uint32_t s6 : base6) {
            for (uint32_t ex = 0; ex < 64; ++ex) {
                uint32_t ns = s6 | (ex << 18);
                bool ok = true;
                for (int ti : outer_T) {
                    int sm = ((ns >> t_eids[ti][0]) & 1) + ((ns >> t_eids[ti][1]) & 1) + ((ns >> t_eids[ti][2]) & 1);
                    if (sm == 0 || sm == 3) { ok = false; break; }
                }
                if (!ok) continue;
                n_valid++;
                uint32_t imgs[12];
                bool is_min = true;
                for (int g = 0; g < 12; ++g) {
                    uint32_t im = apply_sym(ns, g);
                    if (im < ns) { is_min = false; break; }
                    imgs[g] = im;
                }
                if (is_min) {
                    int cnt = 1;
                    for (int a = 1; a < 12; ++a) {
                        bool dup = false;
                        for (int b = 0; b < a; ++b) if (imgs[a] == imgs[b]) { dup = true; break; }
                        if (!dup) cnt++;
                    }
                    orb_rep.push_back(ns);
                    orb_size.push_back(cnt);
                }
            }
        }
        nO = (int)orb_rep.size();
        printf("T7_6B enumerated: |Omega|=%zu | orbits=%d (verify=%d)\n\n",
               n_valid, nO, accumulate(orb_size.begin(), orb_size.end(), 0));
    }

    inline uint32_t apply_sym(uint32_t s, int g) const {
        const auto& op = G[g];
        uint32_t out = 0;
        for (int e = 0; e < 24; ++e) {
            uint32_t b = ((s >> e) & 1U) ^ (uint32_t)op.flip;
            if (b) out |= (1U << op.dst_eid[e]);
        }
        return out;
    }

    inline int get_b_spin(uint32_t s, int bi) const {
        int m = (s >> (3 * bi)) & 7;
        return (__builtin_popcount(m) == 2) ? +1 : -1;
    }
    inline int get_t_spin(uint32_t s, int ti) const {
        int sum = ((s >> t_eids[ti][0]) & 1) + ((s >> t_eids[ti][1]) & 1) + ((s >> t_eids[ti][2]) & 1);
        return (sum == 2) ? +1 : -1;
    }
    static inline int state_to_choice(int m3) {
        if (m3 == 1 || m3 == 6) return 0;
        if (m3 == 2 || m3 == 5) return 1;
        if (m3 == 4 || m3 == 3) return 2;
        return -1;
    }

    struct Spec { pair<int, int> r0; bool rev; double wt; };

    double solve(const string& tag, const vector<Spec>& specs) {
        double t0 = omp_get_wtime();
        const double inv_nG = 1.0 / nG;

        struct QRef { int cid; uint8_t slot; double wt; };
        vector<vector<QRef>> orb_qrefs(nO);
        vector<int> ctx_u_offset;
        vector<uint8_t> ctx_k;
        int n_u = 0;

        for (const auto& sp : specs) {
            int r0_bi = b_id.at(sp.r0);
            uint32_t mask_past_e = 0;
            for (int ei = 0; ei < nE; ++ei) {
                int ex = edges[ei].x, ey = edges[ei].y;
                bool is_past = sp.rev
                    ? (ey > sp.r0.second || (ey == sp.r0.second && ex > sp.r0.first))
                    : (ey < sp.r0.second || (ey == sp.r0.second && ex < sp.r0.first));
                if (is_past) mask_past_e |= (1U << ei);
            }
            auto make_key = [&](uint32_t s) -> uint64_t {
                uint32_t kp = s & mask_past_e;
                uint32_t kb = 0;
                for (int bi = 0; bi < nB; ++bi) if (get_b_spin(s, bi) > 0) kb |= (1U << bi);
                uint32_t kpf = (~kp) & mask_past_e;
                uint32_t kbf = (~kb) & ((1U << nB) - 1U);
                return min(((uint64_t)kb << 32) | kp, ((uint64_t)kbf << 32) | kpf);
            };
            unordered_map<uint64_t, int> local_ctx;
            vector<uint8_t> local_vm;
            for (int o = 0; o < nO; ++o) {
                uint32_t s0 = orb_rep[o];
                for (int g = 0; g < nG; ++g) {
                    uint32_t s = apply_sym(s0, g);
                    uint64_t key = make_key(s);
                    int ch = state_to_choice((s >> (3 * r0_bi)) & 7);
                    auto it = local_ctx.find(key);
                    int lcid;
                    if (it == local_ctx.end()) { lcid = (int)local_vm.size(); local_ctx[key] = lcid; local_vm.push_back(0); }
                    else lcid = it->second;
                    local_vm[lcid] |= (uint8_t)(1U << ch);
                }
            }
            int base_cid = (int)ctx_k.size();
            vector<array<int8_t, 3>> local_slot(local_vm.size());
            for (size_t l = 0; l < local_vm.size(); ++l) {
                uint8_t vm = local_vm[l];
                int k = __builtin_popcount(vm);
                ctx_k.push_back((uint8_t)k);
                if (k >= 2) {
                    ctx_u_offset.push_back(n_u);
                    int sl = 0;
                    for (int c = 0; c < 3; ++c) local_slot[l][c] = ((vm >> c) & 1) ? (int8_t)(sl++) : (int8_t)-1;
                    n_u += k;
                } else ctx_u_offset.push_back(-1);
            }
            for (int o = 0; o < nO; ++o) {
                uint32_t s0 = orb_rep[o];
                for (int g = 0; g < nG; ++g) {
                    uint32_t s = apply_sym(s0, g);
                    int lcid = local_ctx.at(make_key(s));
                    int gcid = base_cid + lcid;
                    if (ctx_k[gcid] >= 2) {
                        int ch = state_to_choice((s >> (3 * r0_bi)) & 7);
                        orb_qrefs[o].push_back({gcid, (uint8_t)local_slot[lcid][ch], sp.wt * inv_nG});
                    }
                }
            }
        }

        // Potentials J1, J2, J3, K4 + pure-translation shifts (1,0), (1,1), (2,0)
        int n_theta = 0;
        const double pot_scale = 0.05;
        int f_J1 = n_theta++, f_J2 = n_theta++, f_J3 = n_theta++, f_K4 = n_theta++;

        int b1[3][2] = {{b_id[{0,0}], b_id[{1,0}]}, {b_id[{0,0}], b_id[{0,1}]}, {b_id[{1,0}], b_id[{0,1}]}};
        int t1[3][2] = {{t_id[{0,0}], t_id[{1,0}]}, {t_id[{0,0}], t_id[{0,1}]}, {t_id[{0,0}], t_id[{1,-1}]}};
        int b2[3][2] = {{b_id[{0,0}], b_id[{1,1}]}, {b_id[{-1,1}], b_id[{1,0}]}, {b_id[{0,1}], b_id[{1,-1}]}};
        int t2[3][2] = {{t_id[{-1,0}], t_id[{0,1}]}, {t_id[{-1,1}], t_id[{1,0}]}, {t_id[{0,1}], t_id[{1,-1}]}};
        int b3[3][2] = {{b_id[{-1,1}], b_id[{1,1}]}, {b_id[{1,-1}], b_id[{1,1}]}, {b_id[{-1,1}], b_id[{1,-1}]}};
        int t3[3][2] = {{t_id[{-1,0}], t_id[{1,0}]}, {t_id[{0,-1}], t_id[{0,1}]}, {t_id[{-1,1}], t_id[{1,-1}]}};
        int b4[3][4] = {
            {b_id[{0,0}], b_id[{1,0}], b_id[{0,1}], b_id[{1,1}]},
            {b_id[{0,0}], b_id[{0,1}], b_id[{1,0}], b_id[{-1,1}]},
            {b_id[{0,0}], b_id[{1,0}], b_id[{0,1}], b_id[{1,-1}]}
        };
        int t4[3][4] = {
            {t_id[{-1,0}], t_id[{0,0}], t_id[{-1,1}], t_id[{0,1}]},
            {t_id[{0,0}],  t_id[{0,1}], t_id[{1,0}],  t_id[{-1,1}]},
            {t_id[{0,0}],  t_id[{1,0}], t_id[{0,1}],  t_id[{1,-1}]}
        };

        struct ShiftDef { int tx, ty; vector<int> eA, eB; unordered_map<uint32_t, int> f_map; };
        vector<ShiftDef> shifts;
        for (auto [tx, ty] : vector<pair<int, int>>{{1, 0}, {1, 1}, {2, 0}}) {
            ShiftDef sd{tx, ty, {}, {}, {}};
            for (int ei = 0; ei < nE; ++ei) {
                auto it = e_id.find({edges[ei].x + tx, edges[ei].y + ty, edges[ei].k});
                if (it != e_id.end()) { sd.eA.push_back(ei); sd.eB.push_back(it->second); }
            }
            int klen = (int)sd.eA.size();
            uint32_t full_m = (1U << klen) - 1U;
            for (int o = 0; o < nO; ++o) {
                uint32_t s0 = orb_rep[o];
                for (int g = 0; g < nG; ++g) {
                    uint32_t s = apply_sym(s0, g);
                    uint32_t a = 0, b = 0;
                    for (int j = 0; j < klen; ++j) {
                        if ((s >> sd.eA[j]) & 1U) a |= (1U << j);
                        if ((s >> sd.eB[j]) & 1U) b |= (1U << j);
                    }
                    uint32_t af = (~a) & full_m; if (af < a) a = af;
                    uint32_t bf = (~b) & full_m; if (bf < b) b = bf;
                    if (a == b) continue;
                    if (!sd.f_map.count(a)) sd.f_map[a] = n_theta++;
                    if (!sd.f_map.count(b)) sd.f_map[b] = n_theta++;
                }
            }
            shifts.push_back(move(sd));
        }

        vector<vector<pair<int, double>>> orb_feats(nO);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < nO; ++o) {
            uint32_t s0 = orb_rep[o];
            double a1 = 0, a2 = 0, a3 = 0, a4 = 0;
            map<int, double> acc;
            for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(s0, g);
                for (int d = 0; d < 3; ++d) {
                    a1 += (get_t_spin(s, t1[d][0]) * get_t_spin(s, t1[d][1]) - get_b_spin(s, b1[d][0]) * get_b_spin(s, b1[d][1])) * inv_nG;
                    a2 += (get_t_spin(s, t2[d][0]) * get_t_spin(s, t2[d][1]) - get_b_spin(s, b2[d][0]) * get_b_spin(s, b2[d][1])) * inv_nG;
                    a3 += (get_t_spin(s, t3[d][0]) * get_t_spin(s, t3[d][1]) - get_b_spin(s, b3[d][0]) * get_b_spin(s, b3[d][1])) * inv_nG;
                    int pt = get_t_spin(s, t4[d][0]) * get_t_spin(s, t4[d][1]) * get_t_spin(s, t4[d][2]) * get_t_spin(s, t4[d][3]);
                    int pb = get_b_spin(s, b4[d][0]) * get_b_spin(s, b4[d][1]) * get_b_spin(s, b4[d][2]) * get_b_spin(s, b4[d][3]);
                    a4 += (pt - pb) * inv_nG;
                }
                for (const auto& sd : shifts) {
                    int klen = (int)sd.eA.size();
                    uint32_t full_m = (1U << klen) - 1U;
                    uint32_t a = 0, b = 0;
                    for (int j = 0; j < klen; ++j) {
                        if ((s >> sd.eA[j]) & 1U) a |= (1U << j);
                        if ((s >> sd.eB[j]) & 1U) b |= (1U << j);
                    }
                    uint32_t af = (~a) & full_m; if (af < a) a = af;
                    uint32_t bf = (~b) & full_m; if (bf < b) b = bf;
                    if (a == b) continue;
                    acc[sd.f_map.at(a)] += inv_nG;
                    acc[sd.f_map.at(b)] -= inv_nG;
                }
            }
            if (fabs(a1) > 1e-12) orb_feats[o].push_back({f_J1, a1 * pot_scale});
            if (fabs(a2) > 1e-12) orb_feats[o].push_back({f_J2, a2 * pot_scale});
            if (fabs(a3) > 1e-12) orb_feats[o].push_back({f_J3, a3 * pot_scale});
            if (fabs(a4) > 1e-12) orb_feats[o].push_back({f_K4, a4 * pot_scale});
            for (auto& [k, v] : acc) if (fabs(v) > 1e-12) orb_feats[o].push_back({k, v});
        }
        printf("[%s] setup=%.2fs | u=%d th=%d\n", tag.c_str(), omp_get_wtime() - t0, n_u, n_theta);

        vector<double> u(n_u, 0.0), theta(n_theta, 0.0);
        theta[f_J1] = -0.024 / pot_scale;
        vector<double> c_u(nO, 0.0), phi_th(nO, 0.0), p_orb(nO, 0.0);

        auto compute_c_u = [&](const vector<double>& uu, vector<double>& out_c) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = 0.0;
                for (const auto& qr : orb_qrefs[o]) {
                    int off = ctx_u_offset[qr.cid], k = ctx_k[qr.cid];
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
                for (const auto& [fi, cf] : orb_feats[o]) val += th[fi] * cf;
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

        int nT = omp_get_max_threads();
        vector<vector<double>> lgrad(nT, vector<double>(n_theta, 0.0));
        auto run_theta_lbfgs = [&](double eps, int max_it) -> double {
            LBFGS opt_th(n_theta, 25);
            auto fg_th = [&](const vector<double>& th, vector<double>& grad) -> double {
                compute_phi(th, phi_th);
                double mx = -1e300;
                #pragma omp parallel for reduction(max:mx)
                for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
                double sum_w = 0.0;
                #pragma omp parallel for reduction(+:sum_w)
                for (int o = 0; o < nO; ++o) {
                    double wi = orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps);
                    p_orb[o] = wi; sum_w += wi;
                }
                double inv_s = 1.0 / sum_w;
                #pragma omp parallel
                {
                    auto& lg = lgrad[omp_get_thread_num()];
                    fill(lg.begin(), lg.end(), 0.0);
                    #pragma omp for schedule(static)
                    for (int o = 0; o < nO; ++o) {
                        double p = p_orb[o] * inv_s;
                        if (p < 1e-300) continue;
                        for (const auto& [fi, cf] : orb_feats[o]) lg[fi] += p * cf;
                    }
                }
                fill(grad.begin(), grad.end(), 0.0);
                for (int t = 0; t < nT; ++t) for (int j = 0; j < n_theta; ++j) grad[j] += lgrad[t][j];
                return mx + eps * log(sum_w);
            };
            return opt_th.minimize(theta, fg_th, max_it, 1e-9);
        };

        double best_cert = eval_exact_cert();
        vector<double> best_u = u, best_th = theta;
        for (double eps : {0.1, 0.04, 0.015, 0.005, 0.002, 0.0008}) {
            for (int r = 0; r < 5; ++r) {
                compute_c_u(u, c_u);
                double D_cur = run_theta_lbfgs(eps, (r == 0 ? 180 : 100));
                compute_phi(theta, phi_th);
                double mx = -1e300;
                for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
                double sum_w = 0.0;
                for (int o = 0; o < nO; ++o) { p_orb[o] = orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps); sum_w += p_orb[o]; }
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
                    int k = ctx_k[cid]; if (k < 2) continue;
                    int off = ctx_u_offset[cid];
                    double mean_l = 0.0;
                    for (int j = 0; j < k; ++j) { u_tgt[off + j] = log(w_slot[off + j] + reg); mean_l += u_tgt[off + j]; }
                    mean_l /= k;
                    for (int j = 0; j < k; ++j) u_tgt[off + j] = max(-6.0, min(6.0, u_tgt[off + j] - mean_l));
                }
                vector<double> u_try(n_u);
                double step = 1.0;
                for (int ls = 0; ls < 12; ++ls) {
                    for (int j = 0; j < n_u; ++j) u_try[j] = (1.0 - step) * u[j] + step * u_tgt[j];
                    compute_c_u(u_try, c_u);
                    double mx2 = -1e300;
                    for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx2) mx2 = c_u[o] + phi_th[o];
                    double sw2 = 0.0;
                    for (int o = 0; o < nO; ++o) sw2 += orb_size[o] * exp((c_u[o] + phi_th[o] - mx2) / eps);
                    if (mx2 + eps * log(sw2) < D_cur) { u.swap(u_try); break; }
                    step *= 0.5;
                }
                double cert = eval_exact_cert();
                if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
            }
        }
        compute_c_u(u, c_u);
        for (double eps : {0.0003, 0.00008, 0.00002}) {
            run_theta_lbfgs(eps, 550);
            double cert = eval_exact_cert();
            if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
        }
        double W_ub = exp(0.5 * best_cert);
        printf("  >>> [%s] W_Ic <= W_Ih <= %.8f  (J1=%.5f J2=%.5f J3=%.5f K4=%.5f) [%.1fs]\n",
               tag.c_str(), W_ub, best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale,
               best_th[f_J3]*pot_scale, best_th[f_K4]*pot_scale, omp_get_wtime() - t0);
        fflush(stdout);
        return W_ub;
    }
};

int main() {
    T7Solver t7;
    // Test 3 choices of target B-cell blends on T7_6B (full D3 around T(0,0)):
    // 1. Inner B(0,1)[fwd] (sits on top of 3 past B-cells!)
    t7.solve("T7_B01_fwd", {{{0, 1}, false, 1.0}});
    // 2. Inner B(0,0)[fwd+rev] + B(0,1)[fwd] blend
    t7.solve("T7_blend_inner", {{{0, 0}, false, 0.25}, {{0, 0}, true, 0.25}, {{0, 1}, false, 0.50}});
    // 3. Inner B(0,1)[fwd] + B(1,0)[fwd] + B(0,0)[rev]
    t7.solve("T7_blend_3way", {{{0, 1}, false, 0.40}, {{1, 0}, false, 0.30}, {{0, 0}, true, 0.30}});
    // 4. Inner + Outer B(1,1)[fwd] (B(1,1) sees ALL 5 other B-cells in its past!)
    t7.solve("T7_B11_fwd", {{{1, 1}, false, 1.0}});
    t7.solve("T7_blend_B01_B11", {{{0, 1}, false, 0.55}, {{0, 0}, true, 0.25}, {{1, 1}, false, 0.20}});
    return 0;
}
