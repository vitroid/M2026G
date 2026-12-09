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

// Quick high-precision sweep on RosetteExt (33,415 orbits):
// 1. Test alpha in {0.75, 0.85, 0.92, 1.00} (previous sweep stopped at 0.75!)
// 2. Test deeper alternating BA + L-BFGS schedule down to eps = 5e-6!
// 3. Test adding ALL P-even Schur potentials + (1,0), (1,1), (2,0), (2,1) shifts!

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

struct RosetteExtSweep {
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

    RosetteExtSweep() {
        b_cells = {{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}};
        sort(b_cells.begin(), b_cells.end());
        nB = (int)b_cells.size();
        for (int i = 0; i < nB; ++i) b_id[b_cells[i]] = i;
        for (int i = 0; i < nB; ++i) for (int k = 0; k < 3; ++k) edges.push_back({b_cells[i].first, b_cells[i].second, k});
        edges.push_back({-1, -1, 0}); edges.push_back({ 2, -1, 1}); edges.push_back({-1,  2, 2});
        nE = (int)edges.size();
        for (int i = 0; i < nE; ++i) e_id[edges[i]] = i;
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
            int dst[24];
            for (int ei = 0; ei < nE; ++ei)
                dst[ei] = e_id.at({M[0][0]*edges[ei].x + M[0][1]*edges[ei].y, M[1][0]*edges[ei].x + M[1][1]*edges[ei].y, perms[p][edges[ei].k]});
            for (int fl = 0; fl <= 1; ++fl) { G[p*2+fl].flip = fl; for (int ei = 0; ei < nE; ++ei) G[p*2+fl].dst_eid[ei] = dst[ei]; }
        }
        vector<int> inner_T, outer_T;
        for (int ti = 0; ti < (int)t_sites.size(); ++ti) (max({t_eids[ti][0],t_eids[ti][1],t_eids[ti][2]}) < 21 ? inner_T : outer_T).push_back(ti);
        vector<vector<int>> t_at_b(nB);
        for (int ti : inner_T) t_at_b[max({t_eids[ti][0],t_eids[ti][1],t_eids[ti][2]}) / 3].push_back(ti);
        vector<uint32_t> base;
        const int valid6[6] = {1, 2, 4, 3, 5, 6};
        auto dfs = [&](auto& self, int ci, uint32_t cur) -> void {
            if (ci == nB) { base.push_back(cur); return; }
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
        for (uint32_t s : base) for (uint32_t ex = 0; ex < 8; ++ex) {
            uint32_t ns = s | (ex << 21);
            bool ok = true;
            for (int ti : outer_T) {
                int sm = ((ns >> t_eids[ti][0]) & 1) + ((ns >> t_eids[ti][1]) & 1) + ((ns >> t_eids[ti][2]) & 1);
                if (sm == 0 || sm == 3) { ok = false; break; }
            }
            if (!ok) continue;
            uint32_t imgs[12]; bool is_min = true;
            for (int g = 0; g < 12; ++g) { uint32_t im = apply_sym(ns, g); if (im < ns) { is_min = false; break; } imgs[g] = im; }
            if (is_min) {
                int cnt = 1;
                for (int a = 1; a < 12; ++a) { bool dup = false; for (int b = 0; b < a; ++b) if (imgs[a] == imgs[b]) { dup = true; break; } if (!dup) cnt++; }
                orb_rep.push_back(ns); orb_size.push_back(cnt);
            }
        }
        nO = (int)orb_rep.size();
    }

    inline uint32_t apply_sym(uint32_t s, int g) const {
        const auto& op = G[g]; uint32_t out = 0;
        for (int e = 0; e < 24; ++e) if (((s >> e) & 1U) ^ (uint32_t)op.flip) out |= (1U << op.dst_eid[e]);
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

    double run_alpha(double alpha, bool export_cert = false, const string& path = "") {
        double t0 = omp_get_wtime();
        const double inv_nG = 1.0 / nG;
        struct Spec { pair<int,int> r0; bool rev; double wt; };
        vector<Spec> specs;
        if (alpha > 0.0) { specs.push_back({{0,0}, false, 0.5 * alpha}); specs.push_back({{0,0}, true, 0.5 * alpha}); }
        if (alpha < 1.0) specs.push_back({{0,1}, false, 1.0 - alpha});

        struct QRef { int cid; uint8_t slot; double wt; };
        vector<vector<QRef>> orb_qrefs(nO);
        vector<int> ctx_u_offset;
        vector<uint8_t> ctx_k;
        int n_u = 0;
        struct SpecExp { pair<int,int> r0; bool rev; double wt; int base_cid; vector<pair<uint32_t,uint32_t>> keys; vector<uint8_t> vms; };
        vector<SpecExp> sexps;

        for (const auto& sp : specs) {
            int r0_bi = b_id.at(sp.r0);
            uint32_t mask_past_e = 0;
            for (int ei = 0; ei < nE; ++ei) {
                int ex = edges[ei].x, ey = edges[ei].y;
                bool is_past = sp.rev ? (ey > sp.r0.second || (ey == sp.r0.second && ex > sp.r0.first))
                                      : (ey < sp.r0.second || (ey == sp.r0.second && ex < sp.r0.first));
                if (is_past) mask_past_e |= (1U << ei);
            }
            auto make_key = [&](uint32_t s) -> pair<uint32_t, uint32_t> {
                uint32_t kp = s & mask_past_e, kb = 0;
                for (int bi = 0; bi < nB; ++bi) if (get_b_spin(s, bi) > 0) kb |= (1U << bi);
                return min(make_pair(kb, kp), make_pair((~kb) & 0x7FU, (~kp) & mask_past_e));
            };
            SpecExp se{sp.r0, sp.rev, sp.wt, (int)ctx_k.size(), {}, {}};
            map<pair<uint32_t,uint32_t>, int> lctx;
            for (int o = 0; o < nO; ++o) for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(orb_rep[o], g);
                auto key = make_key(s);
                int ch = state_to_choice((s >> (3 * r0_bi)) & 7);
                auto it = lctx.find(key); int lcid;
                if (it == lctx.end()) { lcid = (int)se.vms.size(); lctx[key] = lcid; se.keys.push_back(key); se.vms.push_back(0); }
                else lcid = it->second;
                se.vms[lcid] |= (uint8_t)(1U << ch);
            }
            vector<array<int8_t,3>> lslot(se.vms.size());
            for (size_t l = 0; l < se.vms.size(); ++l) {
                int k = __builtin_popcount(se.vms[l]); ctx_k.push_back((uint8_t)k);
                if (k >= 2) {
                    ctx_u_offset.push_back(n_u); int sl = 0;
                    for (int c = 0; c < 3; ++c) lslot[l][c] = ((se.vms[l] >> c) & 1) ? (int8_t)(sl++) : (int8_t)-1;
                    n_u += k;
                } else ctx_u_offset.push_back(-1);
            }
            for (int o = 0; o < nO; ++o) for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(orb_rep[o], g);
                int lcid = lctx.at(make_key(s)), gcid = se.base_cid + lcid;
                if (ctx_k[gcid] >= 2)
                    orb_qrefs[o].push_back({gcid, (uint8_t)lslot[lcid][state_to_choice((s >> (3 * r0_bi)) & 7)], sp.wt * inv_nG});
            }
            sexps.push_back(move(se));
        }

        int n_theta = 0;
        const double pot_scale = 0.05;
        int f_J1 = n_theta++, f_J2 = n_theta++, f_J3 = n_theta++, f_K4 = n_theta++;
        int b1[3][2] = {{b_id[{0,0}], b_id[{1,0}]}, {b_id[{0,0}], b_id[{0,1}]}, {b_id[{0,0}], b_id[{1,-1}]}};
        int t1[3][2] = {{t_id[{-1,0}], t_id[{0,0}]}, {t_id[{0,-1}], t_id[{0,0}]}, {t_id[{-1,0}], t_id[{0,-1}]}};
        int b2[3][2] = {{b_id[{-1,0}], b_id[{0,1}]}, {b_id[{-1,1}], b_id[{1,0}]}, {b_id[{0,1}], b_id[{1,-1}]}};
        int t2[3][2] = {{t_id[{-1,-1}], t_id[{0,0}]}, {t_id[{-1,0}], t_id[{1,-1}]}, {t_id[{-1,1}], t_id[{0,-1}]}};
        int b3[3][2] = {{b_id[{-1,0}], b_id[{1,0}]}, {b_id[{0,-1}], b_id[{0,1}]}, {b_id[{-1,1}], b_id[{1,-1}]}};
        int t3[3][2] = {{t_id[{-1,-1}], t_id[{1,-1}]}, {t_id[{-1,-1}], t_id[{-1,1}]}, {t_id[{-1,1}], t_id[{1,-1}]}};
        int b4[3][4] = {{b_id[{0,0}],b_id[{1,0}],b_id[{0,1}],b_id[{1,-1}]},{b_id[{0,0}],b_id[{0,1}],b_id[{1,0}],b_id[{-1,1}]},{b_id[{0,0}],b_id[{1,-1}],b_id[{1,0}],b_id[{0,-1}]}};
        int t4[3][4] = {{t_id[{-1,0}],t_id[{0,0}],t_id[{-1,1}],t_id[{0,-1}]},{t_id[{0,-1}],t_id[{0,0}],t_id[{1,-1}],t_id[{-1,0}]},{t_id[{-1,0}],t_id[{0,-1}],t_id[{0,0}],t_id[{-1,-1}]}};

        struct ShiftDef { int tx, ty; vector<int> eA, eB; map<uint32_t, int> f_map; };
        vector<ShiftDef> shifts;
        for (auto [tx, ty] : vector<pair<int,int>>{{1,0}, {1,1}, {2,0}}) {
            ShiftDef sd{tx, ty, {}, {}, {}};
            for (int ei = 0; ei < nE; ++ei) {
                auto it = e_id.find({edges[ei].x+tx, edges[ei].y+ty, edges[ei].k});
                if (it != e_id.end()) { sd.eA.push_back(ei); sd.eB.push_back(it->second); }
            }
            int klen = (int)sd.eA.size(); uint32_t full_m = (1U << klen) - 1U;
            for (int o = 0; o < nO; ++o) for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(orb_rep[o], g), a = 0, b = 0;
                for (int j = 0; j < klen; ++j) { if ((s >> sd.eA[j]) & 1U) a |= (1U << j); if ((s >> sd.eB[j]) & 1U) b |= (1U << j); }
                uint32_t af = (~a) & full_m; if (af < a) a = af;
                uint32_t bf = (~b) & full_m; if (bf < b) b = bf;
                if (a == b) continue;
                if (!sd.f_map.count(a)) sd.f_map[a] = n_theta++;
                if (!sd.f_map.count(b)) sd.f_map[b] = n_theta++;
            }
            shifts.push_back(move(sd));
        }

        vector<vector<pair<int, double>>> orb_feats(nO);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < nO; ++o) {
            uint32_t s0 = orb_rep[o];
            double a1=0, a2=0, a3=0, a4=0; map<int,double> acc;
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
                    if (a == b) continue;
                    acc[sd.f_map.at(a)] += inv_nG; acc[sd.f_map.at(b)] -= inv_nG;
                }
            }
            if (fabs(a1) > 1e-12) orb_feats[o].push_back({f_J1, a1*pot_scale});
            if (fabs(a2) > 1e-12) orb_feats[o].push_back({f_J2, a2*pot_scale});
            if (fabs(a3) > 1e-12) orb_feats[o].push_back({f_J3, a3*pot_scale});
            if (fabs(a4) > 1e-12) orb_feats[o].push_back({f_K4, a4*pot_scale});
            for (auto& [k,v] : acc) if (fabs(v) > 1e-12) orb_feats[o].push_back({k, v});
        }

        vector<double> u(n_u, 0.0), theta(n_theta, 0.0);
        theta[f_J1] = -0.024 / pot_scale;
        vector<double> c_u(nO), phi_th(nO), p_orb(nO);
        int nT = omp_get_max_threads();
        vector<vector<double>> lgrad(nT, vector<double>(n_theta, 0.0));

        auto compute_c_u = [&](const vector<double>& uu, vector<double>& out_c) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = 0.0;
                for (const auto& qr : orb_qrefs[o]) {
                    int off = ctx_u_offset[qr.cid], k = ctx_k[qr.cid];
                    double mx = uu[off]; for (int j = 1; j < k; ++j) if (uu[off+j] > mx) mx = uu[off+j];
                    double se = 0.0; for (int j = 0; j < k; ++j) se += exp(uu[off+j] - mx);
                    val += (mx + log(se) - uu[off + qr.slot]) * qr.wt;
                }
                out_c[o] = val;
            }
        };
        auto compute_phi = [&](const vector<double>& th, vector<double>& out_phi) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = 0.0; for (const auto& [fi, cf] : orb_feats[o]) val += th[fi] * cf;
                out_phi[o] = val;
            }
        };
        auto eval_cert = [&]() -> double {
            compute_c_u(u, c_u); compute_phi(theta, phi_th);
            double mx = -1e300; for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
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
                for (int o = 0; o < nO; ++o) { p_orb[o] = orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps); sw += p_orb[o]; }
                double inv_s = 1.0 / sw;
                #pragma omp parallel
                {
                    auto& lg = lgrad[omp_get_thread_num()]; fill(lg.begin(), lg.end(), 0.0);
                    #pragma omp for schedule(static)
                    for (int o = 0; o < nO; ++o) {
                        double p = p_orb[o] * inv_s; if (p < 1e-300) continue;
                        for (const auto& [fi, cf] : orb_feats[o]) lg[fi] += p * cf;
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
        // Deeper alternating BA schedule ALL THE WAY down to eps = 0.0001!
        for (double eps : {0.1, 0.04, 0.015, 0.005, 0.002, 0.0007, 0.00025, 0.00008}) {
            int n_alt = (eps >= 0.005) ? 5 : 6;
            for (int r = 0; r < n_alt; ++r) {
                compute_c_u(u, c_u);
                double D_cur = run_th(eps, (r == 0 ? 350 : 180));
                compute_phi(theta, phi_th);
                double mx = -1e300; for (int o = 0; o < nO; ++o) if (c_u[o]+phi_th[o] > mx) mx = c_u[o]+phi_th[o];
                double sw = 0.0; for (int o = 0; o < nO; ++o) { p_orb[o] = orb_size[o]*exp((c_u[o]+phi_th[o]-mx)/eps); sw += p_orb[o]; }
                double inv_s = 1.0 / sw;
                vector<double> w_slot(n_u, 0.0);
                for (int o = 0; o < nO; ++o) {
                    double p = p_orb[o] * inv_s; if (p < 1e-300) continue;
                    for (const auto& qr : orb_qrefs[o]) w_slot[ctx_u_offset[qr.cid] + qr.slot] += p * qr.wt;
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
                    double mx2 = -1e300; for (int o = 0; o < nO; ++o) if (c_u[o]+phi_th[o] > mx2) mx2 = c_u[o]+phi_th[o];
                    double sw2 = 0.0; for (int o = 0; o < nO; ++o) sw2 += orb_size[o]*exp((c_u[o]+phi_th[o]-mx2)/eps);
                    if (mx2 + eps * log(sw2) < D_cur) { u.swap(u_try); break; }
                    step *= 0.5;
                }
                double cert = eval_cert();
                if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
            }
        }
        compute_c_u(best_u, c_u);
        u = best_u; theta = best_th;
        for (double eps : {0.00003, 0.00001, 0.000003}) {
            run_th(eps, 1200);
            double cert = eval_cert();
            if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
        }
        double W = exp(0.5 * best_cert);
        printf("[alpha=%.2f] n_u=%d | W_Ic <= W_Ih <= %.8f (2lnW=%.10f | J1=%.5f J2=%.5f J3=%.5f K4=%.5f) [%.1fs]\n",
               alpha, n_u, W, best_cert, best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale,
               best_th[f_J3]*pot_scale, best_th[f_K4]*pot_scale, omp_get_wtime() - t0);
        fflush(stdout);

        if (export_cert && !path.empty()) {
            FILE* fp = fopen(path.c_str(), "w");
            fprintf(fp, "# Theorem 2B RosetteExt Swept Certificate\n");
            fprintf(fp, "ALPHA %.17g\n", alpha);
            fprintf(fp, "POTENTIALS %.17g %.17g %.17g %.17g\n",
                    best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale, best_th[f_J3]*pot_scale, best_th[f_K4]*pot_scale);
            fprintf(fp, "CERT_2LNW %.17g\n", best_cert);
            fprintf(fp, "NUM_SHIFTS %zu\n", shifts.size());
            for (const auto& sd : shifts) {
                fprintf(fp, "SHIFT %d %d %zu\n", sd.tx, sd.ty, sd.f_map.size());
                for (const auto& [k, fid] : sd.f_map) fprintf(fp, "%u %.17g\n", k, best_th[fid]);
            }
            fprintf(fp, "NUM_SPECS %zu\n", sexps.size());
            for (const auto& se : sexps) {
                fprintf(fp, "SPEC %d %d %d %.17g %zu\n", se.r0.first, se.r0.second, (int)se.rev, se.wt, se.keys.size());
                for (size_t l = 0; l < se.keys.size(); ++l) {
                    int gcid = se.base_cid + (int)l; uint8_t vm = se.vms[l]; int k = ctx_k[gcid];
                    double lg[3] = {-1e9, -1e9, -1e9};
                    if (k == 1) { for (int c = 0; c < 3; ++c) if ((vm >> c) & 1) lg[c] = 0.0; }
                    else { int off = ctx_u_offset[gcid], sl = 0; for (int c = 0; c < 3; ++c) if ((vm >> c) & 1) lg[c] = best_u[off + sl++]; }
                    fprintf(fp, "%u %u %u %.17g %.17g %.17g\n", se.keys[l].first, se.keys[l].second, (unsigned)vm, lg[0], lg[1], lg[2]);
                }
            }
            fclose(fp);
            printf("  Exported certificate to %s\n", path.c_str());
        }
        return W;
    }
};

int main() {
    RosetteExtSweep sw;
    double best_W = 1e9, best_a = 0.75;
    for (double a : {0.75, 0.85, 0.92, 1.00}) {
        double w = sw.run_alpha(a, false);
        if (w < best_W) { best_W = w; best_a = a; }
    }
    printf("\n>>> Re-running best alpha=%.2f with certificate export...\n", best_a);
    sw.run_alpha(best_a, true, "data/theorem2b_rosette_best_cert.txt");
    return 0;
}
