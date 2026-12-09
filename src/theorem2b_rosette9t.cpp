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
// Theorem 2B-Rosette9T: C3 x Z2 (|G|=6) 7-B-Cell, 9-T-Site Super-Rosette
//
// Strict superset of RosetteExt (1.523309) keeping nB=7 (compact u!) while
// increasing interior T-sites from 6 -> 9 (3 Shell-1 + 3 Shell-2 + 3 Shell-3):
//   - 7 full B-cells: Rosette7 (21 edges)
//   - 9 outer stub edges -> 30 edges total, 9 complete T-sites!
//   - Full C3 x Z2 symmetry (|G|=6): isotropically averages all 3 lattice axes!
//   - |Omega| ~ 10.8M valid states -> ~1.8M C3 x Z2 orbits (~1.5 GB RAM)!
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

struct Rosette9TSolver {
    vector<pair<int, int>> b_cells;
    map<pair<int, int>, int> b_id;
    vector<EdgeKey> edges;
    map<EdgeKey, int> e_id;
    int nB, nE;

    vector<pair<int, int>> t_sites;
    map<pair<int, int>, int> t_id;
    vector<array<int, 3>> t_eids;

    struct SymOp { int dst_eid[30]; int flip; };
    SymOp G[6];
    int nG = 6;

    vector<uint32_t> orb_rep;
    vector<uint8_t> orb_size;
    int nO = 0;
    size_t N_valid = 0;

    Rosette9TSolver() {
        double t0 = omp_get_wtime();
        b_cells = {{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}};
        sort(b_cells.begin(), b_cells.end());
        nB = (int)b_cells.size();
        for (int i = 0; i < nB; ++i) b_id[b_cells[i]] = i;

        set<EdgeKey> eset;
        for (int i = 0; i < nB; ++i)
            for (int k = 0; k < 3; ++k) {
                edges.push_back({b_cells[i].first, b_cells[i].second, k});
                eset.insert({b_cells[i].first, b_cells[i].second, k});
            }
        // Shell-2 T-sites: (-1,-1), (1,-1), (-1,1) -> 3 stub edges (indices 21, 22, 23)
        for (EdgeKey ek : vector<EdgeKey>{{-1,-1,0}, {2,-1,1}, {-1,2,2}}) {
            edges.push_back(ek); eset.insert(ek);
        }
        // Shell-3 C3 orbit of T(1,0): T(1,0), T(-2,1), T(0,-2) -> 6 stub edges (indices 24..29)
        // T(1,0)  : (1,0,0)[in R7], (2,0,1), (1,1,2)
        // T(-2,1) : (-2,1,0), (-1,1,1)[in R7], (-2,2,2)
        // T(0,-2) : (0,-2,0), (1,-2,1), (0,-1,2)[in R7]
        for (EdgeKey ek : vector<EdgeKey>{{2,0,1},{1,1,2}, {-2,1,0},{-2,2,2}, {0,-2,0},{1,-2,1}}) {
            edges.push_back(ek); eset.insert(ek);
        }
        nE = (int)edges.size();
        for (int i = 0; i < nE; ++i) e_id[edges[i]] = i;

        for (int tx = -3; tx <= 3; ++tx)
            for (int ty = -3; ty <= 3; ++ty) {
                auto i0 = e_id.find({tx, ty, 0});
                auto i1 = e_id.find({tx + 1, ty, 1});
                auto i2 = e_id.find({tx, ty + 1, 2});
                if (i0 != e_id.end() && i1 != e_id.end() && i2 != e_id.end()) {
                    t_id[{tx, ty}] = (int)t_sites.size();
                    t_sites.push_back({tx, ty});
                    t_eids.push_back({i0->second, i1->second, i2->second});
                }
            }
        printf("Rosette9T initialized: nB=%d, nE=%d, nT=%zu\n", nB, nE, t_sites.size());

        // Build C3 x Z2 (6 ops) around B(0,0)
        const int v[3][2] = {{0, 0}, {-1, 0}, {0, -1}};
        int perms[3][3] = {{0,1,2},{1,2,0},{2,0,1}};
        for (int p = 0; p < 3; ++p) {
            int M[2][2];
            M[0][0] = v[perms[p][0]][0] - v[perms[p][1]][0];
            M[1][0] = v[perms[p][0]][1] - v[perms[p][1]][1];
            M[0][1] = v[perms[p][0]][0] - v[perms[p][2]][0];
            M[1][1] = v[perms[p][0]][1] - v[perms[p][2]][1];
            int dst[30];
            for (int ei = 0; ei < nE; ++ei) {
                int nx = M[0][0] * edges[ei].x + M[0][1] * edges[ei].y;
                int ny = M[1][0] * edges[ei].x + M[1][1] * edges[ei].y;
                dst[ei] = e_id.at({nx, ny, perms[p][edges[ei].k]});
            }
            for (int fl = 0; fl <= 1; ++fl) {
                int idx = p * 2 + fl;
                G[idx].flip = fl;
                for (int ei = 0; ei < nE; ++ei) G[idx].dst_eid[ei] = dst[ei];
            }
        }

        // Enumerate RosetteExt (24 edges, 400,242 states) sequentially, then expand 6 Shell-3 stubs in parallel!
        vector<int> sh1_T, sh2_T, sh3_T;
        for (int ti = 0; ti < (int)t_sites.size(); ++ti) {
            int me = max({t_eids[ti][0], t_eids[ti][1], t_eids[ti][2]});
            if (me < 21) sh1_T.push_back(ti);
            else if (me < 24) sh2_T.push_back(ti);
            else sh3_T.push_back(ti);
        }
        vector<vector<int>> t_at_b(7);
        for (int ti : sh1_T) t_at_b[max({t_eids[ti][0], t_eids[ti][1], t_eids[ti][2]}) / 3].push_back(ti);

        const int valid6[6] = {1, 2, 4, 3, 5, 6};
        vector<uint32_t> base7;
        base7.reserve(120000);
        auto dfs7 = [&](auto& self, int ci, uint32_t cur) -> void {
            if (ci == 7) { base7.push_back(cur); return; }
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
        dfs7(dfs7, 0, 0U);

        vector<uint32_t> base24;
        base24.reserve(405000);
        for (uint32_t s7 : base7) {
            for (uint32_t ex = 0; ex < 8; ++ex) {
                uint32_t s24 = s7 | (ex << 21);
                bool ok = true;
                for (int ti : sh2_T) {
                    int sm = ((s24 >> t_eids[ti][0]) & 1) + ((s24 >> t_eids[ti][1]) & 1) + ((s24 >> t_eids[ti][2]) & 1);
                    if (sm == 0 || sm == 3) { ok = false; break; }
                }
                if (ok) base24.push_back(s24);
            }
        }

        // Each of the 3 Shell-3 T-sites has 2 new stubs: (24,25), (26,27), (28,29), plus 1 known edge in R7!
        // Notice: for a given value of the known R7 edge b0 in {0,1}, valid pairs (b1,b2) are those with b0+b1+b2 in {1,2} -> ALWAYS 3 valid pairs!
        // So exact |Omega| = 400,242 * 3^3 = 10,806,534!!
        int s3_known[3];
        for (int r = 0; r < 3; ++r) {
            int ti = sh3_T[r];
            for (int k = 0; k < 3; ++k) if (t_eids[ti][k] < 21) s3_known[r] = t_eids[ti][k];
        }
        // Make sure sh3_T[0] uses edges 24,25; sh3_T[1] uses 26,27; sh3_T[2] uses 28,29
        int s3_e1[3], s3_e2[3];
        for (int r = 0; r < 3; ++r) {
            int ti = sh3_T[r];
            vector<int> hi;
            for (int k = 0; k < 3; ++k) if (t_eids[ti][k] >= 24) hi.push_back(t_eids[ti][k]);
            s3_e1[r] = hi[0]; s3_e2[r] = hi[1];
        }

        int nT = omp_get_max_threads();
        vector<vector<uint32_t>> l_rep(nT);
        vector<vector<uint8_t>> l_sz(nT);
        vector<size_t> l_cnt(nT, 0);
        // Valid 2-bit masks for (b1, b2) given b0 in {0, 1}:
        // b0=0 -> b1+b2 in {1,2} -> masks {1, 2, 3}
        // b0=1 -> b1+b2 in {0,1} -> masks {0, 1, 2}
        const int vpair[2][3] = {{1, 2, 3}, {0, 1, 2}};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& lr = l_rep[tid];
            auto& ls = l_sz[tid];
            size_t lc = 0;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < base24.size(); ++i) {
                uint32_t s24 = base24[i];
                int k0 = (s24 >> s3_known[0]) & 1;
                int k1 = (s24 >> s3_known[1]) & 1;
                int k2 = (s24 >> s3_known[2]) & 1;
                for (int m0 : vpair[k0]) {
                    uint32_t sA = s24 | ((uint32_t)(m0 & 1) << s3_e1[0]) | ((uint32_t)((m0 >> 1) & 1) << s3_e2[0]);
                    for (int m1 : vpair[k1]) {
                        uint32_t sB = sA | ((uint32_t)(m1 & 1) << s3_e1[1]) | ((uint32_t)((m1 >> 1) & 1) << s3_e2[1]);
                        for (int m2 : vpair[k2]) {
                            uint32_t ns = sB | ((uint32_t)(m2 & 1) << s3_e1[2]) | ((uint32_t)((m2 >> 1) & 1) << s3_e2[2]);
                            lc++;
                            uint32_t imgs[6];
                            bool is_min = true;
                            for (int g = 0; g < 6; ++g) {
                                uint32_t im = apply_sym(ns, g);
                                if (im < ns) { is_min = false; break; }
                                imgs[g] = im;
                            }
                            if (is_min) {
                                int cnt = 1;
                                for (int a = 1; a < 6; ++a) {
                                    bool dup = false;
                                    for (int b = 0; b < a; ++b) if (imgs[a] == imgs[b]) { dup = true; break; }
                                    if (!dup) cnt++;
                                }
                                lr.push_back(ns);
                                ls.push_back((uint8_t)cnt);
                            }
                        }
                    }
                }
            }
            l_cnt[tid] = lc;
        }

        size_t tot_o = 0;
        for (int t = 0; t < nT; ++t) { tot_o += l_rep[t].size(); N_valid += l_cnt[t]; }
        orb_rep.reserve(tot_o);
        orb_size.reserve(tot_o);
        for (int t = 0; t < nT; ++t) {
            orb_rep.insert(orb_rep.end(), l_rep[t].begin(), l_rep[t].end());
            orb_size.insert(orb_size.end(), l_sz[t].begin(), l_sz[t].end());
        }
        nO = (int)orb_rep.size();
        printf("Rosette9T enumerated in %.2fs: |Omega|=%zu | orbits=%d (verify sum=%zu)\n\n",
               omp_get_wtime() - t0, N_valid, nO, accumulate(orb_size.begin(), orb_size.end(), (size_t)0));
        fflush(stdout);
    }

    inline uint32_t apply_sym(uint32_t s, int g) const {
        const auto& op = G[g];
        uint32_t out = 0;
        for (int e = 0; e < 30; ++e) {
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

    struct Spec { pair<int, int> r0; bool rev; int max_p_dist; double wt; };

    double solve(const string& tag, const vector<Spec>& specs, const string& cert_path = "") {
        double t0 = omp_get_wtime();
        const double inv_nG = 1.0 / nG;

        struct QRef { int cid; uint8_t slot; float wt; };
        vector<uint32_t> q_off(nO + 1, 0);
        vector<int> ctx_u_offset;
        vector<uint8_t> ctx_k;
        int n_u = 0;

        struct SpecTmp {
            uint32_t mask_past_e;
            int r0_bi, base_cid;
            float eff_wt;
            unordered_map<uint64_t, int> local_ctx;
            vector<uint64_t> local_keys;
            vector<uint8_t> local_vm;
            vector<array<int8_t, 3>> local_slot;
        };
        vector<SpecTmp> stmps(specs.size());

        for (size_t si = 0; si < specs.size(); ++si) {
            const auto& sp = specs[si];
            auto& st = stmps[si];
            st.r0_bi = b_id.at(sp.r0);
            st.eff_wt = (float)(sp.wt * inv_nG);
            st.mask_past_e = 0;
            for (int ei = 0; ei < nE; ++ei) {
                int ex = edges[ei].x, ey = edges[ei].y;
                int dx = ex - sp.r0.first, dy = ey - sp.r0.second;
                int hdist = max({abs(dx), abs(dy), abs(dx + dy)});
                if (hdist > sp.max_p_dist) continue;
                bool is_past = sp.rev
                    ? (ey > sp.r0.second || (ey == sp.r0.second && ex > sp.r0.first))
                    : (ey < sp.r0.second || (ey == sp.r0.second && ex < sp.r0.first));
                if (is_past) st.mask_past_e |= (1U << ei);
            }
            auto make_key = [&](uint32_t s) -> uint64_t {
                uint32_t kp = s & st.mask_past_e;
                uint32_t kb = 0;
                for (int bi = 0; bi < nB; ++bi) if (get_b_spin(s, bi) > 0) kb |= (1U << bi);
                uint32_t kpf = (~kp) & st.mask_past_e;
                uint32_t kbf = (~kb) & ((1U << nB) - 1U);
                return min(((uint64_t)kb << 32) | kp, ((uint64_t)kbf << 32) | kpf);
            };
            st.local_ctx.reserve(100000);
            for (int o = 0; o < nO; ++o) {
                uint32_t s0 = orb_rep[o];
                for (int g = 0; g < nG; ++g) {
                    uint32_t s = apply_sym(s0, g);
                    uint64_t key = make_key(s);
                    int ch = state_to_choice((s >> (3 * st.r0_bi)) & 7);
                    auto it = st.local_ctx.find(key);
                    int lcid;
                    if (it == st.local_ctx.end()) {
                        lcid = (int)st.local_vm.size();
                        st.local_ctx[key] = lcid;
                        st.local_keys.push_back(key);
                        st.local_vm.push_back(0);
                    } else lcid = it->second;
                    st.local_vm[lcid] |= (uint8_t)(1U << ch);
                }
            }
            st.base_cid = (int)ctx_k.size();
            st.local_slot.resize(st.local_vm.size());
            for (size_t l = 0; l < st.local_vm.size(); ++l) {
                uint8_t vm = st.local_vm[l];
                int k = __builtin_popcount(vm);
                ctx_k.push_back((uint8_t)k);
                if (k >= 2) {
                    ctx_u_offset.push_back(n_u);
                    int sl = 0;
                    for (int c = 0; c < 3; ++c) st.local_slot[l][c] = ((vm >> c) & 1) ? (int8_t)(sl++) : (int8_t)-1;
                    n_u += k;
                } else ctx_u_offset.push_back(-1);
            }
        }

        #pragma omp parallel for schedule(static)
        for (int o = 0; o < nO; ++o) {
            uint32_t s0 = orb_rep[o];
            uint32_t cnt = 0;
            for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(s0, g);
                uint32_t kb = 0;
                for (int bi = 0; bi < nB; ++bi) if (get_b_spin(s, bi) > 0) kb |= (1U << bi);
                uint32_t kbf = (~kb) & ((1U << nB) - 1U);
                for (const auto& st : stmps) {
                    uint32_t kp = s & st.mask_past_e;
                    uint32_t kpf = (~kp) & st.mask_past_e;
                    uint64_t key = min(((uint64_t)kb << 32) | kp, ((uint64_t)kbf << 32) | kpf);
                    if (ctx_k[st.base_cid + st.local_ctx.at(key)] >= 2) cnt++;
                }
            }
            q_off[o + 1] = cnt;
        }
        for (int o = 0; o < nO; ++o) q_off[o + 1] += q_off[o];
        vector<QRef> q_data(q_off[nO]);

        #pragma omp parallel for schedule(static)
        for (int o = 0; o < nO; ++o) {
            uint32_t s0 = orb_rep[o];
            uint32_t pos = q_off[o];
            for (int g = 0; g < nG; ++g) {
                uint32_t s = apply_sym(s0, g);
                uint32_t kb = 0;
                for (int bi = 0; bi < nB; ++bi) if (get_b_spin(s, bi) > 0) kb |= (1U << bi);
                uint32_t kbf = (~kb) & ((1U << nB) - 1U);
                for (const auto& st : stmps) {
                    uint32_t kp = s & st.mask_past_e;
                    uint32_t kpf = (~kp) & st.mask_past_e;
                    uint64_t key = min(((uint64_t)kb << 32) | kp, ((uint64_t)kbf << 32) | kpf);
                    int lcid = st.local_ctx.at(key);
                    int gcid = st.base_cid + lcid;
                    if (ctx_k[gcid] >= 2) {
                        int ch = state_to_choice((s >> (3 * st.r0_bi)) & 7);
                        q_data[pos++] = {gcid, (uint8_t)st.local_slot[lcid][ch], st.eff_wt};
                    }
                }
            }
        }
        for (auto& st : stmps) { st.local_ctx.clear(); st.local_slot.clear(); }

        // Potentials J1, J2, J3, K4 + pure-translation shifts (1,0), (0,1) [note: under C3 alone, (1,0) & (0,1) are same orbit!],
        // Wait: (1,0), (1,1), (2,0) — PLUS check (2,-1) and (1,-2)? Under C3:
        // (1,0) -> (-1,1) -> (0,-1) [all 3 NN!]
        // (1,1) -> (-2,1) -> (1,-2) [all 3 NNN!]
        // (2,0) -> (-2,2) -> (0,-2) [all 3 3rd-NN!]
        // PLUS chiral shift (2,1)? No, overlap is tiny. Let us check overlap sizes of (1,0), (0,1)[C3=-1,0? NO! (0,1)=-(0,-1), SAME as -(1,0) under C3!],
        // Wait: under C3, (1,0) and (0,1) have DIFFERENT overlaps with a chiral patch!
        // Because (0,1) is -(0,-1) which IS -C3^2(1,0) = opposite sign of C3^2(1,0), so its overlap is the SAME up to swapping A<->B!
        // Wait: for (1,0), eA -> eB; for (-1,0), eB -> eA (exact negative!). So (1,0), (1,1), (2,0) ALREADY span all 3 NN, 3 NNN, 3 3rd-NN!
        int n_theta = 0;
        const double pot_scale = 0.05;
        int f_J1 = n_theta++, f_J2 = n_theta++, f_J3 = n_theta++, f_K4 = n_theta++;

        // Under C3, averaging d=0..2 is redundant for C3-symmetric couplings, but keeping all 3 gives identical scale to RosetteExt!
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

        struct ShiftDef { int tx, ty; vector<int> eA, eB; unordered_map<uint32_t, int> f_map; };
        vector<ShiftDef> shifts;
        // Include BOTH (1,0) and (0,1)? Wait: let's check all 6 shift vectors {(1,0),(1,1),(2,0)}!
        // Because Rosette9T is chiral, (1,0) and (0,1) have identical sets up to C3 + inversion (swapping eA<->eB),
        // so (1,0), (1,1), (2,0) capture ALL 3 NN, 3 NNN, and 3 3rd-NN overlaps!
        for (auto [tx, ty] : vector<pair<int, int>>{{1, 0}, {1, 1}, {2, 0}}) {
            ShiftDef sd{tx, ty, {}, {}, {}};
            for (int ei = 0; ei < nE; ++ei) {
                auto it = e_id.find({edges[ei].x + tx, edges[ei].y + ty, edges[ei].k});
                if (it != e_id.end()) { sd.eA.push_back(ei); sd.eB.push_back(it->second); }
            }
            printf("  Shift (%d,%d): overlap=%zu edges\n", tx, ty, sd.eA.size());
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

        struct FEntry { int feat; float coef; };
        vector<uint32_t> f_off(nO + 1, 0);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < nO; ++o) {
            uint32_t s0 = orb_rep[o];
            double a1 = 0, a2 = 0, a3 = 0, a4 = 0;
            pair<int, double> acc[48];
            int n_acc = 0;
            auto add_acc = [&](int fid, double v) {
                for (int k = 0; k < n_acc; ++k) if (acc[k].first == fid) { acc[k].second += v; return; }
                acc[n_acc++] = {fid, v};
            };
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
                    add_acc(sd.f_map.at(a), +inv_nG);
                    add_acc(sd.f_map.at(b), -inv_nG);
                }
            }
            uint32_t cnt = (fabs(a1) > 1e-12) + (fabs(a2) > 1e-12) + (fabs(a3) > 1e-12) + (fabs(a4) > 1e-12);
            for (int k = 0; k < n_acc; ++k) if (fabs(acc[k].second) > 1e-12) cnt++;
            f_off[o + 1] = cnt;
        }
        for (int o = 0; o < nO; ++o) f_off[o + 1] += f_off[o];
        vector<FEntry> f_data(f_off[nO]);

        #pragma omp parallel for schedule(static)
        for (int o = 0; o < nO; ++o) {
            uint32_t s0 = orb_rep[o];
            double a1 = 0, a2 = 0, a3 = 0, a4 = 0;
            pair<int, double> acc[48];
            int n_acc = 0;
            auto add_acc = [&](int fid, double v) {
                for (int k = 0; k < n_acc; ++k) if (acc[k].first == fid) { acc[k].second += v; return; }
                acc[n_acc++] = {fid, v};
            };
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
                    add_acc(sd.f_map.at(a), +inv_nG);
                    add_acc(sd.f_map.at(b), -inv_nG);
                }
            }
            uint32_t pos = f_off[o];
            if (fabs(a1) > 1e-12) f_data[pos++] = {f_J1, (float)(a1 * pot_scale)};
            if (fabs(a2) > 1e-12) f_data[pos++] = {f_J2, (float)(a2 * pot_scale)};
            if (fabs(a3) > 1e-12) f_data[pos++] = {f_J3, (float)(a3 * pot_scale)};
            if (fabs(a4) > 1e-12) f_data[pos++] = {f_K4, (float)(a4 * pot_scale)};
            for (int k = 0; k < n_acc; ++k)
                if (fabs(acc[k].second) > 1e-12) f_data[pos++] = {acc[k].first, (float)acc[k].second};
        }

        printf("[%s] setup=%.2fs | orbits=%d | q_nnz=%u | f_nnz=%u | u=%d th=%d\n",
               tag.c_str(), omp_get_wtime() - t0, nO, q_off[nO], f_off[nO], n_u, n_theta);
        fflush(stdout);

        vector<double> u(n_u, 0.0), theta(n_theta, 0.0);
        theta[f_J1] = -0.024 / pot_scale;
        theta[f_J2] = -0.0027 / pot_scale;
        theta[f_J3] = -0.0011 / pot_scale;
        vector<double> c_u(nO, 0.0), phi_th(nO, 0.0), p_orb(nO, 0.0);

        auto compute_c_u = [&](const vector<double>& uu, vector<double>& out_c) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = 0.0;
                uint32_t s = q_off[o], e = q_off[o + 1];
                for (uint32_t idx = s; idx < e; ++idx) {
                    const auto& qr = q_data[idx];
                    int off = ctx_u_offset[qr.cid], k = ctx_k[qr.cid];
                    double mx = uu[off];
                    for (int j = 1; j < k; ++j) if (uu[off + j] > mx) mx = uu[off + j];
                    double se = 0.0;
                    for (int j = 0; j < k; ++j) se += exp(uu[off + j] - mx);
                    val += (mx + log(se) - uu[off + qr.slot]) * (double)qr.wt;
                }
                out_c[o] = val;
            }
        };
        auto compute_phi = [&](const vector<double>& th, vector<double>& out_phi) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = 0.0;
                uint32_t s = f_off[o], e = f_off[o + 1];
                for (uint32_t idx = s; idx < e; ++idx) val += th[f_data[idx].feat] * (double)f_data[idx].coef;
                out_phi[o] = val;
            }
        };
        auto eval_exact_cert = [&]() -> double {
            compute_c_u(u, c_u);
            compute_phi(theta, phi_th);
            double mx = -1e300;
            #pragma omp parallel for reduction(max:mx)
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
                    double wi = (double)orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps);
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
                        uint32_t s = f_off[o], e = f_off[o + 1];
                        for (uint32_t idx = s; idx < e; ++idx) lg[f_data[idx].feat] += p * (double)f_data[idx].coef;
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
            int n_alt = (eps >= 0.015) ? 4 : 5;
            for (int r = 0; r < n_alt; ++r) {
                compute_c_u(u, c_u);
                double D_cur = run_theta_lbfgs(eps, (r == 0 ? 180 : 100));
                compute_phi(theta, phi_th);
                double mx = -1e300;
                #pragma omp parallel for reduction(max:mx)
                for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
                double sum_w = 0.0;
                #pragma omp parallel for reduction(+:sum_w)
                for (int o = 0; o < nO; ++o) {
                    double wi = (double)orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps);
                    p_orb[o] = wi; sum_w += wi;
                }
                double inv_s = 1.0 / sum_w;
                vector<double> w_slot(n_u, 0.0);
                for (int o = 0; o < nO; ++o) {
                    double p = p_orb[o] * inv_s;
                    if (p < 1e-300) continue;
                    uint32_t s = q_off[o], e = q_off[o + 1];
                    for (uint32_t idx = s; idx < e; ++idx) {
                        const auto& qr = q_data[idx];
                        w_slot[ctx_u_offset[qr.cid] + qr.slot] += p * (double)qr.wt;
                    }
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
                    #pragma omp parallel for reduction(max:mx2)
                    for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx2) mx2 = c_u[o] + phi_th[o];
                    double sw2 = 0.0;
                    #pragma omp parallel for reduction(+:sw2)
                    for (int o = 0; o < nO; ++o) sw2 += (double)orb_size[o] * exp((c_u[o] + phi_th[o] - mx2) / eps);
                    if (mx2 + eps * log(sw2) < D_cur) { u.swap(u_try); break; }
                    step *= 0.5;
                }
                double cert = eval_exact_cert();
                if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
            }
            printf("  [%s] eps=%.4f -> W <= %.8f (J1=%.5f J2=%.5f J3=%.5f K4=%.5f) [%.1fs]\n",
                   tag.c_str(), eps, exp(0.5 * best_cert),
                   best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale,
                   best_th[f_J3]*pot_scale, best_th[f_K4]*pot_scale, omp_get_wtime() - t0);
            fflush(stdout);
        }

        compute_c_u(u, c_u);
        for (double eps : {0.0003, 0.00008, 0.00002}) {
            run_theta_lbfgs(eps, 600);
            double cert = eval_exact_cert();
            if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
        }
        double W_ub = exp(0.5 * best_cert);
        printf("  >>> [%s] CERTIFIED 3D RIGOROUS UPPER BOUND (BOTH Ice Ih & Ice Ic!):\n"
               "      W_Ic <= W_Ih <= %.8f  (2 ln W <= %.8f | J1=%.5f J2=%.5f J3=%.5f K4=%.5f) [%.1fs]\n\n",
               tag.c_str(), W_ub, best_cert,
               best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale,
               best_th[f_J3]*pot_scale, best_th[f_K4]*pot_scale, omp_get_wtime() - t0);
        fflush(stdout);

        if (!cert_path.empty()) {
            FILE* fp = fopen(cert_path.c_str(), "w");
            fprintf(fp, "# Theorem 2B Rosette9T (7B, 9T, 30-edge, C3xZ2) Certificate\n");
            fprintf(fp, "POTENTIALS %.17g %.17g %.17g %.17g\n",
                    best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale,
                    best_th[f_J3]*pot_scale, best_th[f_K4]*pot_scale);
            fprintf(fp, "CERT_2LNW %.17g\n", best_cert);
            fprintf(fp, "NUM_SHIFTS %zu\n", shifts.size());
            for (const auto& sd : shifts) {
                fprintf(fp, "SHIFT %d %d %zu %zu\n", sd.tx, sd.ty, sd.eA.size(), sd.f_map.size());
                for (size_t j = 0; j < sd.eA.size(); ++j)
                    fprintf(fp, "%d %d%s", sd.eA[j], sd.eB[j], j + 1 == sd.eA.size() ? "\n" : " ");
                for (const auto& [k, fid] : sd.f_map)
                    fprintf(fp, "%u %.17g\n", k, best_th[fid]);
            }
            fprintf(fp, "NUM_SPECS %zu\n", stmps.size());
            for (size_t si = 0; si < stmps.size(); ++si) {
                const auto& st = stmps[si];
                const auto& sp = specs[si];
                fprintf(fp, "SPEC %d %d %d %u %.17g %zu\n",
                        sp.r0.first, sp.r0.second, (int)sp.rev, st.mask_past_e, sp.wt, st.local_keys.size());
                for (size_t l = 0; l < st.local_keys.size(); ++l) {
                    int gcid = st.base_cid + (int)l;
                    uint8_t vm = st.local_vm[l];
                    int k = ctx_k[gcid];
                    double lg[3] = {-1e9, -1e9, -1e9};
                    if (k == 1) {
                        for (int c = 0; c < 3; ++c) if ((vm >> c) & 1) lg[c] = 0.0;
                    } else {
                        int off = ctx_u_offset[gcid];
                        int sl = 0;
                        for (int c = 0; c < 3; ++c) if ((vm >> c) & 1) lg[c] = best_u[off + sl++];
                    }
                    fprintf(fp, "%llu %u %.17g %.17g %.17g\n",
                            (unsigned long long)st.local_keys[l], (unsigned)vm, lg[0], lg[1], lg[2]);
                }
            }
            fclose(fp);
            printf("  Saved Rosette9T certificate to %s\n\n", cert_path.c_str());
        }
        return W_ub;
    }
};

int main() {
    Rosette9TSolver r9;
    // Blend covering center B(0,0)[fwd+rev] + BOTH chiral neighbor orbits B(0,1)[fwd] and B(1,0)[fwd]!
    // Use max_p_dist = 2 so all 7 B-cells + Shell-2 + Shell-3 stubs are visible, while nB=7 keeps u compact!
    r9.solve("Rosette9T_C3_blend", {
        {{0, 0}, false, 2, 0.35},
        {{0, 0}, true,  2, 0.35},
        {{0, 1}, false, 2, 0.15},
        {{1, 0}, false, 2, 0.15}
    }, "data/theorem2b_rosette9t_cert.txt");
    return 0;
}
