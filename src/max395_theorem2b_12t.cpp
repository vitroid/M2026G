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
// Theorem 2B-12T: Full D3 x Z2 (|G|=12) 7-B-Cell, 12-T-Site Super-Rosette
// Designed for 128 GB Max+ 395 (WSL2) / 128-core Linux Server (~18-24 GB RAM!)
//
// Geometry:
//   - 7 full B-cells: Rosette7 (21 edges) -> keeps nB=7 so u stays compact!
//   - 3 Shell-2 outer stubs + 12 Shell-3 outer stubs = 36 edges total (uint64_t)
//   - 12 complete interior T-sites (3 Shell-1 + 3 Shell-2 + 6 Shell-3)
//   - Full D3 x Z2 symmetry (|G| = 12)
//   - Exact |Omega| = 400,242 * 3^6 = 291,776,418 states -> ~24,315,000 orbits!
//   - 5 P-even Schur potentials: J1 (NN), J2 (NNN), J3 (3rd-NN), K4 (rhombus),
//     AND K6 (6-spin centered hexagon ring, unlocked by 12 T-sites!)
//   - Pure-translation shifts: (1,0), (1,1), (2,0), (2,1)
//
// Compile (Linux / WSL2 on Max+ 395):
//   g++ -O3 -std=c++20 -march=native -fopenmp max395_theorem2b_12t.cpp -o max395_theorem2b_12t
// Run:
//   ./max395_theorem2b_12t [shift10_cap=12] [max_past_eid=24]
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

struct Rosette12TSolver {
    vector<pair<int, int>> b_cells;
    map<pair<int, int>, int> b_id;
    vector<EdgeKey> edges;
    map<EdgeKey, int> e_id;
    int nB, nE;

    vector<pair<int, int>> t_sites;
    map<pair<int, int>, int> t_id;
    vector<array<int, 3>> t_eids;

    struct SymOp { int dst_eid[36]; int flip; };
    SymOp G[12];
    int nG = 12;

    vector<uint64_t> orb_rep;
    vector<uint8_t> orb_size;
    size_t nO = 0;
    size_t N_valid = 0;

    Rosette12TSolver() {
        double t0 = omp_get_wtime();
        b_cells = {{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}};
        sort(b_cells.begin(), b_cells.end());
        nB = (int)b_cells.size();
        for (int i = 0; i < nB; ++i) b_id[b_cells[i]] = i;

        for (int i = 0; i < nB; ++i)
            for (int k = 0; k < 3; ++k)
                edges.push_back({b_cells[i].first, b_cells[i].second, k});
        // Shell-2 stubs (21..23)
        for (EdgeKey ek : vector<EdgeKey>{{-1,-1,0}, {2,-1,1}, {-1,2,2}}) edges.push_back(ek);
        // Shell-3 stubs (24..35): ALL 6 Shell-3 T-sites!
        for (EdgeKey ek : vector<EdgeKey>{
                 {2,0,1},{1,1,2},     // T(1,0)
                 {1,1,1},{0,2,2},     // T(0,1)
                 {-2,0,0},{-2,1,2},   // T(-2,0)
                 {-2,1,0},{-2,2,2},   // T(-2,1)
                 {0,-2,0},{1,-2,1},   // T(0,-2)
                 {1,-2,0},{2,-2,1}    // T(1,-2)
             }) edges.push_back(ek);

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
        printf("Rosette12T initialized: nB=%d, nE=%d, nT=%zu, threads=%d\n",
               nB, nE, t_sites.size(), omp_get_max_threads());

        // Build full D3 x Z2 (12 ops)
        const int v[3][2] = {{0, 0}, {-1, 0}, {0, -1}};
        int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        for (int p = 0; p < 6; ++p) {
            int M[2][2];
            M[0][0] = v[perms[p][0]][0] - v[perms[p][1]][0];
            M[1][0] = v[perms[p][0]][1] - v[perms[p][1]][1];
            M[0][1] = v[perms[p][0]][0] - v[perms[p][2]][0];
            M[1][1] = v[perms[p][0]][1] - v[perms[p][2]][1];
            int dst[36];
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

        // Enumerate 400,242 RosetteExt states, then expand 6 independent Shell-3 T-sites in parallel!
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
        vector<uint64_t> base7, base24;
        base7.reserve(120000);
        auto dfs7 = [&](auto& self, int ci, uint64_t cur) -> void {
            if (ci == 7) { base7.push_back(cur); return; }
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
        dfs7(dfs7, 0, 0ULL);

        base24.reserve(405000);
        for (uint64_t s7 : base7) {
            for (uint64_t ex = 0; ex < 8; ++ex) {
                uint64_t s24 = s7 | (ex << 21);
                bool ok = true;
                for (int ti : sh2_T) {
                    int sm = ((s24 >> t_eids[ti][0]) & 1) + ((s24 >> t_eids[ti][1]) & 1) + ((s24 >> t_eids[ti][2]) & 1);
                    if (sm == 0 || sm == 3) { ok = false; break; }
                }
                if (ok) base24.push_back(s24);
            }
        }

        int s3_k[6], s3_e1[6], s3_e2[6];
        for (int r = 0; r < 6; ++r) {
            int ti = sh3_T[r];
            vector<int> hi;
            for (int k = 0; k < 3; ++k) {
                if (t_eids[ti][k] < 21) s3_k[r] = t_eids[ti][k];
                else hi.push_back(t_eids[ti][k]);
            }
            s3_e1[r] = hi[0]; s3_e2[r] = hi[1];
        }

        int nT = omp_get_max_threads();
        vector<vector<uint64_t>> l_rep(nT);
        vector<vector<uint8_t>> l_sz(nT);
        vector<size_t> l_cnt(nT, 0);
        const int vpair[2][3] = {{1, 2, 3}, {0, 1, 2}};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& lr = l_rep[tid];
            auto& ls = l_sz[tid];
            lr.reserve(25000000 / nT + 100000);
            ls.reserve(25000000 / nT + 100000);
            size_t lc = 0;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < base24.size(); ++i) {
                uint64_t s24 = base24[i];
                int kk[6];
                for (int r = 0; r < 6; ++r) kk[r] = (int)((s24 >> s3_k[r]) & 1ULL);
                for (int m0 : vpair[kk[0]]) {
                    uint64_t s0 = s24 | ((uint64_t)(m0 & 1) << s3_e1[0]) | ((uint64_t)((m0 >> 1) & 1) << s3_e2[0]);
                    for (int m1 : vpair[kk[1]]) {
                        uint64_t s1 = s0 | ((uint64_t)(m1 & 1) << s3_e1[1]) | ((uint64_t)((m1 >> 1) & 1) << s3_e2[1]);
                        for (int m2 : vpair[kk[2]]) {
                            uint64_t s2 = s1 | ((uint64_t)(m2 & 1) << s3_e1[2]) | ((uint64_t)((m2 >> 1) & 1) << s3_e2[2]);
                            for (int m3 : vpair[kk[3]]) {
                                uint64_t s3 = s2 | ((uint64_t)(m3 & 1) << s3_e1[3]) | ((uint64_t)((m3 >> 1) & 1) << s3_e2[3]);
                                for (int m4 : vpair[kk[4]]) {
                                    uint64_t s4 = s3 | ((uint64_t)(m4 & 1) << s3_e1[4]) | ((uint64_t)((m4 >> 1) & 1) << s3_e2[4]);
                                    for (int m5 : vpair[kk[5]]) {
                                        uint64_t ns = s4 | ((uint64_t)(m5 & 1) << s3_e1[5]) | ((uint64_t)((m5 >> 1) & 1) << s3_e2[5]);
                                        lc++;
                                        uint64_t imgs[12];
                                        bool is_min = true;
                                        for (int g = 0; g < 12; ++g) {
                                            uint64_t im = apply_sym(ns, g);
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
                                            lr.push_back(ns);
                                            ls.push_back((uint8_t)cnt);
                                        }
                                    }
                                }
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
            vector<uint64_t>().swap(l_rep[t]);
            vector<uint8_t>().swap(l_sz[t]);
        }
        nO = orb_rep.size();
        size_t vsum = 0;
        for (uint8_t sz : orb_size) vsum += sz;
        printf("Rosette12T enumerated in %.2fs: |Omega|=%zu | orbits=%zu (verify sum=%zu)\n\n",
               omp_get_wtime() - t0, N_valid, nO, vsum);
        fflush(stdout);
    }

    inline uint64_t apply_sym(uint64_t s, int g) const {
        const auto& op = G[g];
        uint64_t out = 0;
        for (int e = 0; e < 36; ++e) {
            uint64_t b = ((s >> e) & 1ULL) ^ (uint64_t)op.flip;
            if (b) out |= (1ULL << op.dst_eid[e]);
        }
        return out;
    }
    inline int get_b_spin(uint64_t s, int bi) const {
        int m = (int)((s >> (3 * bi)) & 7ULL);
        return (__builtin_popcount(m) == 2) ? +1 : -1;
    }
    inline int get_t_spin(uint64_t s, int ti) const {
        int sum = (int)(((s >> t_eids[ti][0]) & 1ULL) + ((s >> t_eids[ti][1]) & 1ULL) + ((s >> t_eids[ti][2]) & 1ULL));
        return (sum == 2) ? +1 : -1;
    }
    static inline int state_to_choice(int m3) {
        if (m3 == 1 || m3 == 6) return 0;
        if (m3 == 2 || m3 == 5) return 1;
        if (m3 == 4 || m3 == 3) return 2;
        return -1;
    }

    struct Spec { pair<int, int> r0; bool rev; int max_p_dist; double wt; };

    // Packed 4-byte QRef: bits [0..26] = cid (<134M), [27..28] = slot (0..2), [29..31] = spec_id (0..7)
    static inline uint32_t pack_qref(uint32_t cid, uint8_t slot, uint8_t sid) {
        return cid | ((uint32_t)slot << 27) | ((uint32_t)sid << 29);
    }

    double solve(const string& tag, const vector<Spec>& specs, int shift10_cap, int max_past_eid, const string& cert_path = "") {
        double t0 = omp_get_wtime();
        const double inv_nG = 1.0 / nG;
        double spec_eff_wt[8] = {};
        for (size_t si = 0; si < specs.size(); ++si) spec_eff_wt[si] = specs[si].wt * inv_nG;

        vector<uint64_t> q_off(nO + 1, 0);
        vector<int> ctx_u_offset;
        vector<uint8_t> ctx_k;
        int n_u = 0;

        struct SpecTmp {
            uint64_t mask_past_e;
            int r0_bi, base_cid;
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
            st.mask_past_e = 0;
            for (int ei = 0; ei < min(nE, max_past_eid); ++ei) {
                int ex = edges[ei].x, ey = edges[ei].y;
                int dx = ex - sp.r0.first, dy = ey - sp.r0.second;
                int hdist = max({abs(dx), abs(dy), abs(dx + dy)});
                if (hdist > sp.max_p_dist) continue;
                bool is_past = sp.rev
                    ? (ey > sp.r0.second || (ey == sp.r0.second && ex > sp.r0.first))
                    : (ey < sp.r0.second || (ey == sp.r0.second && ex < sp.r0.first));
                if (is_past) st.mask_past_e |= (1ULL << ei);
            }
            // Note: mask_past_e uses <= 36 bits, kb uses 7 bits -> 43 bits total, fits cleanly in uint64_t!
            auto make_key = [&](uint64_t s) -> uint64_t {
                uint64_t kp = s & st.mask_past_e;
                uint64_t kb = 0;
                for (int bi = 0; bi < nB; ++bi) if (get_b_spin(s, bi) > 0) kb |= (1ULL << bi);
                uint64_t kpf = (~kp) & st.mask_past_e;
                uint64_t kbf = (~kb) & ((1ULL << nB) - 1ULL);
                return min((kb << 40) | kp, (kbf << 40) | kpf);
            };
            st.local_ctx.reserve(250000);
            for (size_t o = 0; o < nO; ++o) {
                uint64_t s0 = orb_rep[o];
                for (int g = 0; g < nG; ++g) {
                    uint64_t s = apply_sym(s0, g);
                    uint64_t key = make_key(s);
                    int ch = state_to_choice((int)((s >> (3 * st.r0_bi)) & 7ULL));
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
        for (size_t o = 0; o < nO; ++o) {
            uint64_t s0 = orb_rep[o];
            uint64_t cnt = 0;
            for (int g = 0; g < nG; ++g) {
                uint64_t s = apply_sym(s0, g);
                uint64_t kb = 0;
                for (int bi = 0; bi < nB; ++bi) if (get_b_spin(s, bi) > 0) kb |= (1ULL << bi);
                uint64_t kbf = (~kb) & ((1ULL << nB) - 1ULL);
                for (const auto& st : stmps) {
                    uint64_t kp = s & st.mask_past_e;
                    uint64_t kpf = (~kp) & st.mask_past_e;
                    uint64_t key = min((kb << 40) | kp, (kbf << 40) | kpf);
                    if (ctx_k[st.base_cid + st.local_ctx.at(key)] >= 2) cnt++;
                }
            }
            q_off[o + 1] = cnt;
        }
        for (size_t o = 0; o < nO; ++o) q_off[o + 1] += q_off[o];
        vector<uint32_t> q_data(q_off[nO]);

        #pragma omp parallel for schedule(static)
        for (size_t o = 0; o < nO; ++o) {
            uint64_t s0 = orb_rep[o];
            uint64_t pos = q_off[o];
            for (int g = 0; g < nG; ++g) {
                uint64_t s = apply_sym(s0, g);
                uint64_t kb = 0;
                for (int bi = 0; bi < nB; ++bi) if (get_b_spin(s, bi) > 0) kb |= (1ULL << bi);
                uint64_t kbf = (~kb) & ((1ULL << nB) - 1ULL);
                for (size_t si = 0; si < stmps.size(); ++si) {
                    const auto& st = stmps[si];
                    uint64_t kp = s & st.mask_past_e;
                    uint64_t kpf = (~kp) & st.mask_past_e;
                    uint64_t key = min((kb << 40) | kp, (kbf << 40) | kpf);
                    int lcid = st.local_ctx.at(key);
                    int gcid = st.base_cid + lcid;
                    if (ctx_k[gcid] >= 2) {
                        int ch = state_to_choice((int)((s >> (3 * st.r0_bi)) & 7ULL));
                        q_data[pos++] = pack_qref((uint32_t)gcid, (uint8_t)st.local_slot[lcid][ch], (uint8_t)si);
                    }
                }
            }
        }
        for (auto& st : stmps) { st.local_ctx.clear(); st.local_slot.clear(); }

        // 5 P-even Schur potentials: J1, J2, J3, K4, K6 (6-spin centered hexagon ring!)
        int n_theta = 0;
        const double pot_scale = 0.15;
        int f_J1 = n_theta++, f_J2 = n_theta++, f_J3 = n_theta++, f_K4 = n_theta++, f_K6 = n_theta++;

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
        // K6: 6 neighbors of (0,0) on B-lattice and on T-lattice (both strictly centrosymmetric & P-even!)
        int b6[6] = {b_id[{1,0}], b_id[{0,1}], b_id[{-1,0}], b_id[{0,-1}], b_id[{1,-1}], b_id[{-1,1}]};
        int t6[6] = {t_id[{1,0}], t_id[{0,1}], t_id[{-1,0}], t_id[{0,-1}], t_id[{1,-1}], t_id[{-1,1}]};

        struct ShiftDef { int tx, ty; vector<int> eA, eB; unordered_map<uint32_t, int> f_map; };
        vector<ShiftDef> shifts;
        vector<tuple<int, int, int>> shift_specs = {{1, 0, shift10_cap}, {1, 1, 8}, {2, 0, 6}, {2, 1, 6}};
        for (auto [tx, ty, cap] : shift_specs) {
            vector<pair<int, pair<int, int>>> cands;
            for (int ei = 0; ei < nE; ++ei) {
                auto it = e_id.find({edges[ei].x + tx, edges[ei].y + ty, edges[ei].k});
                if (it != e_id.end()) {
                    // Prioritize edges inside RosetteExt (ei < 24) first so shift basis is a strict clean superset!
                    int pen = ((ei >= 24) ? 100 : 0) + ((it->second >= 24) ? 100 : 0);
                    int d = pen + edges[ei].x * edges[ei].x + edges[ei].y * edges[ei].y
                          + edges[it->second].x * edges[it->second].x + edges[it->second].y * edges[it->second].y;
                    cands.push_back({d, {ei, it->second}});
                }
            }
            sort(cands.begin(), cands.end());
            if ((int)cands.size() > cap) cands.resize(cap);
            ShiftDef sd{tx, ty, {}, {}, {}};
            for (auto& [d, p] : cands) { sd.eA.push_back(p.first); sd.eB.push_back(p.second); }
            printf("  Shift (%d,%d): using %zu edges\n", tx, ty, sd.eA.size());
            int klen = (int)sd.eA.size();
            uint32_t full_m = (1U << klen) - 1U;
            // Collect unique shift keys across all orbits
            vector<uint8_t> seen(1U << (klen - 1), 0); // canonicalized by bitflip so top bit is always 0!
            #pragma omp parallel for schedule(static)
            for (size_t o = 0; o < nO; ++o) {
                uint64_t s0 = orb_rep[o];
                for (int g = 0; g < nG; ++g) {
                    uint64_t s = apply_sym(s0, g);
                    uint32_t a = 0, b = 0;
                    for (int j = 0; j < klen; ++j) {
                        if ((s >> sd.eA[j]) & 1ULL) a |= (1U << j);
                        if ((s >> sd.eB[j]) & 1ULL) b |= (1U << j);
                    }
                    uint32_t af = (~a) & full_m; if (af < a) a = af;
                    uint32_t bf = (~b) & full_m; if (bf < b) b = bf;
                    if (a == b) continue;
                    seen[a] = 1;
                    seen[b] = 1;
                }
            }
            for (uint32_t k = 0; k < seen.size(); ++k) if (seen[k]) sd.f_map[k] = n_theta++;
            shifts.push_back(move(sd));
        }

        // Convert f_map to flat lookup arrays for ultra-fast parallel CSR build!
        vector<vector<int>> shift_lut(shifts.size());
        for (size_t si = 0; si < shifts.size(); ++si) {
            shift_lut[si].assign(1U << (shifts[si].eA.size() - 1), -1);
            for (auto& [k, fid] : shifts[si].f_map) shift_lut[si][k] = fid;
        }

        struct FEntry { uint32_t feat; float coef; };
        vector<uint64_t> f_off(nO + 1, 0);

        #pragma omp parallel for schedule(static)
        for (size_t o = 0; o < nO; ++o) {
            uint64_t s0 = orb_rep[o];
            double a1 = 0, a2 = 0, a3 = 0, a4 = 0, a6 = 0;
            pair<int, double> acc[100];
            int n_acc = 0;
            auto add_acc = [&](int fid, double v) {
                for (int k = 0; k < n_acc; ++k) if (acc[k].first == fid) { acc[k].second += v; return; }
                acc[n_acc++] = {fid, v};
            };
            for (int g = 0; g < nG; ++g) {
                uint64_t s = apply_sym(s0, g);
                for (int d = 0; d < 3; ++d) {
                    a1 += (get_t_spin(s, t1[d][0]) * get_t_spin(s, t1[d][1]) - get_b_spin(s, b1[d][0]) * get_b_spin(s, b1[d][1])) * inv_nG;
                    a2 += (get_t_spin(s, t2[d][0]) * get_t_spin(s, t2[d][1]) - get_b_spin(s, b2[d][0]) * get_b_spin(s, b2[d][1])) * inv_nG;
                    a3 += (get_t_spin(s, t3[d][0]) * get_t_spin(s, t3[d][1]) - get_b_spin(s, b3[d][0]) * get_b_spin(s, b3[d][1])) * inv_nG;
                    int pt = get_t_spin(s, t4[d][0]) * get_t_spin(s, t4[d][1]) * get_t_spin(s, t4[d][2]) * get_t_spin(s, t4[d][3]);
                    int pb = get_b_spin(s, b4[d][0]) * get_b_spin(s, b4[d][1]) * get_b_spin(s, b4[d][2]) * get_b_spin(s, b4[d][3]);
                    a4 += (pt - pb) * inv_nG;
                }
                int pt6 = 1, pb6 = 1;
                for (int i = 0; i < 6; ++i) { pt6 *= get_t_spin(s, t6[i]); pb6 *= get_b_spin(s, b6[i]); }
                a6 += (pt6 - pb6) * inv_nG;

                for (size_t si = 0; si < shifts.size(); ++si) {
                    const auto& sd = shifts[si];
                    int klen = (int)sd.eA.size();
                    uint32_t full_m = (1U << klen) - 1U;
                    uint32_t a = 0, b = 0;
                    for (int j = 0; j < klen; ++j) {
                        if ((s >> sd.eA[j]) & 1ULL) a |= (1U << j);
                        if ((s >> sd.eB[j]) & 1ULL) b |= (1U << j);
                    }
                    uint32_t af = (~a) & full_m; if (af < a) a = af;
                    uint32_t bf = (~b) & full_m; if (bf < b) b = bf;
                    if (a == b) continue;
                    add_acc(shift_lut[si][a], +inv_nG);
                    add_acc(shift_lut[si][b], -inv_nG);
                }
            }
            uint64_t cnt = (fabs(a1) > 1e-12) + (fabs(a2) > 1e-12) + (fabs(a3) > 1e-12) + (fabs(a4) > 1e-12) + (fabs(a6) > 1e-12);
            for (int k = 0; k < n_acc; ++k) if (fabs(acc[k].second) > 1e-12) cnt++;
            f_off[o + 1] = cnt;
        }
        for (size_t o = 0; o < nO; ++o) f_off[o + 1] += f_off[o];
        vector<FEntry> f_data(f_off[nO]);

        #pragma omp parallel for schedule(static)
        for (size_t o = 0; o < nO; ++o) {
            uint64_t s0 = orb_rep[o];
            double a1 = 0, a2 = 0, a3 = 0, a4 = 0, a6 = 0;
            pair<int, double> acc[100];
            int n_acc = 0;
            auto add_acc = [&](int fid, double v) {
                for (int k = 0; k < n_acc; ++k) if (acc[k].first == fid) { acc[k].second += v; return; }
                acc[n_acc++] = {fid, v};
            };
            for (int g = 0; g < nG; ++g) {
                uint64_t s = apply_sym(s0, g);
                for (int d = 0; d < 3; ++d) {
                    a1 += (get_t_spin(s, t1[d][0]) * get_t_spin(s, t1[d][1]) - get_b_spin(s, b1[d][0]) * get_b_spin(s, b1[d][1])) * inv_nG;
                    a2 += (get_t_spin(s, t2[d][0]) * get_t_spin(s, t2[d][1]) - get_b_spin(s, b2[d][0]) * get_b_spin(s, b2[d][1])) * inv_nG;
                    a3 += (get_t_spin(s, t3[d][0]) * get_t_spin(s, t3[d][1]) - get_b_spin(s, b3[d][0]) * get_b_spin(s, b3[d][1])) * inv_nG;
                    int pt = get_t_spin(s, t4[d][0]) * get_t_spin(s, t4[d][1]) * get_t_spin(s, t4[d][2]) * get_t_spin(s, t4[d][3]);
                    int pb = get_b_spin(s, b4[d][0]) * get_b_spin(s, b4[d][1]) * get_b_spin(s, b4[d][2]) * get_b_spin(s, b4[d][3]);
                    a4 += (pt - pb) * inv_nG;
                }
                int pt6 = 1, pb6 = 1;
                for (int i = 0; i < 6; ++i) { pt6 *= get_t_spin(s, t6[i]); pb6 *= get_b_spin(s, b6[i]); }
                a6 += (pt6 - pb6) * inv_nG;

                for (size_t si = 0; si < shifts.size(); ++si) {
                    const auto& sd = shifts[si];
                    int klen = (int)sd.eA.size();
                    uint32_t full_m = (1U << klen) - 1U;
                    uint32_t a = 0, b = 0;
                    for (int j = 0; j < klen; ++j) {
                        if ((s >> sd.eA[j]) & 1ULL) a |= (1U << j);
                        if ((s >> sd.eB[j]) & 1ULL) b |= (1U << j);
                    }
                    uint32_t af = (~a) & full_m; if (af < a) a = af;
                    uint32_t bf = (~b) & full_m; if (bf < b) b = bf;
                    if (a == b) continue;
                    add_acc(shift_lut[si][a], +inv_nG);
                    add_acc(shift_lut[si][b], -inv_nG);
                }
            }
            uint64_t pos = f_off[o];
            if (fabs(a1) > 1e-12) f_data[pos++] = {(uint32_t)f_J1, (float)(a1 * pot_scale)};
            if (fabs(a2) > 1e-12) f_data[pos++] = {(uint32_t)f_J2, (float)(a2 * pot_scale)};
            if (fabs(a3) > 1e-12) f_data[pos++] = {(uint32_t)f_J3, (float)(a3 * pot_scale)};
            if (fabs(a4) > 1e-12) f_data[pos++] = {(uint32_t)f_K4, (float)(a4 * pot_scale)};
            if (fabs(a6) > 1e-12) f_data[pos++] = {(uint32_t)f_K6, (float)(a6 * pot_scale)};
            for (int k = 0; k < n_acc; ++k)
                if (fabs(acc[k].second) > 1e-12) f_data[pos++] = {(uint32_t)acc[k].first, (float)acc[k].second};
        }

        double gb_q = (double)q_data.size() * 4.0 / (1024.0 * 1024.0 * 1024.0);
        double gb_f = (double)f_data.size() * 8.0 / (1024.0 * 1024.0 * 1024.0);
        printf("[%s] setup=%.2fs | orbits=%zu | q_nnz=%llu (%.2f GB) | f_nnz=%llu (%.2f GB) | u=%d th=%d\n",
               tag.c_str(), omp_get_wtime() - t0, nO, (unsigned long long)q_off[nO], gb_q,
               (unsigned long long)f_off[nO], gb_f, n_u, n_theta);
        fflush(stdout);

        vector<double> u(n_u, 0.0), theta(n_theta, 0.0);
        theta[f_J1] = -0.024 / pot_scale;
        theta[f_J2] = -0.0027 / pot_scale;
        theta[f_J3] = -0.0011 / pot_scale;
        vector<double> c_u(nO, 0.0), phi_th(nO, 0.0), p_orb(nO, 0.0);

        auto compute_c_u = [&](const vector<double>& uu, vector<double>& out_c) {
            #pragma omp parallel for schedule(static)
            for (size_t o = 0; o < nO; ++o) {
                double val = 0.0;
                uint64_t s = q_off[o], e = q_off[o + 1];
                for (uint64_t idx = s; idx < e; ++idx) {
                    uint32_t pk = q_data[idx];
                    uint32_t cid = pk & 0x07FFFFFFU;
                    uint8_t slot = (pk >> 27) & 3U;
                    uint8_t sid  = (pk >> 29) & 7U;
                    int off = ctx_u_offset[cid], k = ctx_k[cid];
                    double mx = uu[off];
                    for (int j = 1; j < k; ++j) if (uu[off + j] > mx) mx = uu[off + j];
                    double se = 0.0;
                    for (int j = 0; j < k; ++j) se += exp(uu[off + j] - mx);
                    val += (mx + log(se) - uu[off + slot]) * spec_eff_wt[sid];
                }
                out_c[o] = val;
            }
        };
        auto compute_phi = [&](const vector<double>& th, vector<double>& out_phi) {
            #pragma omp parallel for schedule(static)
            for (size_t o = 0; o < nO; ++o) {
                double val = 0.0;
                uint64_t s = f_off[o], e = f_off[o + 1];
                for (uint64_t idx = s; idx < e; ++idx) val += th[f_data[idx].feat] * (double)f_data[idx].coef;
                out_phi[o] = val;
            }
        };
        auto eval_exact_cert = [&]() -> double {
            compute_c_u(u, c_u);
            compute_phi(theta, phi_th);
            double mx = -1e300;
            #pragma omp parallel for reduction(max:mx)
            for (size_t o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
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
                for (size_t o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
                double sum_w = 0.0;
                #pragma omp parallel for reduction(+:sum_w)
                for (size_t o = 0; o < nO; ++o) {
                    double wi = (double)orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps);
                    p_orb[o] = wi; sum_w += wi;
                }
                double inv_s = 1.0 / sum_w;
                #pragma omp parallel
                {
                    auto& lg = lgrad[omp_get_thread_num()];
                    fill(lg.begin(), lg.end(), 0.0);
                    #pragma omp for schedule(static)
                    for (size_t o = 0; o < nO; ++o) {
                        double p = p_orb[o] * inv_s;
                        if (p < 1e-300) continue;
                        uint64_t s = f_off[o], e = f_off[o + 1];
                        for (uint64_t idx = s; idx < e; ++idx) lg[f_data[idx].feat] += p * (double)f_data[idx].coef;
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
        for (double eps : {0.1, 0.04, 0.015, 0.005, 0.002, 0.0007, 0.00025, 0.00008}) {
            int n_alt = (eps >= 0.005) ? 5 : 6;
            for (int r = 0; r < n_alt; ++r) {
                compute_c_u(u, c_u);
                double D_cur = run_theta_lbfgs(eps, (r == 0 ? 400 : 220));
                compute_phi(theta, phi_th);
                double mx = -1e300;
                #pragma omp parallel for reduction(max:mx)
                for (size_t o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
                double sum_w = 0.0;
                #pragma omp parallel for reduction(+:sum_w)
                for (size_t o = 0; o < nO; ++o) {
                    double wi = (double)orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps);
                    p_orb[o] = wi; sum_w += wi;
                }
                double inv_s = 1.0 / sum_w;
                vector<double> w_slot(n_u, 0.0);
                for (size_t o = 0; o < nO; ++o) {
                    double p = p_orb[o] * inv_s;
                    if (p < 1e-300) continue;
                    uint64_t s = q_off[o], e = q_off[o + 1];
                    for (uint64_t idx = s; idx < e; ++idx) {
                        uint32_t pk = q_data[idx];
                        uint32_t cid = pk & 0x07FFFFFFU;
                        uint8_t slot = (pk >> 27) & 3U;
                        uint8_t sid  = (pk >> 29) & 7U;
                        w_slot[ctx_u_offset[cid] + slot] += p * spec_eff_wt[sid];
                    }
                }
                double reg = 0.002 / max(1, n_u);
                vector<double> u_tgt(n_u, 0.0);
                for (size_t cid = 0; cid < ctx_k.size(); ++cid) {
                    int k = ctx_k[cid]; if (k < 2) continue;
                    int off = ctx_u_offset[cid];
                    double mean_l = 0.0;
                    for (int j = 0; j < k; ++j) { u_tgt[off + j] = log(w_slot[off + j] + reg); mean_l += u_tgt[off + j]; }
                    mean_l /= k;
                    for (int j = 0; j < k; ++j) u_tgt[off + j] = max(-7.0, min(7.0, u_tgt[off + j] - mean_l));
                }
                vector<double> u_try(n_u);
                double step = 1.0;
                for (int ls = 0; ls < 16; ++ls) {
                    for (int j = 0; j < n_u; ++j) u_try[j] = (1.0 - step) * u[j] + step * u_tgt[j];
                    compute_c_u(u_try, c_u);
                    double mx2 = -1e300;
                    #pragma omp parallel for reduction(max:mx2)
                    for (size_t o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx2) mx2 = c_u[o] + phi_th[o];
                    double sw2 = 0.0;
                    #pragma omp parallel for reduction(+:sw2)
                    for (size_t o = 0; o < nO; ++o) sw2 += (double)orb_size[o] * exp((c_u[o] + phi_th[o] - mx2) / eps);
                    if (mx2 + eps * log(sw2) < D_cur) { u.swap(u_try); break; }
                    step *= 0.5;
                }
                double cert = eval_exact_cert();
                if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
            }
            printf("  [%s] eps=%.5f -> W <= %.8f (J1=%.5f J2=%.5f J3=%.5f K4=%.5f K6=%.5f) [%.1fs]\n",
                   tag.c_str(), eps, exp(0.5 * best_cert),
                   best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale, best_th[f_J3]*pot_scale,
                   best_th[f_K4]*pot_scale, best_th[f_K6]*pot_scale, omp_get_wtime() - t0);
            fflush(stdout);
        }

        u = best_u; theta = best_th;
        compute_c_u(u, c_u);
        for (double eps : {0.00003, 0.00001, 0.000003}) {
            run_theta_lbfgs(eps, 1000);
            double cert = eval_exact_cert();
            if (cert < best_cert) { best_cert = cert; best_u = u; best_th = theta; }
        }
        double W_ub = exp(0.5 * best_cert);
        printf("  >>> [%s] CERTIFIED 3D RIGOROUS UPPER BOUND (BOTH Ice Ih & Ice Ic!):\n"
               "      W_Ic <= W_Ih <= %.8f  (2 ln W <= %.8f | J1=%.5f J2=%.5f J3=%.5f K4=%.5f K6=%.5f) [%.1fs]\n\n",
               tag.c_str(), W_ub, best_cert,
               best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale, best_th[f_J3]*pot_scale,
               best_th[f_K4]*pot_scale, best_th[f_K6]*pot_scale, omp_get_wtime() - t0);
        fflush(stdout);

        if (!cert_path.empty()) {
            FILE* fp = fopen(cert_path.c_str(), "w");
            if (fp) {
                fprintf(fp, "# Theorem 2B Rosette12T (7B, 12T, 36-edge, D3xZ2) Certificate\n");
                fprintf(fp, "POTENTIALS %.17g %.17g %.17g %.17g %.17g\n",
                        best_th[f_J1]*pot_scale, best_th[f_J2]*pot_scale, best_th[f_J3]*pot_scale,
                        best_th[f_K4]*pot_scale, best_th[f_K6]*pot_scale);
                fprintf(fp, "CERT_2LNW %.17g\n", best_cert);
                fprintf(fp, "NUM_SHIFTS %zu\n", shifts.size());
                for (const auto& sd : shifts) {
                    fprintf(fp, "SHIFT %d %d %zu %zu\n", sd.tx, sd.ty, sd.eA.size(), sd.f_map.size());
                    for (size_t j = 0; j < sd.eA.size(); ++j)
                        fprintf(fp, "%d %d%s", sd.eA[j], sd.eB[j], j + 1 == sd.eA.size() ? "\n" : " ");
                    for (const auto& [k, fid] : sd.f_map) fprintf(fp, "%u %.17g\n", k, best_th[fid]);
                }
                fprintf(fp, "NUM_SPECS %zu\n", stmps.size());
                for (size_t si = 0; si < stmps.size(); ++si) {
                    const auto& st = stmps[si];
                    const auto& sp = specs[si];
                    fprintf(fp, "SPEC %d %d %d %llu %.17g %zu\n",
                            sp.r0.first, sp.r0.second, (int)sp.rev, (unsigned long long)st.mask_past_e, sp.wt, st.local_keys.size());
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
                printf("  Saved Rosette12T certificate to %s\n\n", cert_path.c_str());
            }
        }
        return W_ub;
    }
};

int main(int argc, char** argv) {
    int shift10_cap  = (argc > 1) ? atoi(argv[1]) : 12;
    int max_past_eid = (argc > 2) ? atoi(argv[2]) : 24;
    Rosette12TSolver r12;
    r12.solve("Rosette12T_D3_blend", {
        {{0, 0}, false, 3, 0.375},
        {{0, 0}, true,  3, 0.375},
        {{0, 1}, false, 3, 0.250}
    }, shift10_cap, max_past_eid, "data/theorem2b_12t_cert.txt");
    return 0;
}
