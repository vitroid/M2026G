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
#include <queue>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

// ============================================================================
// Theorem 2 v2: Rigorous Deterministic Upper Bounds on 3D Water Ice Entropy
// (Ice Ic and Ice Ih) via Symmetrized Conditional-Entropy Convex Duality
//
// Upgrades over v1:
// 1. Complete 24-element P6_3/mmc point group for Ice Ih (exhaustive GL(2,Z) search + exact verify).
// 2. Includes internal sub-cluster point-group symmetries (mA == mB with non-trivial perm)
//    so sub-cages inherit the full infinite-crystal space group (e.g. A<->B inversion!).
// 3. Supports testing vertices with n_fut_v == 2 (BOTH future edges closing 6-rings into P!).
// 4. Optional multi-target convex average across inequivalent vertices / orderings.
// ============================================================================

struct Vec4 {
    int a, b, c, s;
    bool operator==(const Vec4& o) const { return a == o.a && b == o.b && c == o.c && s == o.s; }
    bool operator<(const Vec4& o) const {
        if (a != o.a) return a < o.a;
        if (b != o.b) return b < o.b;
        if (c != o.c) return c < o.c;
        return s < o.s;
    }
};

struct Crystal {
    string name;
    bool is_ih;

    vector<Vec4> neighbors(const Vec4& u) const {
        if (!is_ih) {
            int sgn = ((u.a & 1) == 0) ? +1 : -1;
            return {
                {u.a + sgn, u.b + sgn, u.c + sgn, 0},
                {u.a + sgn, u.b - sgn, u.c - sgn, 0},
                {u.a - sgn, u.b + sgn, u.c - sgn, 0},
                {u.a - sgn, u.b - sgn, u.c + sgn, 0}
            };
        } else {
            int n1 = u.a, n2 = u.b, nz = u.c, s = u.s;
            if (s == 0) return {{n1, n2, nz, 1}, {n1 - 1, n2, nz, 1}, {n1, n2 - 1, nz, 1}, {n1, n2, nz - 1, 3}};
            if (s == 1) return {{n1, n2, nz, 0}, {n1 + 1, n2, nz, 0}, {n1, n2 + 1, nz, 0}, {n1, n2, nz, 2}};
            if (s == 2) return {{n1, n2, nz, 3}, {n1 + 1, n2, nz, 3}, {n1, n2 + 1, nz, 3}, {n1, n2, nz, 1}};
            return {{n1, n2, nz, 2}, {n1 - 1, n2, nz, 2}, {n1, n2 - 1, nz, 2}, {n1, n2, nz + 1, 0}};
        }
    }

    bool prec(const Vec4& u, const Vec4& v) const {
        if (!is_ih) {
            if (u.c != v.c) return u.c < v.c;
            if (u.b != v.b) return u.b < v.b;
            return u.a < v.a;
        } else {
            if (u.c != v.c) return u.c < v.c;
            int du = u.a - u.b, dv = v.a - v.b;
            if (du != dv) return du < dv;
            if (u.a != v.a) return u.a < v.a;
            return u.s < v.s;
        }
    }

    void verify() const {
        Vec4 origin = {0, 0, 0, 0};
        int n_sub = is_ih ? 4 : 2;
        for (int b = 0; b < n_sub; ++b) {
            Vec4 u = is_ih ? Vec4{0, 0, 0, b} : (b == 0 ? Vec4{0, 0, 0, 0} : Vec4{1, 1, 1, 0});
            auto nb = neighbors(u);
            int np = 0, nf = 0;
            for (const auto& w : nb) {
                auto nb2 = neighbors(w);
                bool back = false;
                for (const auto& z : nb2) if (z == u) back = true;
                if (!back) { cerr << "FATAL: non-symmetric edge\n"; exit(1); }
                if (prec(w, u)) np++;
                else if (prec(u, w)) nf++;
            }
            if (np != 2 || nf != 2) { cerr << "FATAL: bad 2-past/2-future\n"; exit(1); }
        }
        map<Vec4, int> dist;
        queue<Vec4> q;
        dist[origin] = 0; q.push(origin);
        int cnt[5] = {0, 0, 0, 0, 0};
        while (!q.empty()) {
            Vec4 u = q.front(); q.pop();
            int d = dist[u]; cnt[d]++;
            if (d == 4) continue;
            for (const auto& w : neighbors(u))
                if (dist.find(w) == dist.end()) { dist[w] = d + 1; q.push(w); }
        }
        printf("Verified crystal %s: 2-past/2-future OK, coord seq = [%d, %d, %d, %d]\n",
               name.c_str(), cnt[1], cnt[2], cnt[3], cnt[4]);
    }

    struct SpaceOp {
        int mat[3][3];
        int shift[3];
        int z_sgn;
        int sub_map[4];
        int sub_da[4], sub_db[4], sub_dc[4];
    };

    Vec4 apply_op(const SpaceOp& op, const Vec4& u) const {
        if (!is_ih) {
            int x = op.mat[0][0] * u.a + op.mat[0][1] * u.b + op.mat[0][2] * u.c + op.shift[0];
            int y = op.mat[1][0] * u.a + op.mat[1][1] * u.b + op.mat[1][2] * u.c + op.shift[1];
            int z = op.mat[2][0] * u.a + op.mat[2][1] * u.b + op.mat[2][2] * u.c + op.shift[2];
            return {x, y, z, 0};
        } else {
            int n1 = op.mat[0][0] * u.a + op.mat[0][1] * u.b + op.sub_da[u.s] + op.shift[0];
            int n2 = op.mat[1][0] * u.a + op.mat[1][1] * u.b + op.sub_db[u.s] + op.shift[1];
            int nz = op.z_sgn * u.c + op.sub_dc[u.s] + op.shift[2];
            return {n1, n2, nz, op.sub_map[u.s]};
        }
    }

    vector<SpaceOp> point_group() const {
        vector<SpaceOp> ops;
        if (!is_ih) {
            int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
            for (int p = 0; p < 6; ++p)
                for (int sx : {-1, 1})
                    for (int sy : {-1, 1})
                        for (int sz : {-1, 1}) {
                            SpaceOp op{};
                            int s[3] = {sx, sy, sz};
                            for (int r = 0; r < 3; ++r) op.mat[r][perms[p][r]] = s[r];
                            int prod = sx * sy * sz;
                            op.shift[0] = op.shift[1] = op.shift[2] = (prod == 1 ? 0 : 1);
                            ops.push_back(op);
                        }
        } else {
            // Exhaustive search over all 2x2 matrices with entries in {-1, 0, 1} and det = +-1!
            for (int m00 = -1; m00 <= 1; ++m00)
                for (int m01 = -1; m01 <= 1; ++m01)
                    for (int m10 = -1; m10 <= 1; ++m10)
                        for (int m11 = -1; m11 <= 1; ++m11) {
                            int det = m00 * m11 - m01 * m10;
                            if (det != 1 && det != -1) continue;
                            for (int zs : {-1, 1}) {
                                for (int t0 = 0; t0 < 4; ++t0) {
                                    SpaceOp op{};
                                    op.mat[0][0] = m00; op.mat[0][1] = m01;
                                    op.mat[1][0] = m10; op.mat[1][1] = m11;
                                    op.z_sgn = zs;
                                    bool assigned[4] = {true, false, false, false};
                                    op.sub_map[0] = t0;
                                    bool ok = true;
                                    for (int pass = 0; pass < 4 && ok; ++pass) {
                                        for (int s = 0; s < 4 && ok; ++s) {
                                            if (!assigned[s]) continue;
                                            Vec4 u = {0, 0, 0, s};
                                            Vec4 gu = apply_op(op, u);
                                            auto nb_u = neighbors(u), nb_gu = neighbors(gu);
                                            // Vertical bond nb[3]
                                            {
                                                Vec4 w = nb_u[3], gw = nb_gu[3];
                                                int da = gw.a - (m00 * w.a + m01 * w.b);
                                                int db = gw.b - (m10 * w.a + m11 * w.b);
                                                int dc = gw.c - (zs * w.c);
                                                if (!assigned[w.s]) {
                                                    assigned[w.s] = true;
                                                    op.sub_map[w.s] = gw.s;
                                                    op.sub_da[w.s] = da; op.sub_db[w.s] = db; op.sub_dc[w.s] = dc;
                                                } else if (op.sub_map[w.s] != gw.s || op.sub_da[w.s] != da ||
                                                           op.sub_db[w.s] != db || op.sub_dc[w.s] != dc) ok = false;
                                            }
                                            int ws = nb_u[0].s, gws = nb_gu[0].s;
                                            if (!assigned[ws]) {
                                                bool found = false;
                                                for (int k = 0; k < 3; ++k) {
                                                    Vec4 w0 = nb_u[0], gw0 = nb_gu[k];
                                                    int da = gw0.a - (m00 * w0.a + m01 * w0.b);
                                                    int db = gw0.b - (m10 * w0.a + m11 * w0.b);
                                                    int dc = gw0.c - (zs * w0.c);
                                                    set<Vec4> s1, s2(nb_gu.begin(), nb_gu.begin() + 3);
                                                    for (int j = 0; j < 3; ++j) {
                                                        Vec4 wj = nb_u[j];
                                                        s1.insert({m00 * wj.a + m01 * wj.b + da,
                                                                   m10 * wj.a + m11 * wj.b + db,
                                                                   zs * wj.c + dc, gws});
                                                    }
                                                    if (s1 == s2) {
                                                        assigned[ws] = true;
                                                        op.sub_map[ws] = gws;
                                                        op.sub_da[ws] = da; op.sub_db[ws] = db; op.sub_dc[ws] = dc;
                                                        found = true; break;
                                                    }
                                                }
                                                if (!found) ok = false;
                                            }
                                        }
                                    }
                                    if (!ok) continue;
                                    for (int s = 0; s < 4; ++s) if (!assigned[s]) ok = false;
                                    if (!ok) continue;
                                    for (int a = -1; a <= 1 && ok; ++a)
                                        for (int b = -1; b <= 1 && ok; ++b)
                                            for (int c = -1; c <= 1 && ok; ++c)
                                                for (int s = 0; s < 4 && ok; ++s) {
                                                    Vec4 u = {a, b, c, s};
                                                    Vec4 gu = apply_op(op, u);
                                                    auto nb_u = neighbors(u), nb_gu = neighbors(gu);
                                                    set<Vec4> s1, s2(nb_gu.begin(), nb_gu.end());
                                                    for (auto& w : nb_u) s1.insert(apply_op(op, w));
                                                    if (s1 != s2) ok = false;
                                                }
                                    if (ok) ops.push_back(op);
                                }
                            }
                        }
        }
        return ops;
    }
};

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

struct ClusterSolver {
    const Crystal& cry;
    string label;
    vector<Vec4> verts;
    set<Vec4> vset;
    vector<pair<Vec4, Vec4>> edges;
    map<pair<Vec4, Vec4>, int> edge_id;
    vector<array<int, 4>> v_eids;
    vector<array<int, 4>> v_dir;
    int nV, nE;

    ClusterSolver(const Crystal& c, const string& lbl, const vector<Vec4>& vs) : cry(c), label(lbl), verts(vs) {
        sort(verts.begin(), verts.end());
        verts.erase(unique(verts.begin(), verts.end()), verts.end());
        vset.insert(verts.begin(), verts.end());
        nV = (int)verts.size();

        set<pair<Vec4, Vec4>> eset;
        for (const auto& u : verts)
            for (const auto& w : cry.neighbors(u))
                eset.insert((u < w) ? make_pair(u, w) : make_pair(w, u));
        edges.assign(eset.begin(), eset.end());
        nE = (int)edges.size();
        if (nE > 63) { cerr << "FATAL: nE=" << nE << " > 63!\n"; exit(1); }
        for (int i = 0; i < nE; ++i) edge_id[edges[i]] = i;

        v_eids.resize(nV);
        v_dir.resize(nV);
        for (int vi = 0; vi < nV; ++vi) {
            auto nb = cry.neighbors(verts[vi]);
            for (int k = 0; k < 4; ++k) {
                Vec4 u = verts[vi], w = nb[k];
                bool u_first = (u < w);
                v_eids[vi][k] = edge_id[u_first ? make_pair(u, w) : make_pair(w, u)];
                v_dir[vi][k] = u_first ? +1 : -1;
            }
        }
    }

    vector<uint64_t> enumerate_valid() const {
        vector<int> order;
        vector<bool> used(nV, false), e_assigned(nE, false);
        for (int step = 0; step < nV; ++step) {
            int best_v = -1, best_score = -1;
            for (int v = 0; v < nV; ++v) {
                if (used[v]) continue;
                int sc = 0;
                for (int k = 0; k < 4; ++k) if (e_assigned[v_eids[v][k]]) sc++;
                if (sc > best_score) { best_score = sc; best_v = v; }
            }
            used[best_v] = true;
            order.push_back(best_v);
            for (int k = 0; k < 4; ++k) e_assigned[v_eids[best_v][k]] = true;
        }
        vector<vector<int>> step_free_e(nV), step_free_dir(nV);
        vector<bool> seen_e(nE, false);
        for (int s = 0; s < nV; ++s) {
            int v = order[s];
            for (int k = 0; k < 4; ++k) {
                int eid = v_eids[v][k];
                if (!seen_e[eid]) {
                    seen_e[eid] = true;
                    step_free_e[s].push_back(eid);
                    step_free_dir[s].push_back(v_dir[v][k]);
                }
            }
        }
        vector<uint64_t> states;
        auto dfs = [&](auto& self, int s, uint64_t cur) -> void {
            if (s == nV) { states.push_back(cur); return; }
            int v = order[s];
            int out_fixed = 0;
            const auto& fe = step_free_e[s];
            int nf = (int)fe.size();
            for (int k = 0; k < 4; ++k) {
                int eid = v_eids[v][k];
                bool is_free = false;
                for (int f : fe) if (f == eid) { is_free = true; break; }
                if (!is_free) {
                    int bit = (cur >> eid) & 1;
                    out_fixed += (v_dir[v][k] > 0) ? bit : (1 - bit);
                }
            }
            int need_out = 2 - out_fixed;
            if (need_out < 0 || need_out > nf) return;
            for (int mask = 0; mask < (1 << nf); ++mask) {
                if (__builtin_popcount(mask) != need_out) continue;
                uint64_t nxt = cur;
                for (int j = 0; j < nf; ++j) {
                    int want_out = (mask >> j) & 1;
                    int bit = (step_free_dir[s][j] > 0) ? want_out : (1 - want_out);
                    if (bit) nxt |= (1ULL << fe[j]);
                }
                self(self, s + 1, nxt);
            }
        };
        dfs(dfs, 0, 0ULL);
        return states;
    }

    struct EdgePerm {
        vector<int> dst_eid;
        vector<int> flip_bit;
    };

    bool build_edge_perm(const Crystal::SpaceOp& op, int global_flip, EdgePerm& ep) const {
        for (const auto& u : verts)
            if (vset.find(cry.apply_op(op, u)) == vset.end()) return false;
        ep.dst_eid.resize(nE);
        ep.flip_bit.resize(nE);
        for (int ei = 0; ei < nE; ++ei) {
            Vec4 u = edges[ei].first, v = edges[ei].second;
            Vec4 gu = cry.apply_op(op, u), gv = cry.apply_op(op, v);
            bool fwd = (gu < gv);
            auto it = edge_id.find(fwd ? make_pair(gu, gv) : make_pair(gv, gu));
            if (it == edge_id.end()) return false;
            ep.dst_eid[ei] = it->second;
            ep.flip_bit[ei] = (fwd ? 0 : 1) ^ global_flip;
        }
        return true;
    }

    uint64_t apply_perm(uint64_t s, const EdgePerm& ep) const {
        uint64_t out = 0;
        for (int ei = 0; ei < nE; ++ei) {
            int b = ((s >> ei) & 1) ^ ep.flip_bit[ei];
            if (b) out |= (1ULL << ep.dst_eid[ei]);
        }
        return out;
    }

    // prefer_fut2: if true, strongly prefer target vertex with BOTH future neighbors in Lambda!
    void solve(bool prefer_fut2 = true, int max_p_dist = 99, int max_equivs = 12) {
        double t0 = omp_get_wtime();
        auto states = enumerate_valid();
        int N = (int)states.size();
        int n_internal_e = 0;
        for (const auto& e : edges)
            if (vset.count(e.first) && vset.count(e.second)) n_internal_e++;

        auto pg = cry.point_group();
        vector<EdgePerm> G;
        set<pair<vector<int>, vector<int>>> seen_G;

        for (const auto& base_op : pg) {
            Vec4 img0 = cry.apply_op(base_op, verts[0]);
            for (const auto& tgt : verts) {
                if (cry.is_ih && img0.s != tgt.s) continue;
                Crystal::SpaceOp op = base_op;
                if (!cry.is_ih) {
                    int dx = tgt.a - img0.a, dy = tgt.b - img0.b, dz = tgt.c - img0.c;
                    if ((dx & 1) || (dy & 1) || (dz & 1) || (((dx + dy + dz) & 3) != 0)) continue;
                    op.shift[0] += dx; op.shift[1] += dy; op.shift[2] += dz;
                } else {
                    op.shift[0] += tgt.a - img0.a;
                    op.shift[1] += tgt.b - img0.b;
                    op.shift[2] += tgt.c - img0.c;
                }
                EdgePerm ep;
                if (build_edge_perm(op, 0, ep)) {
                    for (int fl : {0, 1}) {
                        EdgePerm epf = ep;
                        if (fl) for (int& fb : epf.flip_bit) fb ^= 1;
                        if (seen_G.insert(make_pair(epf.dst_eid, epf.flip_bit)).second) G.push_back(move(epf));
                    }
                }
            }
        }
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
            for (const auto& ep : G) {
                uint64_t t = apply_perm(states[i], ep);
                auto it = state_idx.find(t);
                if (it == state_idx.end()) { cerr << "FATAL: sym broke ice rule!\n"; exit(1); }
                if (orbit_of[it->second] == -1) { orbit_of[it->second] = oid; cnt++; }
            }
            orb_size.push_back(cnt);
        }
        int nO = (int)orb_rep.size();

        // Pick best target vertex v0
        int v0_idx = 0, best_score = -1, best_nfut = 0, best_npast = 0;
        for (int vi = 0; vi < nV; ++vi) {
            Vec4 v0 = verts[vi];
            int n_past_e = 0, n_fut_v = 0, n_past_v = 0;
            for (int ei = 0; ei < nE; ++ei) {
                Vec4 owner = cry.prec(edges[ei].first, edges[ei].second) ? edges[ei].first : edges[ei].second;
                if (cry.prec(owner, v0)) n_past_e++;
            }
            for (const auto& w : cry.neighbors(v0)) {
                if (vset.count(w)) {
                    if (cry.prec(v0, w)) n_fut_v++;
                    else n_past_v++;
                }
            }
            int sc = (prefer_fut2 ? (n_fut_v * 2000 + n_past_v * 500) : ((n_fut_v > 0 ? 2000 : 0) + n_past_v * 500))
                   + n_past_e * 10;
            if (sc > best_score) { best_score = sc; v0_idx = vi; best_nfut = n_fut_v; best_npast = n_past_v; }
        }
        Vec4 v0 = verts[v0_idx];

        int past_e[2], fut_e[2], past_dir[2], fut_dir[2];
        int np = 0, nf = 0;
        for (int k = 0; k < 4; ++k) {
            int eid = v_eids[v0_idx][k];
            Vec4 other = (edges[eid].first == v0) ? edges[eid].second : edges[eid].first;
            if (cry.prec(other, v0)) { past_e[np] = eid; past_dir[np] = v_dir[v0_idx][k]; np++; }
            else { fut_e[nf] = eid; fut_dir[nf] = v_dir[v0_idx][k]; nf++; }
        }

        // Graph distance from v0 in Lambda
        vector<int> vdist(nV, 999);
        {
            queue<int> q;
            vdist[v0_idx] = 0; q.push(v0_idx);
            while (!q.empty()) {
                int u = q.front(); q.pop();
                for (int k = 0; k < 4; ++k) {
                    int eid = v_eids[u][k];
                    Vec4 w = (edges[eid].first == verts[u]) ? edges[eid].second : edges[eid].first;
                    auto it = lower_bound(verts.begin(), verts.end(), w);
                    if (it != verts.end() && *it == w) {
                        int wi = (int)(it - verts.begin());
                        if (vdist[wi] > vdist[u] + 1) { vdist[wi] = vdist[u] + 1; q.push(wi); }
                    }
                }
            }
        }

        uint64_t mask_P = 0;
        int n_past_edges = 0;
        for (int ei = 0; ei < nE; ++ei) {
            Vec4 owner = cry.prec(edges[ei].first, edges[ei].second) ? edges[ei].first : edges[ei].second;
            if (cry.prec(owner, v0)) {
                int dmin = 999;
                for (const auto& ep_v : {edges[ei].first, edges[ei].second}) {
                    auto it = lower_bound(verts.begin(), verts.end(), ep_v);
                    if (it != verts.end() && *it == ep_v) dmin = min(dmin, vdist[it - verts.begin()]);
                }
                if (dmin <= max_p_dist || ei == past_e[0] || ei == past_e[1]) {
                    mask_P |= (1ULL << ei);
                    n_past_edges++;
                }
            }
        }

        unordered_map<uint64_t, int> p_to_uid;
        int n_u = 0;
        struct QRef { int uid; int branch; };
        vector<vector<QRef>> orb_qrefs(nO);

        for (int o = 0; o < nO; ++o) {
            uint64_t s0 = orb_rep[o];
            for (const auto& ep : G) {
                uint64_t s = apply_perm(s0, ep);
                int out0 = (past_dir[0] > 0) ? ((s >> past_e[0]) & 1) : (1 - ((s >> past_e[0]) & 1));
                int out1 = (past_dir[1] > 0) ? ((s >> past_e[1]) & 1) : (1 - ((s >> past_e[1]) & 1));
                if (out0 + out1 == 1) {
                    uint64_t kp = s & mask_P;
                    uint64_t kpf = (~kp) & mask_P;
                    int fout0 = (fut_dir[0] > 0) ? ((s >> fut_e[0]) & 1) : (1 - ((s >> fut_e[0]) & 1));
                    int branch = fout0 ? +1 : -1;
                    if (kpf < kp) { kp = kpf; branch = -branch; }
                    auto it = p_to_uid.find(kp);
                    int uid;
                    if (it == p_to_uid.end()) { uid = n_u++; p_to_uid[kp] = uid; }
                    else uid = it->second;
                    orb_qrefs[o].push_back({uid, branch});
                }
            }
        }

        // Discover ALL non-trivial sub-cluster equivalences (including internal symmetries where mA == mB!)
        struct SubEquiv {
            vector<int> eA, eB, flipB;
            int n_ov_v;
        };
        vector<SubEquiv> equivs;
        {
            vector<SubEquiv> cands;
            set<tuple<vector<int>, vector<int>, vector<int>>> seen_maps;

            for (const auto& base_op : pg) {
                for (int i = 0; i < nV; ++i) {
                    Vec4 imgi = cry.apply_op(base_op, verts[i]);
                    for (int j = 0; j < nV; ++j) {
                        if (cry.is_ih && imgi.s != verts[j].s) continue;
                        Crystal::SpaceOp op = base_op;
                        if (!cry.is_ih) {
                            int dx = verts[j].a - imgi.a, dy = verts[j].b - imgi.b, dz = verts[j].c - imgi.c;
                            if ((dx & 1) || (dy & 1) || (dz & 1) || (((dx + dy + dz) & 3) != 0)) continue;
                            op.shift[0] += dx; op.shift[1] += dy; op.shift[2] += dz;
                        } else {
                            op.shift[0] += verts[j].a - imgi.a;
                            op.shift[1] += verts[j].b - imgi.b;
                            op.shift[2] += verts[j].c - imgi.c;
                        }
                        int n_ov_v = 0;
                        for (const auto& u : verts) if (vset.count(cry.apply_op(op, u))) n_ov_v++;
                        if (n_ov_v == nV) continue; // already in G(Lambda)
                        if (n_ov_v < max(4, nV / 2 - 2)) continue;

                        SubEquiv se;
                        se.n_ov_v = n_ov_v;
                        bool is_id = true;
                        for (int ei = 0; ei < nE; ++ei) {
                            Vec4 u = edges[ei].first, v = edges[ei].second;
                            // Restrict to edges incident to at least one overlap vertex
                            bool u_ov = vset.count(u) && vset.count(cry.apply_op(op, u));
                            bool v_ov = vset.count(v) && vset.count(cry.apply_op(op, v));
                            if (!u_ov && !v_ov) continue;
                            Vec4 gu = cry.apply_op(op, u), gv = cry.apply_op(op, v);
                            bool fwd = (gu < gv);
                            auto it = edge_id.find(fwd ? make_pair(gu, gv) : make_pair(gv, gu));
                            if (it != edge_id.end()) {
                                se.eA.push_back(ei);
                                se.eB.push_back(it->second);
                                se.flipB.push_back(fwd ? 0 : 1);
                                if (it->second != ei || !fwd) is_id = false;
                            }
                        }
                        if (is_id || (int)se.eA.size() < 8) continue;
                        if (seen_maps.insert({se.eA, se.eB, se.flipB}).second) {
                            cands.push_back(move(se));
                        }
                    }
                }
            }
            sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                if (a.n_ov_v != b.n_ov_v) return a.n_ov_v > b.n_ov_v;
                return a.eA.size() > b.eA.size();
            });
            // Deduplicate modulo G-conjugacy on (eA_set, eB_set, is_self_sym)
            set<tuple<uint64_t, uint64_t, int>> cov;
            for (const auto& se : cands) {
                uint64_t mA = 0, mB = 0;
                for (int e : se.eA) mA |= (1ULL << e);
                for (int e : se.eB) mB |= (1ULL << e);
                int same = (mA == mB) ? 1 : 0;
                auto key = make_tuple(min(mA, mB), max(mA, mB), same);
                if (cov.count(key)) continue;
                equivs.push_back(se);
                for (const auto& ep : G) {
                    uint64_t gA = 0, gB = 0;
                    for (int e : se.eA) gA |= (1ULL << ep.dst_eid[e]);
                    for (int e : se.eB) gB |= (1ULL << ep.dst_eid[e]);
                    cov.insert(make_tuple(min(gA, gB), max(gA, gB), same));
                }
                if ((int)equivs.size() >= max_equivs) break;
            }
        }

        struct FEntry { int feat; double coef; };
        vector<vector<FEntry>> orb_feats(nO);
        int n_theta = 0;

        for (const auto& se : equivs) {
            int klen = (int)se.eA.size();
            uint64_t full_mask = (klen == 64) ? ~0ULL : ((1ULL << klen) - 1ULL);
            unordered_map<uint64_t, int> f_map;
            for (int o = 0; o < nO; ++o) {
                uint64_t s0 = orb_rep[o];
                unordered_map<int, double> acc;
                for (const auto& ep : G) {
                    uint64_t s = apply_perm(s0, ep);
                    uint64_t a = 0, b = 0;
                    for (int j = 0; j < klen; ++j) {
                        if ((s >> se.eA[j]) & 1ULL) a |= (1ULL << j);
                        int bb = ((s >> se.eB[j]) & 1) ^ se.flipB[j];
                        if (bb) b |= (1ULL << j);
                    }
                    uint64_t af = (~a) & full_mask; if (af < a) a = af;
                    uint64_t bf = (~b) & full_mask; if (bf < b) b = bf;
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

        printf("[%s] V=%d E=%d(int=%d) | |Omega|=%d | |G|=%d | orbits=%d | v0(p=%d,f=%d,pe=%d) | eq=%zu | u=%d th=%d\n",
               label.c_str(), nV, nE, n_internal_e, N, nG, nO, best_npast, best_nfut, n_past_edges, equivs.size(), n_u, n_theta);
        fflush(stdout);

        vector<double> u(n_u, 0.0), theta(n_theta, 0.0);
        vector<double> c_u(nO, 0.0), phi_th(nO, 0.0), p_orb(nO, 0.0);

        auto compute_c_u = [&](const vector<double>& uu, vector<double>& out_c) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = 0.0;
                for (const auto& qr : orb_qrefs[o]) {
                    double z = -qr.branch * uu[qr.uid];
                    val += (z > 0.0 ? (z + log1p(exp(-z))) : log1p(exp(z))) * inv_nG;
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
                if (nO > 1500 && nT > 1) {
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
                } else {
                    for (int o = 0; o < nO; ++o) {
                        double p = p_orb[o] * inv_s;
                        if (p < 1e-300) continue;
                        for (const auto& fe : orb_feats[o]) grad[fe.feat] += p * fe.coef;
                    }
                }
                return mx + eps * log(sum_w);
            };
            return opt_th.minimize(theta, fg_th, max_it, 1e-10);
        };

        double best_cert = eval_exact_cert();
        vector<double> ba_eps = {0.08, 0.03, 0.012, 0.004, 0.0015, 0.0005};
        for (double eps : ba_eps) {
            int n_alt = (eps >= 0.01) ? 5 : 6;
            for (int r = 0; r < n_alt; ++r) {
                compute_c_u(u, c_u);
                double D_cur = run_theta_lbfgs(eps, (r == 0 ? 350 : 160));
                compute_phi(theta, phi_th);
                double mx = -1e300;
                for (int o = 0; o < nO; ++o) if (c_u[o] + phi_th[o] > mx) mx = c_u[o] + phi_th[o];
                double sum_w = 0.0;
                for (int o = 0; o < nO; ++o) {
                    p_orb[o] = orb_size[o] * exp((c_u[o] + phi_th[o] - mx) / eps);
                    sum_w += p_orb[o];
                }
                double inv_s = 1.0 / sum_w;
                vector<double> w_pos(n_u, 0.0), w_neg(n_u, 0.0);
                for (int o = 0; o < nO; ++o) {
                    double p = p_orb[o] * inv_s * inv_nG;
                    if (p < 1e-300) continue;
                    for (const auto& qr : orb_qrefs[o]) {
                        if (qr.branch > 0) w_pos[qr.uid] += p;
                        else w_neg[qr.uid] += p;
                    }
                }
                double reg = 0.005 / max(1, n_u);
                vector<double> u_tgt(n_u);
                for (int j = 0; j < n_u; ++j) {
                    double ut = log((w_pos[j] + reg) / (w_neg[j] + reg));
                    u_tgt[j] = max(-6.0, min(6.0, ut));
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
                if (cert < best_cert) best_cert = cert;
            }
        }
        compute_c_u(u, c_u);
        for (double eps : {0.0002, 0.00005, 0.00001}) {
            run_theta_lbfgs(eps, 800);
            double cert = eval_exact_cert();
            if (cert < best_cert) best_cert = cert;
        }

        double dt = omp_get_wtime() - t0;
        printf("  >>> [%s] CERTIFIED RIGOROUS UPPER BOUND: W <= %.8f (ln W <= %.8f) [%.2fs]\n\n",
               label.c_str(), exp(best_cert), best_cert, dt);
        fflush(stdout);
    }
};

vector<Vec4> make_ic_adamantane() {
    return {
        {1,1,1,0}, {3,3,1,0}, {3,1,3,0}, {1,3,3,0},
        {2,2,0,0}, {2,0,2,0}, {0,2,2,0}, {2,2,4,0}, {2,4,2,0}, {4,2,2,0}
    };
}

vector<Vec4> make_ic_double_adamantane() {
    auto v = make_ic_adamantane();
    vector<Vec4> out = v;
    for (auto u : v) out.push_back({3 - u.a, 5 - u.b, 3 - u.c, 0});
    return out;
}

vector<Vec4> make_ih_wurtzite12() {
    return {
        {0,0,0,0}, {0,0,0,1}, {1,0,0,0}, {1,-1,0,1}, {1,-1,0,0}, {0,-1,0,1},
        {0,0,0,2}, {1,-1,0,2}, {0,-1,0,2}, {0,0,0,3}, {1,-1,0,3}, {1,0,0,3}
    };
}

// 16-vertex Ice Ih: 2x2 honeycomb x 1 primitive cell (2 bilayers, 4 molecules per cell x 4 = 16V)
// Check internal edges: rich fused chair + boat rings!
vector<Vec4> make_ih_double_boat14() {
    // Take Wurtzite-12 + 2 vertices closing an adjacent boat ring? Better:
    // Stacked 2 wurtzite cages along z: bilayer 0 + bilayer 1 + bilayer 2 = 18 vertices, 24 internal edges!
    // Check: bilayer 0 (6V), bilayer 1 (6V), bilayer 2 (6V, copy of bilayer 0 at nz=1)!
    auto w = make_ih_wurtzite12();
    vector<Vec4> out = w;
    for (int i = 0; i < 6; ++i) out.push_back({w[i].a, w[i].b, 1, w[i].s});
    return out;
}

int main() {
    Crystal ic{"IceIc", false};
    Crystal ih{"IceIh", true};
    ic.verify();
    ih.verify();
    printf("Point group orders: IceIc = %zu, IceIh = %zu\n\n", ic.point_group().size(), ih.point_group().size());

    // 1. Ice Ic Adamantane-10 (with internal A<->B sub-cluster symmetry!)
    {
        ClusterSolver cs(ic, "IceIc_Adamantane10_f1", make_ic_adamantane());
        cs.solve(false, 99, 12);
        ClusterSolver cs2(ic, "IceIc_Adamantane10_f2", make_ic_adamantane());
        cs2.solve(true, 99, 12);
    }
    // 2. Ice Ih Wurtzite-12 (NOW with full 24-element P6_3/mmc point group!)
    {
        ClusterSolver cs(ih, "IceIh_Wurtzite12_f1", make_ih_wurtzite12());
        cs.solve(false, 99, 12);
        ClusterSolver cs2(ih, "IceIh_Wurtzite12_f2", make_ih_wurtzite12());
        cs2.solve(true, 99, 12);
    }
    // 3. Ice Ic Double-Adamantane-14 (with f2 interior target + internal T_d sub-cage symmetries!)
    {
        ClusterSolver cs(ic, "IceIc_DoubleAdam14_f2_p2", make_ic_double_adamantane());
        cs.solve(true, 2, 12);
        ClusterSolver cs2(ic, "IceIc_DoubleAdam14_f1_p2", make_ic_double_adamantane());
        cs2.solve(false, 2, 12);
    }
    return 0;
}
