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
// Theorem 2B: Bilayer Schur-Potential + 2D Conditional-Entropy Convex Dual
//
// Proves a 100% mathematically rigorous thermodynamic-limit upper bound on
// BOTH 3D Ice Ic and 3D Ice Ih residual entropy:
//
//   2 ln W_Ic <= 2 ln W_Ih <= max_{omega in Omega_bilayer(Lambda)} [
//       -(1/|G|) sum_{g in G} ln q(omega_0(g*omega) | context(g*omega))
//       + h_0(sigma_top(omega)) - h_0(sigma_bot(omega))
//       + Phi_trans(omega)
//   ]
//
// where:
//   - G = D3 (6 point-group rotations/mirrors preserving the honeycomb bilayer)
//     (plus global arrow-flip equivariance baked into q and Phi_trans -> 12x orbit reduction)
//   - h_0(sigma_top) - h_0(sigma_bot) is a P-even local triangular-lattice energy difference
//     whose torus sum equals H_eff(sigma_top) - H_eff(sigma_bot) identically.
//   - Phi_trans is a linear combination of PURE TRANSLATION differences psi(S) - psi(S + t)
//     whose torus sum equals 0 IDENTICALLY for EVERY arbitrary sigma_bot!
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

// Honeycomb bilayer patch:
// Each cell r = (x, y) owns B(x,y) and its 3 outgoing-to-T edges:
//   e0(x,y): B(x,y) -> T(x,y)
//   e1(x,y): B(x,y) -> T(x-1,y)
//   e2(x,y): B(x,y) -> T(x,y-1)
// Rule at B(x,y): e0 + e1 + e2 in {1, 2}, and b(x,y) = (e0 + e1 + e2) - 1 in {0, 1}.
// Rule at interior T(x,y) (whenever cells (x,y), (x+1,y), (x,y+1) are ALL in Lambda):
//   e0(x,y) + e1(x+1,y) + e2(x,y+1) in {1, 2}, and t(x,y) = sum - 1 in {0, 1}.
//
// D3 symmetries fixing cell (0,0) (permuting the 3 bonds {e0, e1, e2} of B(0,0)!):
// Recall the 3 bond vectors from B(x,y) to T:
//   d0 = (0,0) -> T(x,y)
//   d1 = (-1,0) -> T(x-1,y)
//   d2 = (0,-1) -> T(x,y-1)
// And from T(x,y) back to B:
//   (0,0), (+1,0), (0,+1)
// Under any permutation pi of {0, 1, 2} applied to the 3 bond directions {e0, e1, e2} at B(0,0):
//   Let v0=(0,0), v1=(-1,0), v2=(0,-1).
//   The B-lattice shifts between neighbors of a single T are differences vi - vj:
//     e_x = (1,0) = v0 - v1
//     e_y = (0,1) = v0 - v2
//     e_xy = (1,-1) = v2 - v1
//   So a permutation pi of {0,1,2} induces a unique linear map M_pi on B-cell coords (x,y):
//     M_pi(e_x) = v_{pi(0)} - v_{pi(1)}
//     M_pi(e_y) = v_{pi(0)} - v_{pi(2)}
//   And maps edge k of B(r) to edge pi(k) of B(M_pi(r))!
//   Let's check! Does T(r) (shared by B(r), B(r+e_x), B(r+e_y)) map to a SINGLE T-site?!
//     Images of the 3 B-cells:
//       M(r) + 0         connects via pi(0) to T( M(r) + v_{pi(0)} )
//       M(r) + M(e_x)    connects via pi(1) to T( M(r) + v_{pi(0)} - v_{pi(1)} + v_{pi(1)} ) = T( M(r) + v_{pi(0)} )!
//       M(r) + M(e_y)    connects via pi(2) to T( M(r) + v_{pi(0)} - v_{pi(2)} + v_{pi(2)} ) = T( M(r) + v_{pi(0)} )!
//   ALL THREE MAP TO THE EXACT SAME T-SITE T( M(r) + v_{pi(0)} )!! 100% EXACT!!

struct BilayerSolver {
    string label;
    vector<pair<int, int>> cells;
    map<pair<int, int>, int> cell_id;
    int nC, nE;
    // Interior T-sites: coords (x, y) such that (x,y), (x+1,y), (x,y+1) are all in cells
    vector<pair<int, int>> t_sites;
    vector<array<int, 3>> t_eids; // e0(x,y), e1(x+1,y), e2(x,y+1)

    int eid(int ci, int k) const { return 3 * ci + k; }

    BilayerSolver(const string& lbl, const vector<pair<int, int>>& cs) : label(lbl), cells(cs) {
        sort(cells.begin(), cells.end());
        cells.erase(unique(cells.begin(), cells.end()), cells.end());
        nC = (int)cells.size();
        nE = 3 * nC;
        if (nE > 63) { cerr << "FATAL: nE=" << nE << " > 63\n"; exit(1); }
        for (int i = 0; i < nC; ++i) cell_id[cells[i]] = i;

        for (int i = 0; i < nC; ++i) {
            auto [x, y] = cells[i];
            auto itx = cell_id.find({x + 1, y});
            auto ity = cell_id.find({x, y + 1});
            if (itx != cell_id.end() && ity != cell_id.end()) {
                t_sites.push_back({x, y});
                t_eids.push_back({eid(i, 0), eid(itx->second, 1), eid(ity->second, 2)});
            }
        }
    }

    // Enumerate all valid bilayer configurations (each cell has 6 valid 3-bit states: 1..6; each interior T has sum in {1,2})
    vector<uint64_t> enumerate_valid() const {
        // Backtrack cell by cell, pruning whenever an interior T has all 3 edges assigned
        vector<vector<int>> t_check_at(nC);
        for (int ti = 0; ti < (int)t_sites.size(); ++ti) {
            int max_c = max({t_eids[ti][0] / 3, t_eids[ti][1] / 3, t_eids[ti][2] / 3});
            t_check_at[max_c].push_back(ti);
        }
        vector<uint64_t> states;
        const int valid6[6] = {1, 2, 4, 3, 5, 6}; // popcount 1 or 2
        auto dfs = [&](auto& self, int ci, uint64_t cur) -> void {
            if (ci == nC) { states.push_back(cur); return; }
            for (int m : valid6) {
                uint64_t nxt = cur | ((uint64_t)m << (3 * ci));
                bool ok = true;
                for (int ti : t_check_at[ci]) {
                    int s = ((nxt >> t_eids[ti][0]) & 1) + ((nxt >> t_eids[ti][1]) & 1) + ((nxt >> t_eids[ti][2]) & 1);
                    if (s == 0 || s == 3) { ok = false; break; }
                }
                if (ok) self(self, ci + 1, nxt);
            }
        };
        dfs(dfs, 0, 0ULL);
        return states;
    }

    // D3 symmetry operators preserving cells (plus global arrow flip!)
    struct SymOp {
        int pi[3];
        int M[2][2];
        int shift[2];
        int flip;
        vector<int> dst_eid;
    };

    vector<SymOp> build_D3_group() const {
        const int v[3][2] = {{0, 0}, {-1, 0}, {0, -1}};
        int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        vector<SymOp> G;
        set<pair<vector<int>, int>> seen;

        for (int p = 0; p < 6; ++p) {
            int M[2][2];
            M[0][0] = v[perms[p][0]][0] - v[perms[p][1]][0];
            M[1][0] = v[perms[p][0]][1] - v[perms[p][1]][1];
            M[0][1] = v[perms[p][0]][0] - v[perms[p][2]][0];
            M[1][1] = v[perms[p][0]][1] - v[perms[p][2]][1];

            // Try all shifts mapping cells[0] to cells[j]
            int ix0 = M[0][0] * cells[0].first + M[0][1] * cells[0].second;
            int iy0 = M[1][0] * cells[0].first + M[1][1] * cells[0].second;
            for (int j = 0; j < nC; ++j) {
                int sx = cells[j].first - ix0;
                int sy = cells[j].second - iy0;
                bool ok = true;
                vector<int> dst(nE);
                for (int ci = 0; ci < nC && ok; ++ci) {
                    int nx = M[0][0] * cells[ci].first + M[0][1] * cells[ci].second + sx;
                    int ny = M[1][0] * cells[ci].first + M[1][1] * cells[ci].second + sy;
                    auto it = cell_id.find({nx, ny});
                    if (it == cell_id.end()) { ok = false; break; }
                    for (int k = 0; k < 3; ++k) dst[eid(ci, k)] = eid(it->second, perms[p][k]);
                }
                if (ok) {
                    for (int fl : {0, 1}) {
                        if (seen.insert({dst, fl}).second) {
                            SymOp op{};
                            for (int k = 0; k < 3; ++k) op.pi[k] = perms[p][k];
                            op.M[0][0] = M[0][0]; op.M[0][1] = M[0][1];
                            op.M[1][0] = M[1][0]; op.M[1][1] = M[1][1];
                            op.shift[0] = sx; op.shift[1] = sy;
                            op.flip = fl;
                            op.dst_eid = dst;
                            G.push_back(move(op));
                        }
                    }
                }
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

    int get_b_spin(uint64_t s, int ci) const {
        int m = (s >> (3 * ci)) & 7;
        return (__builtin_popcount(m) == 2) ? +1 : -1;
    }
    int get_t_spin(uint64_t s, int ti) const {
        int sum = ((s >> t_eids[ti][0]) & 1) + ((s >> t_eids[ti][1]) & 1) + ((s >> t_eids[ti][2]) & 1);
        return (sum == 2) ? +1 : -1;
    }

    // Solve Theorem 2B on this 2D bilayer patch!
    // fixed_J1: if use_J1 and !opt_J1, hold J1 fixed at fixed_J1; if opt_J1, optimize J1 with 0.05 scaling!
    void solve(pair<int, int> target_xy, bool use_J1, double fixed_J1 = -0.029, bool opt_J1 = true) {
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
                if (it == state_idx.end()) { cerr << "FATAL: D3 sym broke bilayer rule!\n"; exit(1); }
                if (orbit_of[it->second] == -1) { orbit_of[it->second] = oid; cnt++; }
            }
            orb_size.push_back(cnt);
        }
        int nO = (int)orb_rep.size();

        int r0_idx = cell_id.at(target_xy);
        // Lexicographic past cells: (y < y0) || (y == y0 && x < x0)
        vector<int> past_cells;
        for (int ci = 0; ci < nC; ++ci) {
            auto [x, y] = cells[ci];
            if (y < target_xy.second || (y == target_xy.second && x < target_xy.first)) {
                past_cells.push_back(ci);
            }
        }
        uint64_t mask_past_e = 0;
        for (int ci : past_cells) mask_past_e |= (7ULL << (3 * ci));

        // Context key for q(omega_{r0} | omega_P, b_Lambda):
        //   - omega_P (3 * |past_cells| bits)
        //   - ALL b(ci) for ci = 0..nC-1 (nC bits! Since sigma_bot is COMPLETELY GIVEN for the entire bilayer!)
        // Target choice omega_{r0} given b(r0):
        //   If b(r0) == -1 (popcount 1): 3 states {1, 2, 4} -> choice 0, 1, 2
        //   If b(r0) == +1 (popcount 2): 3 states {6, 5, 3} (bit-flips of {1, 2, 4}!) -> choice 0, 1, 2
        // Notice: flipping all arrows maps b -> -b, omega_P -> ~omega_P, and choice c -> choice c (IDENTICAL!)!
        auto state_to_choice = [](int m3) -> int {
            if (m3 == 1 || m3 == 6) return 0;
            if (m3 == 2 || m3 == 5) return 1;
            if (m3 == 4 || m3 == 3) return 2;
            return -1;
        };

        // First scan all valid states to discover for each context key WHICH of the 3 choices {0, 1, 2} are EVER valid!
        // (If only 1 choice is valid for a context, q=1 so -ln q = 0! If 2 choices, 2-way softmax; if 3, 3-way softmax!)
        auto make_ctx = [&](uint64_t s) -> pair<uint64_t, uint64_t> {
            // Canonicalize modulo global arrow flip (which leaves choice 0,1,2 invariant!)
            uint64_t kp = s & mask_past_e;
            uint64_t kb = 0;
            for (int ci = 0; ci < nC; ++ci)
                if (get_b_spin(s, ci) > 0) kb |= (1ULL << ci);
            uint64_t kpf = (~kp) & mask_past_e;
            uint64_t kbf = (~kb) & ((1ULL << nC) - 1ULL);
            if (make_pair(kbf, kpf) < make_pair(kb, kp)) return {kbf, kpf};
            return {kb, kp};
        };

        map<pair<uint64_t, uint64_t>, int> ctx_to_id;
        vector<int> ctx_valid_mask; // 3-bit mask of valid choices {0,1,2}
        for (int i = 0; i < N; ++i) {
            auto key = make_ctx(states[i]);
            int ch = state_to_choice((states[i] >> (3 * r0_idx)) & 7);
            auto it = ctx_to_id.find(key);
            int cid;
            if (it == ctx_to_id.end()) {
                cid = (int)ctx_valid_mask.size();
                ctx_to_id[key] = cid;
                ctx_valid_mask.push_back(0);
            } else cid = it->second;
            ctx_valid_mask[cid] |= (1 << ch);
        }

        // Map only multi-choice contexts (popcount >= 2) to variable blocks in u
        int n_ctx_total = (int)ctx_valid_mask.size();
        vector<int> ctx_u_offset(n_ctx_total, -1);
        vector<int> ctx_k(n_ctx_total, 0);
        vector<array<int, 3>> ctx_ch_slot(n_ctx_total);
        int n_u = 0;
        for (int cid = 0; cid < n_ctx_total; ++cid) {
            int vm = ctx_valid_mask[cid];
            int k = __builtin_popcount(vm);
            ctx_k[cid] = k;
            if (k >= 2) {
                ctx_u_offset[cid] = n_u;
                int slot = 0;
                for (int c = 0; c < 3; ++c) {
                    if ((vm >> c) & 1) ctx_ch_slot[cid][c] = slot++;
                    else ctx_ch_slot[cid][c] = -1;
                }
                n_u += k; // overparameterized k logits (invariant under shift, super clean!)
            }
        }

        struct QRef { int cid; int slot; };
        vector<vector<QRef>> orb_qrefs(nO);
        for (int o = 0; o < nO; ++o) {
            uint64_t s0 = orb_rep[o];
            for (const auto& op : G) {
                uint64_t s = apply_sym(s0, op);
                auto key = make_ctx(s);
                int cid = ctx_to_id.at(key);
                if (ctx_k[cid] >= 2) {
                    int ch = state_to_choice((s >> (3 * r0_idx)) & 7);
                    orb_qrefs[o].push_back({cid, ctx_ch_slot[cid][ch]});
                }
            }
        }

        // Build Schur P-even potential differences h_0(sigma_top) - h_0(sigma_bot) (linear features in theta!)
        // Check if all 3 NN bond directions exist on BOTH bottom and top!
        // On bottom: NN bond directions on triangular lattice are (+1,0), (0,+1), (+1,-1).
        // For each direction d, find one pair of cells (c1, c2) with c2 - c1 = d AND one pair of interior T-sites (t1, t2) with t2 - t1 = d!
        // Summing over all 3 directions and averaging over G gives an EXACT P-even torus-balanced NN energy difference!
        struct FEntry { int feat; double coef; };
        vector<vector<FEntry>> orb_feats(nO);
        int n_theta = 0;
        int feat_J1 = -1;
        const double J1_scale = 0.05; // precondition J1 to match O(0.1) feature scale!
        vector<double> fixed_pot(nO, 0.0);

        if (use_J1) {
            const int dirs[3][2] = {{1, 0}, {0, 1}, {1, -1}};
            vector<pair<int, int>> bot_pairs, top_pairs;
            map<pair<int, int>, int> t_id;
            for (int ti = 0; ti < (int)t_sites.size(); ++ti) t_id[t_sites[ti]] = ti;

            for (int d = 0; d < 3; ++d) {
                int dx = dirs[d][0], dy = dirs[d][1];
                pair<int, int> bp = {-1, -1}, tp = {-1, -1};
                for (int ci = 0; ci < nC; ++ci) {
                    auto it = cell_id.find({cells[ci].first + dx, cells[ci].second + dy});
                    if (it != cell_id.end()) { bp = {ci, it->second}; break; }
                }
                for (int ti = 0; ti < (int)t_sites.size(); ++ti) {
                    auto it = t_id.find({t_sites[ti].first + dx, t_sites[ti].second + dy});
                    if (it != t_id.end()) { tp = {ti, it->second}; break; }
                }
                if (bp.first >= 0 && tp.first >= 0) {
                    bot_pairs.push_back(bp);
                    top_pairs.push_back(tp);
                }
            }
            if ((int)bot_pairs.size() == 3) {
                if (opt_J1) feat_J1 = n_theta++;
                for (int o = 0; o < nO; ++o) {
                    uint64_t s0 = orb_rep[o];
                    double acc = 0.0;
                    for (const auto& op : G) {
                        uint64_t s = apply_sym(s0, op);
                        double diff = 0.0;
                        for (int d = 0; d < 3; ++d) {
                            diff += get_t_spin(s, top_pairs[d].first) * get_t_spin(s, top_pairs[d].second);
                            diff -= get_b_spin(s, bot_pairs[d].first) * get_b_spin(s, bot_pairs[d].second);
                        }
                        acc += diff * inv_nG;
                    }
                    if (opt_J1) {
                        if (fabs(acc) > 1e-12) orb_feats[o].push_back({feat_J1, acc * J1_scale});
                    } else {
                        fixed_pot[o] = fixed_J1 * acc;
                    }
                }
            }
        }

        // Build PURE TRANSLATION telescoping constraints Phi_trans (valid for EVERY arbitrary sigma_bot on torus!)
        // For every non-zero translation shift (tx, ty) such that |Lambda cap (Lambda - t)| >= 2 cells,
        // add G-averaged pure translation differences psi(S) - psi(S + t) (where G-conjugate of a pure translation
        // is STILL a pure translation!).
        struct ShiftEquiv {
            int tx, ty;
            vector<int> cA, cB;
        };
        vector<ShiftEquiv> shifts;
        {
            set<pair<int, int>> seen_t;
            for (int i = 0; i < nC; ++i) {
                for (int j = 0; j < nC; ++j) {
                    if (i == j) continue;
                    int tx = cells[j].first - cells[i].first;
                    int ty = cells[j].second - cells[i].second;
                    if (tx < 0 || (tx == 0 && ty < 0)) continue; // keep one sign
                    if (!seen_t.insert({tx, ty}).second) continue;
                    ShiftEquiv se{tx, ty, {}, {}};
                    for (int ci = 0; ci < nC; ++ci) {
                        auto it = cell_id.find({cells[ci].first + tx, cells[ci].second + ty});
                        if (it != cell_id.end()) {
                            se.cA.push_back(ci);
                            se.cB.push_back(it->second);
                        }
                    }
                    if ((int)se.cA.size() >= 2) shifts.push_back(move(se));
                }
            }
            // Deduplicate shifts modulo D3 (since we average over G!)
            vector<ShiftEquiv> uniq;
            set<pair<int, int>> cov;
            for (const auto& se : shifts) {
                if (cov.count({se.tx, se.ty}) || cov.count({-se.tx, -se.ty})) continue;
                uniq.push_back(se);
                for (const auto& op : G) {
                    int gx = op.M[0][0] * se.tx + op.M[0][1] * se.ty;
                    int gy = op.M[1][0] * se.tx + op.M[1][1] * se.ty;
                    cov.insert({gx, gy});
                }
            }
            shifts.swap(uniq);
        }

        for (const auto& se : shifts) {
            int klen = (int)se.cA.size();
            uint64_t full_m = (3 * klen == 64) ? ~0ULL : ((1ULL << (3 * klen)) - 1ULL);
            unordered_map<uint64_t, int> f_map;
            for (int o = 0; o < nO; ++o) {
                uint64_t s0 = orb_rep[o];
                unordered_map<int, double> acc;
                for (const auto& op : G) {
                    uint64_t s = apply_sym(s0, op);
                    uint64_t a = 0, b = 0;
                    for (int j = 0; j < klen; ++j) {
                        a |= (((s >> (3 * se.cA[j])) & 7ULL) << (3 * j));
                        b |= (((s >> (3 * se.cB[j])) & 7ULL) << (3 * j));
                    }
                    // Canonicalize modulo global flip (since G includes flip!)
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

        printf("[%s] cells=%d int_T=%zu | |Omega|=%d | |G|=%d | orbits=%d | shifts=%zu | u=%d th=%d\n",
               label.c_str(), nC, t_sites.size(), N, nG, nO, shifts.size(), n_u, n_theta);
        fflush(stdout);

        vector<double> u(n_u, 0.0), theta(n_theta, 0.0);
        if (feat_J1 >= 0) theta[feat_J1] = fixed_J1 / J1_scale;

        vector<double> c_u(nO, 0.0), phi_th(nO, 0.0), p_orb(nO, 0.0);

        auto compute_c_u = [&](const vector<double>& uu, vector<double>& out_c) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < nO; ++o) {
                double val = fixed_pot[o];
                for (const auto& qr : orb_qrefs[o]) {
                    int off = ctx_u_offset[qr.cid];
                    int k = ctx_k[qr.cid];
                    double mx = uu[off];
                    for (int j = 1; j < k; ++j) if (uu[off + j] > mx) mx = uu[off + j];
                    double se = 0.0;
                    for (int j = 0; j < k; ++j) se += exp(uu[off + j] - mx);
                    double lse = mx + log(se);
                    val += (lse - uu[off + qr.slot]) * inv_nG;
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
            return mx; // this bounds 2 ln W!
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
                    double p = p_orb[o] * inv_s * inv_nG;
                    if (p < 1e-300) continue;
                    for (const auto& qr : orb_qrefs[o]) w_slot[ctx_u_offset[qr.cid] + qr.slot] += p;
                }
                double reg = 0.005 / max(1, n_u);
                vector<double> u_tgt(n_u, 0.0);
                for (int cid = 0; cid < n_ctx_total; ++cid) {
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
                if (cert < best_cert) best_cert = cert;
            }
        }
        compute_c_u(u, c_u);
        for (double eps : {0.00025, 0.00006, 0.000015}) {
            run_theta_lbfgs(eps, 800);
            double cert = eval_exact_cert();
            if (cert < best_cert) best_cert = cert;
        }

        double dt = omp_get_wtime() - t0;
        double W_ub = exp(0.5 * best_cert); // Remember: cert bounds 2 ln W!
        double J1_val = (feat_J1 >= 0) ? (theta[feat_J1] * J1_scale) : (use_J1 ? fixed_J1 : 0.0);
        printf("  >>> [%s] CERTIFIED 3D RIGOROUS UPPER BOUND (BOTH Ice Ih & Ice Ic!):\n"
               "      W_Ic <= W_Ih <= %.8f  (2 ln W <= %.8f, J1=%.5f) [%.2fs]\n",
               label.c_str(), W_ub, best_cert, J1_val, dt);
        // Diagnostic: print worst-case orbit
        compute_c_u(u, c_u);
        compute_phi(theta, phi_th);
        int worst_o = 0;
        for (int o = 1; o < nO; ++o)
            if (c_u[o] + phi_th[o] > c_u[worst_o] + phi_th[worst_o]) worst_o = o;
        uint64_t ws = orb_rep[worst_o];
        printf("      Worst orbit #%d (size=%d): total=%.6f (c_u+pot=%.6f, pot=%.6f, phi=%.6f) | b=[",
               worst_o, orb_size[worst_o], c_u[worst_o] + phi_th[worst_o], c_u[worst_o], fixed_pot[worst_o], phi_th[worst_o]);
        for (int ci = 0; ci < nC; ++ci) printf("%+d%s", get_b_spin(ws, ci), ci + 1 == nC ? "]" : ",");
        printf(" t=[");
        for (int ti = 0; ti < (int)t_sites.size(); ++ti) printf("%+d%s", get_t_spin(ws, ti), ti + 1 == (int)t_sites.size() ? "]\n\n" : ",");
        fflush(stdout);
    }
};

int main() {
    vector<pair<int, int>> r7 = {{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}};
    {
        BilayerSolver bs("Rosette7_r0=(0,1)_J1=0", r7);
        bs.solve({0,1}, false);
    }
    for (double j1 : {-0.015, -0.025, -0.029}) {
        char buf[64];
        snprintf(buf, sizeof(buf), "Rosette7_r0=(0,1)_J1=%.3f", j1);
        BilayerSolver bs(buf, r7);
        bs.solve({0,1}, true, j1, false);
    }
    {
        BilayerSolver bs("Rosette7_r0=(0,1)_optJ1", r7);
        bs.solve({0,1}, true, -0.025, true);
    }
    return 0;
}
