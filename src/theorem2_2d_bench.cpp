#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace std;

// 2D Square Ice Theorem 2 Benchmark:
// Exact Conditional-Entropy Convex Dual:
//   ln W <= max_{x_P} ln sum_{x_0} max_{omega | (x_0, x_P)} exp(Phi_theta(omega))
// where E_mu[Phi_theta] = 0 for every translation-invariant (+ D4 + arrow-flip) MME mu.

struct Patch2D {
    int Lx, Ly;
    int n_h, n_v, n_e;
    // Edge indexing:
    // Horizontal edges h(x, y): 0 <= x <= Lx, 0 <= y < Ly -> id = y * (Lx + 1) + x
    // Vertical edges   v(x, y): 0 <= x < Lx, 0 <= y <= Ly -> id = n_h + y * Lx + x
    int h_id(int x, int y) const { return y * (Lx + 1) + x; }
    int v_id(int x, int y) const { return n_h + y * Lx + x; }

    Patch2D(int lx, int ly) : Lx(lx), Ly(ly) {
        n_h = Ly * (Lx + 1);
        n_v = (Ly + 1) * Lx;
        n_e = n_h + n_v;
    }

    // Enumerate all valid 2-in/2-out ice configurations on Lx x Ly open patch.
    // Bit 1 means arrow pointing +x (for h) or +y (for v); bit 0 means -x or -y.
    // Vertex (x, y) has:
    //   incoming from left:   h(x, y)   (1 = in, 0 = out)
    //   incoming from bottom: v(x, y)   (1 = in, 0 = out)
    //   outgoing to right:    h(x+1, y) (0 = in, 1 = out)
    //   outgoing to top:      v(x, y+1) (0 = in, 1 = out)
    // 2-in / 2-out <=> h(x,y) + v(x,y) + (1 - h(x+1,y)) + (1 - v(x,y+1)) == 2
    //              <=> h(x,y) + v(x,y) == h(x+1,y) + v(x,y+1).
    vector<uint64_t> enumerate_valid() const {
        // Row-by-row frontier DP enumeration (fast even for 4x4)
        // Start with bottom boundary vertical edges v(0..Lx-1, 0)
        vector<uint64_t> cur;
        cur.reserve(1 << Lx);
        for (uint64_t b = 0; b < (1ULL << Lx); ++b) {
            uint64_t state = 0;
            for (int x = 0; x < Lx; ++x) {
                if ((b >> x) & 1ULL) state |= (1ULL << v_id(x, 0));
            }
            cur.push_back(state);
        }
        for (int y = 0; y < Ly; ++y) {
            // Branch on left boundary h(0, y)
            vector<uint64_t> nxt;
            nxt.reserve(cur.size() * 2);
            int hid0 = h_id(0, y);
            for (uint64_t s : cur) {
                nxt.push_back(s);
                nxt.push_back(s | (1ULL << hid0));
            }
            cur.swap(nxt);
            for (int x = 0; x < Lx; ++x) {
                int hl = h_id(x, y);
                int vb = v_id(x, y);
                int hr = h_id(x + 1, y);
                int vt = v_id(x, y + 1);
                nxt.clear();
                nxt.reserve(cur.size() * 3 / 2 + 16);
                for (uint64_t s : cur) {
                    int sum_in = ((s >> hl) & 1) + ((s >> vb) & 1);
                    if (sum_in == 0) {
                        nxt.push_back(s);
                    } else if (sum_in == 2) {
                        nxt.push_back(s | (1ULL << hr) | (1ULL << vt));
                    } else {
                        nxt.push_back(s | (1ULL << hr));
                        nxt.push_back(s | (1ULL << vt));
                    }
                }
                cur.swap(nxt);
            }
        }
        return cur;
    }

    // Extract mask of edges in sub-patch [x0, x0+wx) x [y0, y0+wy)
    // mapped to canonical bit positions of a wx x wy patch.
    uint64_t extract_sub(uint64_t s, int x0, int y0, int wx, int wy) const {
        uint64_t out = 0;
        int bit = 0;
        for (int dy = 0; dy < wy; ++dy) {
            for (int dx = 0; dx <= wx; ++dx) {
                if ((s >> h_id(x0 + dx, y0 + dy)) & 1ULL) out |= (1ULL << bit);
                bit++;
            }
        }
        for (int dy = 0; dy <= wy; ++dy) {
            for (int dx = 0; dx < wx; ++dx) {
                if ((s >> v_id(x0 + dx, y0 + dy)) & 1ULL) out |= (1ULL << bit);
                bit++;
            }
        }
        return out;
    }

    // Apply D4 x Z2(flip) symmetries that preserve Lx x Ly:
    // flips: arrow reversal (flip all bits)
    // mx: x -> Lx - 1 - x (h flips direction, v keeps direction)
    // my: y -> Ly - 1 - y (v flips direction, h keeps direction)
    // rot90 (only if Lx == Ly): (x, y) -> (y, Lx - 1 - x)
    uint64_t apply_sym(uint64_t s, int flip, int mx, int my, int swap_xy) const {
        uint64_t out = 0;
        // Horizontal edges h(x, y): connects (x-1,y) -> (x,y), midpoint (x - 0.5, y)
        for (int y = 0; y < Ly; ++y) {
            for (int x = 0; x <= Lx; ++x) {
                int b = (s >> h_id(x, y)) & 1;
                if (flip) b ^= 1;
                int nx = x, ny = y;
                if (mx) { nx = Lx - x; b ^= 1; }
                if (my) { ny = Ly - 1 - y; }
                if (swap_xy) {
                    // h(nx, ny) -> v(ny, nx)
                    if (b) out |= (1ULL << v_id(ny, nx));
                } else {
                    if (b) out |= (1ULL << h_id(nx, ny));
                }
            }
        }
        // Vertical edges v(x, y): connects (x,y-1) -> (x,y)
        for (int y = 0; y <= Ly; ++y) {
            for (int x = 0; x < Lx; ++x) {
                int b = (s >> v_id(x, y)) & 1;
                if (flip) b ^= 1;
                int nx = x, ny = y;
                if (mx) { nx = Lx - 1 - x; }
                if (my) { ny = Ly - y; b ^= 1; }
                if (swap_xy) {
                    // v(nx, ny) -> h(ny, nx)
                    if (b) out |= (1ULL << h_id(ny, nx));
                } else {
                    if (b) out |= (1ULL << v_id(nx, ny));
                }
            }
        }
        return out;
    }
};

// Simple L-BFGS optimizer for smooth convex minimization
struct LBFGS {
    int m;
    int n;
    vector<vector<double>> s_hist, y_hist;
    vector<double> rho_hist;

    LBFGS(int dim, int mem = 15) : m(mem), n(dim) {}

    template <typename Func>
    double minimize(vector<double>& x, Func&& fg, int max_iter = 400, double gtol = 1e-10, bool verbose = false) {
        s_hist.clear();
        y_hist.clear();
        rho_hist.clear();

        vector<double> g(n), x_new(n), g_new(n), q(n), d(n);
        double f = fg(x, g);

        for (int iter = 0; iter < max_iter; ++iter) {
            double gnorm = 0.0;
            for (int i = 0; i < n; ++i) gnorm += g[i] * g[i];
            gnorm = sqrt(gnorm);
            if (gnorm < gtol) break;

            // Two-loop recursion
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
                // Reset to steepest descent
                s_hist.clear(); y_hist.clear(); rho_hist.clear();
                for (int j = 0; j < n; ++j) d[j] = -g[j];
                dg = -gnorm * gnorm;
            }

            // Backtracking Armijo line search
            double step = 1.0;
            double f_new = f;
            bool ok = false;
            for (int ls = 0; ls < 35; ++ls) {
                for (int j = 0; j < n; ++j) x_new[j] = x[j] + step * d[j];
                f_new = fg(x_new, g_new);
                if (isfinite(f_new) && f_new <= f + 1e-4 * step * dg) {
                    ok = true;
                    break;
                }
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
            x.swap(x_new);
            g.swap(g_new);
            f = f_new;

            if (sy > 1e-24) {
                if ((int)s_hist.size() == m) {
                    s_hist.erase(s_hist.begin());
                    y_hist.erase(y_hist.begin());
                    rho_hist.erase(rho_hist.begin());
                }
                s_hist.push_back(move(s));
                y_hist.push_back(move(y));
                rho_hist.push_back(1.0 / sy);
            }
            if (verbose && (iter % 50 == 0)) {
                fprintf(stderr, "  iter %4d: f=%.10f (W=%.8f) |g|=%.3e\n", iter, f, exp(f), gnorm);
            }
        }
        return f;
    }
};

struct GroupedState {
    // Nested structure: x_P -> list of x_0 -> list of omega indices
    vector<vector<vector<int>>> groups;
    int n_omega = 0;
};

void solve_patch(int Lx, int Ly, int x0, int y0, bool use_point_sym) {
    Patch2D patch(Lx, Ly);
    auto states = patch.enumerate_valid();
    int N = (int)states.size();

    // Determine edge roles for target vertex (x0, y0) under lexicographic order (y, x):
    // Cell (x, y) owns h(x+1, y) and v(x, y+1).
    // Past edges P: owned by (x, y) with y < y0 or (y == y0 && x < x0).
    // Target edges X0: owned by (x0, y0), i.e., h(x0+1, y0) and v(x0, y0+1).
    // Future edges (spectators): everything else.
    uint64_t mask_P = 0, mask_X0 = 0;
    for (int y = 0; y < Ly; ++y) {
        for (int x = 0; x <= Lx; ++x) {
            int ox = x - 1, oy = y; // owner cell
            int id = patch.h_id(x, y);
            if (ox == x0 && oy == y0) mask_X0 |= (1ULL << id);
            else if (oy < y0 || (oy == y0 && ox < x0)) mask_P |= (1ULL << id);
        }
    }
    for (int y = 0; y <= Ly; ++y) {
        for (int x = 0; x < Lx; ++x) {
            int ox = x, oy = y - 1; // owner cell
            int id = patch.v_id(x, y);
            if (ox == x0 && oy == y0) mask_X0 |= (1ULL << id);
            else if (oy < y0 || (oy == y0 && ox < x0)) mask_P |= (1ULL << id);
        }
    }

    // Group states by (x_P, x_0)
    unordered_map<uint64_t, int> p_map;
    vector<unordered_map<uint64_t, int>> x0_maps;
    GroupedState gs;
    gs.n_omega = N;
    for (int i = 0; i < N; ++i) {
        uint64_t kp = states[i] & mask_P;
        uint64_t kx = states[i] & mask_X0;
        auto it = p_map.find(kp);
        int pid;
        if (it == p_map.end()) {
            pid = (int)gs.groups.size();
            p_map[kp] = pid;
            gs.groups.emplace_back();
            x0_maps.emplace_back();
        } else {
            pid = it->second;
        }
        auto it2 = x0_maps[pid].find(kx);
        int xid;
        if (it2 == x0_maps[pid].end()) {
            xid = (int)gs.groups[pid].size();
            x0_maps[pid][kx] = xid;
            gs.groups[pid].emplace_back();
        } else {
            xid = it2->second;
        }
        gs.groups[pid][xid].push_back(i);
    }

    // Build zero-mean constraint features:
    // 1. Horizontal shift: (Lx-1) x Ly subpatch left (0,0) minus right (1,0)
    // 2. Vertical shift:   Lx x (Ly-1) subpatch bottom (0,0) minus top (0,1)
    // Each state i has sparse entries (+1 at feature idx_L, -1 at feature idx_R).
    struct SparseEntry {
        int feat;
        double coef;
    };
    vector<vector<SparseEntry>> omega_feats(N);
    int n_feats = 0;

    auto add_shift_constraint = [&](int wx, int wy, int xA, int yA, int xB, int yB) {
        unordered_map<uint64_t, int> f_id;
        for (int i = 0; i < N; ++i) {
            uint64_t a = patch.extract_sub(states[i], xA, yA, wx, wy);
            uint64_t b = patch.extract_sub(states[i], xB, yB, wx, wy);
            if (a == b) continue;
            auto get_id = [&](uint64_t key) {
                auto it = f_id.find(key);
                if (it != f_id.end()) return it->second;
                int id = n_feats++;
                f_id[key] = id;
                return id;
            };
            int ia = get_id(a);
            int ib = get_id(b);
            omega_feats[i].push_back({ia, +1.0});
            omega_feats[i].push_back({ib, -1.0});
        }
    };

    if (Lx >= 2) add_shift_constraint(Lx - 1, Ly, 0, 0, 1, 0);
    if (Ly >= 2) add_shift_constraint(Lx, Ly - 1, 0, 0, 0, 1);

    // Optional: full-patch point-group + arrow-flip symmetry constraints
    // For each symmetry orbit O of states under Aut(patch) x Z2(flip),
    // any function psi(omega) - avg_{g in G} psi(g(omega)) has zero expectation!
    // Equivalently, for every state i != orbit_rep(i), add constraint: 1[omega=i] - 1[omega=rep(i)]!
    if (use_point_sym) {
        unordered_map<uint64_t, int> state_to_idx;
        state_to_idx.reserve(N * 2);
        for (int i = 0; i < N; ++i) state_to_idx[states[i]] = i;

        vector<int> rep(N, -1);
        int max_swap = (Lx == Ly) ? 1 : 0;
        for (int i = 0; i < N; ++i) {
            if (rep[i] != -1) continue;
            vector<int> orbit;
            for (int fl = 0; fl <= 1; ++fl)
                for (int mx = 0; mx <= 1; ++mx)
                    for (int my = 0; my <= 1; ++my)
                        for (int sw = 0; sw <= max_swap; ++sw) {
                            uint64_t t = patch.apply_sym(states[i], fl, mx, my, sw);
                            auto it = state_to_idx.find(t);
                            if (it != state_to_idx.end()) orbit.push_back(it->second);
                        }
            sort(orbit.begin(), orbit.end());
            orbit.erase(unique(orbit.begin(), orbit.end()), orbit.end());
            int r0 = orbit[0];
            for (int u : orbit) rep[u] = r0;
            for (size_t k = 1; k < orbit.size(); ++k) {
                int fid = n_feats++;
                omega_feats[orbit[k]].push_back({fid, +1.0});
                omega_feats[r0].push_back({fid, -1.0});
            }
        }
    }

    // Evaluate Phi_theta(omega) and exact hard-max certificate D(theta)
    vector<double> phi(N);
    auto eval_phi = [&](const vector<double>& theta) {
        for (int i = 0; i < N; ++i) {
            double v = 0.0;
            for (const auto& e : omega_feats[i]) v += theta[e.feat] * e.coef;
            phi[i] = v;
        }
    };

    auto eval_exact_cert = [&](const vector<double>& theta) -> double {
        eval_phi(theta);
        double max_lnZ = -1e300;
        for (const auto& gP : gs.groups) {
            double max_m = -1e300;
            vector<double> ms;
            ms.reserve(gP.size());
            for (const auto& gX : gP) {
                double m = -1e300;
                for (int idx : gX) {
                    if (phi[idx] > m) m = phi[idx];
                }
                ms.push_back(m);
                if (m > max_m) max_m = m;
            }
            double sum_e = 0.0;
            for (double m : ms) sum_e += exp(m - max_m);
            double lnZ = max_m + log(sum_e);
            if (lnZ > max_lnZ) max_lnZ = lnZ;
        }
        return max_lnZ;
    };

    // Smooth dual D_eps(theta) and exact gradient
    vector<double> theta(n_feats, 0.0);
    double best_cert = eval_exact_cert(theta);
    double last_primal_H = 0.0;

    vector<double> eps_sched = {0.2, 0.05, 0.01, 0.002, 0.0005, 0.0001};
    for (double eps : eps_sched) {
        LBFGS opt(n_feats, 20);
        auto fg = [&](const vector<double>& th, vector<double>& grad) -> double {
            eval_phi(th);
            fill(grad.begin(), grad.end(), 0.0);

            int nP = (int)gs.groups.size();
            vector<double> B_val(nP);
            vector<vector<double>> A_val(nP);
            double max_B = -1e300;

            for (int p = 0; p < nP; ++p) {
                const auto& gP = gs.groups[p];
                int nX = (int)gP.size();
                A_val[p].resize(nX);
                double max_A = -1e300;
                for (int x = 0; x < nX; ++x) {
                    const auto& gX = gP[x];
                    double m = -1e300;
                    for (int idx : gX) if (phi[idx] > m) m = phi[idx];
                    double se = 0.0;
                    for (int idx : gX) se += exp((phi[idx] - m) / eps);
                    double a = m + eps * log(se);
                    A_val[p][x] = a;
                    if (a > max_A) max_A = a;
                }
                double seX = 0.0;
                for (int x = 0; x < nX; ++x) seX += exp((A_val[p][x] - max_A) / (1.0 + eps));
                double b = max_A + (1.0 + eps) * log(seX);
                B_val[p] = b;
                if (b > max_B) max_B = b;
            }
            double seP = 0.0;
            for (int p = 0; p < nP; ++p) seP += exp((B_val[p] - max_B) / eps);
            double D_eps = max_B + eps * log(seP);

            // Backprop exact induced probabilities p(omega) and conditional entropy
            double H_cond = 0.0;
            for (int p = 0; p < nP; ++p) {
                double wP = exp((B_val[p] - D_eps) / eps);
                if (wP < 1e-300) continue;
                const auto& gP = gs.groups[p];
                int nX = (int)gP.size();
                for (int x = 0; x < nX; ++x) {
                    double wX_given_P = exp((A_val[p][x] - B_val[p]) / (1.0 + eps));
                    if (wX_given_P > 1e-300) H_cond -= wP * wX_given_P * log(wX_given_P);
                    double wPX = wP * wX_given_P;
                    if (wPX < 1e-300) continue;
                    const auto& gX = gP[x];
                    double a = A_val[p][x];
                    for (int idx : gX) {
                        double w_om = wPX * exp((phi[idx] - a) / eps);
                        for (const auto& e : omega_feats[idx]) {
                            grad[e.feat] += w_om * e.coef;
                        }
                    }
                }
            }
            last_primal_H = H_cond;
            return D_eps;
        };

        opt.minimize(theta, fg, 350, 1e-10, false);
        double cert = eval_exact_cert(theta);
        if (cert < best_cert) best_cert = cert;
    }

    double lieb = pow(4.0 / 3.0, 1.5);
    printf("Patch %dx%d target=(%d,%d) sym=%d | |Omega|=%7d | nP=%6zu | feats=%6d | "
           "primal W=%.7f | CERTIFIED W <= %.7f (gap vs Lieb: %+.6f)\n",
           Lx, Ly, x0, y0, (int)use_point_sym, N, gs.groups.size(), n_feats,
           exp(last_primal_H), exp(best_cert), exp(best_cert) - lieb);
    fflush(stdout);
}

int main() {
    printf("Lieb exact 2D Square Ice: W_2D = (4/3)^(3/2) = %.10f\n\n", pow(4.0 / 3.0, 1.5));
    solve_patch(2, 2, 1, 1, false);
    solve_patch(2, 2, 1, 1, true);
    solve_patch(3, 2, 2, 1, false);
    solve_patch(3, 2, 1, 1, false);
    solve_patch(3, 2, 1, 1, true);
    solve_patch(3, 3, 2, 2, false);
    solve_patch(3, 3, 1, 2, false);
    solve_patch(3, 3, 1, 1, false);
    solve_patch(3, 3, 1, 2, true);
    solve_patch(3, 3, 1, 1, true);
    solve_patch(4, 3, 2, 2, false);
    solve_patch(4, 3, 2, 1, false);
    solve_patch(4, 3, 2, 1, true);
    return 0;
}
