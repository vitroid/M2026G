#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <vector>

using namespace std;

// ============================================================================
// Theorem 2C v2: Exact 3D -> 2D -> 1D -> 0D Collatz-Wielandt Cascade
// WITH LOOKAHEAD D_y(e2_down, t_prev, b_prev, b_cur)!!
//
// Because b = (b^{(0)}, ..., b^{(Ly-1)}) is FIXED before contracting along y,
// the similarity matrix D_y at row y may depend on BOTH b^{(y-1)} AND b^{(y)}!
//   D_y^{-1} T_y(b^{(y)}, b^{(y-1)}) D_{y+1}
// telescopes IDENTICALLY around the periodic y-torus for EVERY fixed b!
//
// Globally convex optimization over (J1, h2[256], phi3[256]) = 513 variables,
// verified over ONLY 8,192 finite sums of <= 4 terms each!
// ============================================================================

struct LBFGS {
    int m, n;
    vector<vector<double>> s_hist, y_hist;
    vector<double> rho_hist;

    LBFGS(int dim, int mem = 35) : m(mem), n(dim) {}

    template <typename Func>
    double minimize(vector<double>& x, Func&& fg, int max_iter = 600, double gtol = 1e-12) {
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
            for (int ls = 0; ls < 40; ++ls) {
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
            if (sy > 1e-28) {
                if ((int)s_hist.size() == m) {
                    s_hist.erase(s_hist.begin()); y_hist.erase(y_hist.begin()); rho_hist.erase(rho_hist.begin());
                }
                s_hist.push_back(move(s)); y_hist.push_back(move(y)); rho_hist.push_back(1.0 / sy);
            }
        }
        return f;
    }
};

static inline int sp(int bit) { return bit ? 1 : -1; }

// Bit packing:
//   xi  in [0..31]: bit0 = b_cur, bit1 = b_prev, bit2 = b_next, bit3 = e2_down, bit4 = t_prev
//   eta in [0..7]:  bit0 = e1_next, bit1 = e2_up, bit2 = t_cur
//
// Row-interface state for D_y:
//   st(x) = (e2(x), t_below(x), b_below(x), b_above(x)) in [0..15]
//   At row y (D_y, bottom interface):   (e2_down(x), t_prev(x), b_prev(x), b_cur(x))
//   At row y+1 (D_{y+1}, top interface): (e2_up(x),   t_cur(x),  b_cur(x),  b_next(x))
//
// Pair potential h2(st_{x-1}, st_x) has 16*16 = 256 entries!
// Column similarity phi3(eta, xi) has 8*32 = 256 entries!

struct Transition {
    int eta_out;
    int dJ1;
    int h2_top_idx;   // 0..255
    int h2_bot_idx;   // 0..255
    int phi3_out_idx; // 0..255
    int phi3_in_idx;  // 0..255
};

struct Cascade2 {
    static constexpr int N_XI = 32;
    static constexpr int N_ETA = 8;
    static constexpr int N_ROWS = N_XI * N_XI * N_ETA; // 8,192
    static constexpr int DIM = 1 + 256 + 256; // 513

    vector<vector<Transition>> rows;

    Cascade2() : rows(N_ROWS) {
        for (int xp = 0; xp < N_XI; ++xp) {
            int b_cur_p  = (xp >> 0) & 1;
            int b_prev_p = (xp >> 1) & 1;
            int b_next_p = (xp >> 2) & 1;
            int e2d_p    = (xp >> 3) & 1;
            int t_prev_p = (xp >> 4) & 1;
            int bot_p_st = (e2d_p << 3) | (t_prev_p << 2) | (b_prev_p << 1) | b_cur_p;

            for (int xc = 0; xc < N_XI; ++xc) {
                int b_cur_c  = (xc >> 0) & 1;
                int b_prev_c = (xc >> 1) & 1;
                int b_next_c = (xc >> 2) & 1;
                int e2d_c    = (xc >> 3) & 1;
                int t_prev_c = (xc >> 4) & 1;
                int bot_c_st = (e2d_c << 3) | (t_prev_c << 2) | (b_prev_c << 1) | b_cur_c;

                int bot_nn = sp(b_cur_p) * sp(b_cur_c)
                           + sp(b_prev_c) * sp(b_cur_c)
                           + sp(b_prev_c) * sp(b_cur_p);

                for (int ein = 0; ein < N_ETA; ++ein) {
                    int e1_x    = (ein >> 0) & 1;
                    int e2u_p   = (ein >> 1) & 1;
                    int t_cur_p = (ein >> 2) & 1;

                    int e0_x = b_cur_c + 1 - e1_x - e2d_c;
                    if (e0_x < 0 || e0_x > 1) continue;

                    int top_p_st = (e2u_p << 3) | (t_cur_p << 2) | (b_cur_p << 1) | b_next_p;
                    int rid = ((xp * N_XI) + xc) * N_ETA + ein;

                    for (int eout = 0; eout < N_ETA; ++eout) {
                        int e1_nxt  = (eout >> 0) & 1;
                        int e2u_c   = (eout >> 1) & 1;
                        int t_cur_c = (eout >> 2) & 1;

                        if (e0_x + e1_nxt + e2u_c - 1 != t_cur_c) continue;

                        int top_nn = sp(t_cur_p) * sp(t_cur_c)
                                   + sp(t_prev_c) * sp(t_cur_c)
                                   + sp(t_prev_c) * sp(t_cur_p);
                        int top_c_st = (e2u_c << 3) | (t_cur_c << 2) | (b_cur_c << 1) | b_next_c;

                        rows[rid].push_back({
                            eout,
                            top_nn - bot_nn,
                            top_p_st * 16 + top_c_st,
                            bot_p_st * 16 + bot_c_st,
                            eout * N_XI + xc,
                            ein * N_XI + xp
                        });
                    }
                }
            }
        }
    }

    double eval_exact_lnGamma(const vector<double>& x) const {
        double J1 = x[0];
        const double* h2 = x.data() + 1;
        const double* phi3 = x.data() + 257;
        double mx = -1e300;
        for (int r = 0; r < N_ROWS; ++r) {
            const auto& trs = rows[r];
            if (trs.empty()) continue;
            double rm = -1e300;
            double vals[8];
            int k = (int)trs.size();
            for (int j = 0; j < k; ++j) {
                const auto& tr = trs[j];
                double v = J1 * tr.dJ1 + (h2[tr.h2_top_idx] - h2[tr.h2_bot_idx])
                         + (phi3[tr.phi3_out_idx] - phi3[tr.phi3_in_idx]);
                vals[j] = v;
                if (v > rm) rm = v;
            }
            double se = 0.0;
            for (int j = 0; j < k; ++j) se += exp(vals[j] - rm);
            double lse = rm + log(se);
            if (lse > mx) mx = lse;
        }
        return mx;
    }

    void solve() const {
        double t0 = omp_get_wtime();
        vector<double> x(DIM, 0.0);
        x[0] = -0.029;
        double best_lnG = eval_exact_lnGamma(x);
        printf("Initial (J1=-0.029, h2=0, phi3=0): W <= %.8f\n", exp(0.5 * best_lnG));

        vector<double> eps_sched = {0.2, 0.05, 0.015, 0.004, 0.001, 0.00025, 0.00006, 0.000015};
        for (double eps : eps_sched) {
            LBFGS opt(DIM, 40);
            auto fg = [&](const vector<double>& v, vector<double>& grad) -> double {
                double J1 = v[0];
                const double* h2 = v.data() + 1;
                const double* phi3 = v.data() + 257;

                vector<double> row_lse(N_ROWS, -1e300);
                double mx_row = -1e300;
                for (int r = 0; r < N_ROWS; ++r) {
                    const auto& trs = rows[r];
                    if (trs.empty()) continue;
                    double rm = -1e300;
                    double vals[8];
                    int k = (int)trs.size();
                    for (int j = 0; j < k; ++j) {
                        const auto& tr = trs[j];
                        double val = J1 * tr.dJ1 + (h2[tr.h2_top_idx] - h2[tr.h2_bot_idx])
                                   + (phi3[tr.phi3_out_idx] - phi3[tr.phi3_in_idx]);
                        vals[j] = val;
                        if (val > rm) rm = val;
                    }
                    double se = 0.0;
                    for (int j = 0; j < k; ++j) se += exp(vals[j] - rm);
                    double lse = rm + log(se);
                    row_lse[r] = lse;
                    if (lse > mx_row) mx_row = lse;
                }

                double sum_w = 0.0;
                vector<double> rw(N_ROWS, 0.0);
                for (int r = 0; r < N_ROWS; ++r) {
                    if (rows[r].empty()) continue;
                    rw[r] = exp((row_lse[r] - mx_row) / eps);
                    sum_w += rw[r];
                }
                double D_eps = mx_row + eps * log(sum_w);
                double inv_s = 1.0 / sum_w;

                fill(grad.begin(), grad.end(), 0.0);
                for (int r = 0; r < N_ROWS; ++r) {
                    double pr = rw[r] * inv_s;
                    if (pr < 1e-300) continue;
                    const auto& trs = rows[r];
                    double lse = row_lse[r];
                    for (const auto& tr : trs) {
                        double val = J1 * tr.dJ1 + (h2[tr.h2_top_idx] - h2[tr.h2_bot_idx])
                                   + (phi3[tr.phi3_out_idx] - phi3[tr.phi3_in_idx]);
                        double pt = pr * exp(val - lse);
                        grad[0] += pt * tr.dJ1;
                        grad[1 + tr.h2_top_idx] += pt;
                        grad[1 + tr.h2_bot_idx] -= pt;
                        grad[257 + tr.phi3_out_idx] += pt;
                        grad[257 + tr.phi3_in_idx] -= pt;
                    }
                }
                return D_eps;
            };
            opt.minimize(x, fg, 700, 1e-12);
            double cert = eval_exact_lnGamma(x);
            if (cert < best_lnG) best_lnG = cert;
            printf("  eps=%8.6f -> CERTIFIED W_Ic <= W_Ih <= %.8f  (ln Gamma = %.8f, J1 = %.5f) [%.2fs]\n",
                   eps, exp(0.5 * cert), cert, x[0], omp_get_wtime() - t0);
            fflush(stdout);
        }
        printf("\n=== THEOREM 2C v2 (Lookahead D_y: 513 vars, 8192 sums) CERTIFIED THERMODYNAMIC LIMIT ===\n");
        printf("  W_Ic <= W_Ih <= %.10f  (ln W <= %.10f)\n\n", exp(0.5 * best_lnG), 0.5 * best_lnG);
    }
};

int main() {
    Cascade2 c2;
    c2.solve();
    return 0;
}
