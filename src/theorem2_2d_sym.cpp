#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <unordered_map>
#include <vector>

using namespace std;

// Theorem 2 Clean Alternating Block L-BFGS (theta <-> u) on 2D Square Ice
// Tests 3x3, 4x3, 4x4 with monotonic decrease of D_eps(u, theta) and exact hard-max certificate.

struct Patch2D {
    int Lx, Ly, n_h, n_v, n_e;
    int h_id(int x, int y) const { return y * (Lx + 1) + x; }
    int v_id(int x, int y) const { return n_h + y * Lx + x; }

    Patch2D(int lx, int ly) : Lx(lx), Ly(ly) {
        n_h = Ly * (Lx + 1);
        n_v = (Ly + 1) * Lx;
        n_e = n_h + n_v;
    }

    vector<uint64_t> enumerate_valid() const {
        vector<uint64_t> cur;
        cur.reserve(1 << Lx);
        for (uint64_t b = 0; b < (1ULL << Lx); ++b) {
            uint64_t state = 0;
            for (int x = 0; x < Lx; ++x)
                if ((b >> x) & 1ULL) state |= (1ULL << v_id(x, 0));
            cur.push_back(state);
        }
        for (int y = 0; y < Ly; ++y) {
            vector<uint64_t> nxt;
            nxt.reserve(cur.size() * 2);
            int hid0 = h_id(0, y);
            for (uint64_t s : cur) {
                nxt.push_back(s);
                nxt.push_back(s | (1ULL << hid0));
            }
            cur.swap(nxt);
            for (int x = 0; x < Lx; ++x) {
                int hl = h_id(x, y), vb = v_id(x, y);
                int hr = h_id(x + 1, y), vt = v_id(x, y + 1);
                nxt.clear();
                nxt.reserve(cur.size() * 3 / 2 + 16);
                for (uint64_t s : cur) {
                    int sum_in = ((s >> hl) & 1) + ((s >> vb) & 1);
                    if (sum_in == 0) nxt.push_back(s);
                    else if (sum_in == 2) nxt.push_back(s | (1ULL << hr) | (1ULL << vt));
                    else {
                        nxt.push_back(s | (1ULL << hr));
                        nxt.push_back(s | (1ULL << vt));
                    }
                }
                cur.swap(nxt);
            }
        }
        return cur;
    }

    uint64_t extract_sub(uint64_t s, int x0, int y0, int wx, int wy) const {
        uint64_t out = 0;
        int bit = 0;
        for (int dy = 0; dy < wy; ++dy)
            for (int dx = 0; dx <= wx; ++dx) {
                if ((s >> h_id(x0 + dx, y0 + dy)) & 1ULL) out |= (1ULL << bit);
                bit++;
            }
        for (int dy = 0; dy <= wy; ++dy)
            for (int dx = 0; dx < wx; ++dx) {
                if ((s >> v_id(x0 + dx, y0 + dy)) & 1ULL) out |= (1ULL << bit);
                bit++;
            }
        return out;
    }

    uint64_t apply_sym(uint64_t s, int flip, int mx, int my, int swap_xy) const {
        uint64_t out = 0;
        for (int y = 0; y < Ly; ++y)
            for (int x = 0; x <= Lx; ++x) {
                int b = (s >> h_id(x, y)) & 1;
                if (flip) b ^= 1;
                int nx = mx ? (Lx - x) : x;
                if (mx) b ^= 1;
                int ny = my ? (Ly - 1 - y) : y;
                if (swap_xy) { if (b) out |= (1ULL << v_id(ny, nx)); }
                else { if (b) out |= (1ULL << h_id(nx, ny)); }
            }
        for (int y = 0; y <= Ly; ++y)
            for (int x = 0; x < Lx; ++x) {
                int b = (s >> v_id(x, y)) & 1;
                if (flip) b ^= 1;
                int nx = mx ? (Lx - 1 - x) : x;
                int ny = my ? (Ly - y) : y;
                if (my) b ^= 1;
                if (swap_xy) { if (b) out |= (1ULL << h_id(ny, nx)); }
                else { if (b) out |= (1ULL << v_id(nx, ny)); }
            }
        return out;
    }
};

struct LBFGS {
    int m, n;
    vector<vector<double>> s_hist, y_hist;
    vector<double> rho_hist;

    LBFGS(int dim, int mem = 25) : m(mem), n(dim) {}

    template <typename Func>
    double minimize(vector<double>& x, Func&& fg, int max_iter = 250, double gtol = 1e-9) {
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

void solve_block_lbfgs(int Lx, int Ly, int x0, int y0, int ord_mode, int max_p_dist = 99) {
    double t0 = omp_get_wtime();
    Patch2D patch(Lx, Ly);
    auto states = patch.enumerate_valid();
    int N = (int)states.size();

    auto is_past = [&](int ox, int oy) -> bool {
        if (abs(ox - x0) + abs(oy - y0) > max_p_dist) return false;
        if (ord_mode == 0) return (oy < y0) || (oy == y0 && ox < x0);
        int d = ox + oy, d0 = x0 + y0;
        return (d < d0) || (d == d0 && ox < x0);
    };

    uint64_t mask_P = 0;
    int bit_hr = patch.h_id(x0 + 1, y0);
    int bit_hl = patch.h_id(x0, y0);
    int bit_vb = patch.v_id(x0, y0);

    for (int y = 0; y < Ly; ++y)
        for (int x = 0; x <= Lx; ++x) {
            int ox = x - 1, oy = y;
            if (!(ox == x0 && oy == y0) && is_past(ox, oy)) mask_P |= (1ULL << patch.h_id(x, y));
        }
    for (int y = 0; y <= Ly; ++y)
        for (int x = 0; x < Lx; ++x) {
            int ox = x, oy = y - 1;
            if (!(ox == x0 && oy == y0) && is_past(ox, oy)) mask_P |= (1ULL << patch.v_id(x, y));
        }

    struct SymOp { int fl, mx, my, sw; };
    vector<SymOp> G;
    int max_sw = (Lx == Ly) ? 1 : 0;
    for (int fl = 0; fl <= 1; ++fl)
        for (int mx = 0; mx <= 1; ++mx)
            for (int my = 0; my <= 1; ++my)
                for (int sw = 0; sw <= max_sw; ++sw)
                    G.push_back({fl, mx, my, sw});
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
            uint64_t t = patch.apply_sym(states[i], op.fl, op.mx, op.my, op.sw);
            int idx = state_idx[t];
            if (orbit_of[idx] == -1) { orbit_of[idx] = oid; cnt++; }
        }
        orb_size.push_back(cnt);
    }
    int nO = (int)orb_rep.size();

    unordered_map<uint64_t, int> p_to_uid;
    int n_u = 0;
    struct QRef { int uid; int branch; };
    vector<vector<QRef>> orb_qrefs(nO);

    for (int o = 0; o < nO; ++o) {
        uint64_t s0 = orb_rep[o];
        for (const auto& op : G) {
            uint64_t s = patch.apply_sym(s0, op.fl, op.mx, op.my, op.sw);
            int sum_in = ((s >> bit_hl) & 1) + ((s >> bit_vb) & 1);
            if (sum_in == 1) {
                uint64_t kp = s & mask_P;
                uint64_t kpf = (~kp) & mask_P;
                int branch = ((s >> bit_hr) & 1) ? +1 : -1;
                if (kpf < kp) { kp = kpf; branch = -branch; }
                auto it = p_to_uid.find(kp);
                int uid;
                if (it == p_to_uid.end()) { uid = n_u++; p_to_uid[kp] = uid; }
                else uid = it->second;
                orb_qrefs[o].push_back({uid, branch});
            }
        }
    }

    // Compact shift constraints (deduplicated modulo flip & transverse mirror!)
    struct FEntry { int feat; double coef; };
    vector<vector<FEntry>> orb_feats(nO);
    int n_theta = 0;

    auto add_sub_constraint = [&](auto&& extractA, auto&& extractB, auto&& canon_sub) {
        unordered_map<uint64_t, int> f_map;
        for (int o = 0; o < nO; ++o) {
            uint64_t s0 = orb_rep[o];
            unordered_map<int, double> acc;
            for (const auto& op : G) {
                uint64_t s = patch.apply_sym(s0, op.fl, op.mx, op.my, op.sw);
                uint64_t a = canon_sub(extractA(s));
                uint64_t b = canon_sub(extractB(s));
                if (a == b) continue;
                auto get_f = [&](uint64_t k) {
                    auto it = f_map.find(k);
                    if (it != f_map.end()) return it->second;
                    int id = n_theta++;
                    f_map[k] = id;
                    return id;
                };
                acc[get_f(a)] += inv_nG;
                acc[get_f(b)] -= inv_nG;
            }
            for (auto& [fid, val] : acc)
                if (fabs(val) > 1e-12) orb_feats[o].push_back({fid, val});
        }
    };

    if (Lx >= 2) {
        Patch2D sub(Lx - 1, Ly);
        auto canon = [&](uint64_t k) {
            uint64_t best = k;
            for (int fl = 0; fl <= 1; ++fl)
                for (int my = 0; my <= 1; ++my)
                    best = min(best, sub.apply_sym(k, fl, 0, my, 0));
            return best;
        };
        add_sub_constraint([&](uint64_t s) { return patch.extract_sub(s, 0, 0, Lx - 1, Ly); },
                           [&](uint64_t s) { return patch.extract_sub(s, 1, 0, Lx - 1, Ly); },
                           canon);
    }
    if (Ly >= 2 && Lx != Ly) {
        Patch2D sub(Lx, Ly - 1);
        auto canon = [&](uint64_t k) {
            uint64_t best = k;
            for (int fl = 0; fl <= 1; ++fl)
                for (int mx = 0; mx <= 1; ++mx)
                    best = min(best, sub.apply_sym(k, fl, mx, 0, 0));
            return best;
        };
        add_sub_constraint([&](uint64_t s) { return patch.extract_sub(s, 0, 0, Lx, Ly - 1); },
                           [&](uint64_t s) { return patch.extract_sub(s, 0, 1, Lx, Ly - 1); },
                           canon);
    }
    if (Lx != Ly) {
        int Lmin = min(Lx, Ly);
        Patch2D sq(Lmin, Lmin);
        auto canon = [&](uint64_t k) {
            uint64_t best = k;
            for (int fl = 0; fl <= 1; ++fl)
                for (int mx = 0; mx <= 1; ++mx)
                    for (int my = 0; my <= 1; ++my)
                        best = min(best, sq.apply_sym(k, fl, mx, my, 0));
            return best;
        };
        add_sub_constraint([&](uint64_t s) { return patch.extract_sub(s, 0, 0, Lmin, Lmin); },
                           [&](uint64_t s) { return sq.apply_sym(patch.extract_sub(s, 0, 0, Lmin, Lmin), 0, 0, 0, 1); },
                           canon);
    }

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

    double best_cert = eval_exact_cert();
    // Phase 1: Joint smooth saddle-point search (Blahut-Arimoto u-updates at moderate eps with safe prior)
    vector<double> ba_eps = {0.08, 0.03, 0.012, 0.005, 0.002};
    for (double eps : ba_eps) {
        for (int r = 0; r < 6; ++r) {
            compute_c_u(u, c_u);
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
                if (nO > 3000 && nT > 1) {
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
            double D_cur = opt_th.minimize(theta, fg_th, (r == 0 ? 250 : 120), 1e-10);

            // Recompute p_orb at optimized theta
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
            // Safe Blahut-Arimoto target with prior proportional to 1/n_u
            double reg = 0.02 / max(1, n_u);
            vector<double> u_tgt(n_u);
            for (int j = 0; j < n_u; ++j) {
                double ut = log((w_pos[j] + reg) / (w_neg[j] + reg));
                u_tgt[j] = max(-6.0, min(6.0, ut));
            }
            // Line search on D_eps between u and u_tgt
            vector<double> u_try(n_u);
            double step = 1.0;
            for (int ls = 0; ls < 12; ++ls) {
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
    // Phase 2: Polish theta to exact LP optimum (eps -> 1e-5) with fixed u
    compute_c_u(u, c_u);
    for (double eps : {0.0005, 0.0001, 0.00002}) {
        LBFGS opt_th(n_theta, 30);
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
            if (nO > 3000 && nT > 1) {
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
        opt_th.minimize(theta, fg_th, 500, 1e-10);
        double cert = eval_exact_cert();
        if (cert < best_cert) best_cert = cert;
    }

    double lieb = pow(4.0 / 3.0, 1.5);
    double dt = omp_get_wtime() - t0;
    printf("Patch %dx%d target=(%d,%d) pdist=%2d | |Omega|=%7d | orbits=%6d | u=%5d th=%5d | "
           "CERTIFIED W <= %.7f (gap: %+.6f) [%.2fs]\n",
           Lx, Ly, x0, y0, max_p_dist,
           N, nO, n_u, n_theta, exp(best_cert), exp(best_cert) - lieb, dt);
    fflush(stdout);
}

int main() {
    printf("Lieb exact 2D Square Ice: W_2D = (4/3)^(3/2) = %.10f\n\n", pow(4.0 / 3.0, 1.5));
    solve_block_lbfgs(3, 3, 1, 2, 0, 2);
    solve_block_lbfgs(3, 3, 1, 2, 0, 99);
    solve_block_lbfgs(4, 4, 2, 3, 0, 2);
    solve_block_lbfgs(4, 4, 2, 3, 0, 3);
    solve_block_lbfgs(4, 4, 2, 2, 0, 2);
    return 0;
}
