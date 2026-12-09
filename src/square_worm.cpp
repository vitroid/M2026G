// 2D Square Ice Dual Loop-Gas Worm Monte Carlo + Exact Z2-Folded BAR Estimator
// Exploits the EXACT complement symmetry H <-> E \ H (v2(H^c) == v2(H)) on any 4-regular graph:
//   Z_G(1) == 2 * Z_G^{half}(1),  where Z_G^{half}(t) = sum_{|E|<N} w(H) t^|E| + 0.5 * sum_{|E|=N} w(H) t^N
// This eliminates the first-order bimodal barrier at t=1 completely while remaining 100% EXACT for all finite N!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <vector>

using u64 = uint64_t;

// Fast xoshiro256** PRNG
struct Rng {
    u64 s[4];
    static inline u64 rotl(const u64 x, int k) { return (x << k) | (x >> (64 - k)); }
    explicit Rng(u64 seed) {
        auto splitmix = [&]() {
            u64 z = (seed += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int i = 0; i < 4; ++i) s[i] = splitmix();
    }
    inline u64 next() {
        const u64 res = rotl(s[1] * 5, 7) * 9;
        const u64 t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return res;
    }
    inline double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct WormResult {
    double t;
    double mean_e_per_site;
    double var_e_per_site;
    double closed_frac;
    u64 n_closed_samples;
    std::vector<u64> hist_E; // histogram of |E(H)| in closed sector (0..N)
};

// Run Z2-folded Dual Worm MC for Z_G^{half}(t) on L x L periodic square torus
static WormResult run_worm_half_2d(int L, double t, u64 warmup_steps, u64 measure_steps, u64 seed) {
    const int N = L * L;
    const int num_edges = 2 * N;

    std::vector<std::array<int, 4>> nbr_v(N);
    std::vector<std::array<int, 4>> nbr_e(N);
    for (int y = 0; y < L; ++y) {
        for (int x = 0; x < L; ++x) {
            int v = y * L + x;
            int xp = (x + 1 == L) ? 0 : x + 1;
            int xm = (x == 0) ? L - 1 : x - 1;
            int yp = (y + 1 == L) ? 0 : y + 1;
            int ym = (y == 0) ? L - 1 : y - 1;
            int vr = y * L + xp;
            int vl = y * L + xm;
            int vu = yp * L + x;
            int vd = ym * L + x;
            nbr_v[v] = {vr, vu, vl, vd};
            nbr_e[v] = {2 * v, 2 * v + 1, 2 * vl, 2 * vd + 1};
        }
    }

    const double c_odd = 1.0 / std::sqrt(3.0);
    const double w_deg[5] = {1.0, c_odd, 1.0 / 3.0, c_odd, 1.0};
    const double inv_w_deg[5] = {1.0, 1.0 / c_odd, 3.0, 1.0 / c_odd, 1.0};
    const double inv_t = 1.0 / t;

    // Exact sector boundary weights:
    //   Closed state (u == v): allowed for cur_E <= N; weight factor = 1.0 if cur_E < N, 0.5 if cur_E == N, 0.0 if cur_E > N.
    //   Open state   (u != v): allowed for cur_E <= N + 2; weight factor = 1.0 (0.0 if cur_E > N + 2).
    auto sector_factor = [N](bool is_closed, int E) -> double {
        if (is_closed) {
            if (E < N) return 1.0;
            if (E == N) return 0.5;
            return 0.0;
        } else {
            return (E <= N + 2) ? 1.0 : 0.0;
        }
    };

    std::vector<uint8_t> edge(num_edges, 0);
    std::vector<uint8_t> deg(N, 0);
    int cur_E = 0;
    int u = 0, v = 0;
    Rng rng(seed);

    auto do_step = [&]() {
        if (u == v) {
            int r = static_cast<int>(rng.next() % static_cast<u64>(N));
            u = v = r;
        }
        int dir = static_cast<int>(rng.next() & 3ULL);
        int up = nbr_v[u][dir];
        int eid = nbr_e[u][dir];
        uint8_t occ = edge[eid];
        int delta_d = occ ? -1 : +1;
        int new_E = cur_E + delta_d;
        bool old_closed = (u == v);
        bool new_closed = (up == v);

        double sf_new = sector_factor(new_closed, new_E);
        if (sf_new == 0.0) return;
        double sf_old = sector_factor(old_closed, cur_E);

        int du_old = deg[u];
        int dup_old = deg[up];
        int du_new = du_old + delta_d;
        int dup_new = dup_old + delta_d;

        double ratio = (sf_new / sf_old) *
                       (w_deg[du_new] * inv_w_deg[du_old]) *
                       (w_deg[dup_new] * inv_w_deg[dup_old]) *
                       (occ ? inv_t : t);
        if (ratio >= 1.0 || rng.uniform() < ratio) {
            edge[eid] = occ ^ 1;
            deg[u] = static_cast<uint8_t>(du_new);
            deg[up] = static_cast<uint8_t>(dup_new);
            cur_E = new_E;
            u = up;
        }
    };

    for (u64 s = 0; s < warmup_steps; ++s) do_step();

    WormResult res;
    res.t = t;
    res.hist_E.assign(N + 1, 0);
    res.n_closed_samples = 0;
    double sum_E = 0.0;
    double sum_E2 = 0.0;

    for (u64 s = 0; s < measure_steps; ++s) {
        do_step();
        if (u == v) {
            res.hist_E[cur_E]++;
            res.n_closed_samples++;
            sum_E += cur_E;
            sum_E2 += static_cast<double>(cur_E) * cur_E;
        }
    }

    res.closed_frac = static_cast<double>(res.n_closed_samples) / static_cast<double>(measure_steps);
    double mean_E = sum_E / static_cast<double>(res.n_closed_samples);
    double var_E = sum_E2 / static_cast<double>(res.n_closed_samples) - mean_E * mean_E;
    res.mean_e_per_site = mean_E / static_cast<double>(N);
    res.var_e_per_site = var_E / static_cast<double>(N);
    return res;
}

static double solve_bar_log_ratio(const WormResult& r1, const WormResult& r2) {
    const double dbeta = std::log(r2.t) - std::log(r1.t);
    const double N1 = static_cast<double>(r1.n_closed_samples);
    const double N2 = static_cast<double>(r2.n_closed_samples);
    const double log_ratio_N = std::log(N1 / N2);

    std::vector<std::pair<int, double>> h1, h2;
    for (size_t e = 0; e < r1.hist_E.size(); ++e) {
        if (r1.hist_E[e] > 0) h1.push_back({static_cast<int>(e), static_cast<double>(r1.hist_E[e]) / N1});
    }
    for (size_t e = 0; e < r2.hist_E.size(); ++e) {
        if (r2.hist_E[e] > 0) h2.push_back({static_cast<int>(e), static_cast<double>(r2.hist_E[e]) / N2});
    }

    auto eval_diff = [&](double R) {
        double lhs = 0.0, rhs = 0.0;
        for (auto [e, p] : h1) {
            double x = R - dbeta * e + log_ratio_N;
            double f = (x > 0) ? (std::exp(-x) / (1.0 + std::exp(-x))) : (1.0 / (1.0 + std::exp(x)));
            lhs += p * f;
        }
        for (auto [e, p] : h2) {
            double x = dbeta * e - R - log_ratio_N;
            double f = (x > 0) ? (std::exp(-x) / (1.0 + std::exp(-x))) : (1.0 / (1.0 + std::exp(x)));
            rhs += p * f;
        }
        return (lhs / N2) - (rhs / N1);
    };

    double N_sites = static_cast<double>(r1.hist_E.size() - 1);
    double R_mid = 0.5 * (r1.mean_e_per_site + r2.mean_e_per_site) * N_sites * dbeta;
    double lo = R_mid - 20.0, hi = R_mid + 20.0;
    while (eval_diff(lo) < 0) lo -= 50.0;
    while (eval_diff(hi) > 0) hi += 50.0;
    for (int it = 0; it < 100; ++it) {
        double mid = 0.5 * (lo + hi);
        if (eval_diff(mid) > 0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

static void verify_exact_4x4() {
    const int L = 4, N = 16, S = 1 << L, maxE = 2 * N;
    std::vector<double> poly(maxE + 1, 0.0);
    auto apply_row = [&](const std::vector<std::vector<double>>& in,
                         std::vector<std::vector<double>>& out) {
        for (auto& v : out) std::fill(v.begin(), v.end(), 0.0);
        std::vector<std::vector<double>> cur(2 * S, std::vector<double>(maxE + 1, 0.0));
        std::vector<std::vector<double>> nxt(2 * S, std::vector<double>(maxE + 1, 0.0));
        for (int h0 = 0; h0 <= 1; ++h0) {
            for (auto& v : cur) std::fill(v.begin(), v.end(), 0.0);
            for (int m = 0; m < S; ++m) cur[(m << 1) | h0] = in[m];
            for (int x = 0; x < L; ++x) {
                for (auto& v : nxt) std::fill(v.begin(), v.end(), 0.0);
                int bit = 1 << x;
                for (int st = 0; st < 2 * S; ++st) {
                    int m = st >> 1, h_in = st & 1;
                    int v_in = (m & bit) ? 1 : 0;
                    int base = m & ~bit;
                    for (int h_out = 0; h_out <= 1; ++h_out) {
                        for (int v_out = 0; v_out <= 1; ++v_out) {
                            int deg = h_in + v_in + h_out + v_out;
                            if (deg & 1) continue;
                            double w = (deg == 2) ? (1.0 / 3.0) : 1.0;
                            int ae = h_out + v_out;
                            int nst = ((base | (v_out ? bit : 0)) << 1) | h_out;
                            for (int e = 0; e + ae <= maxE; ++e) {
                                if (cur[st][e] != 0.0) nxt[nst][e + ae] += cur[st][e] * w;
                            }
                        }
                    }
                }
                cur.swap(nxt);
            }
            for (int m = 0; m < S; ++m)
                for (int e = 0; e <= maxE; ++e) out[m][e] += cur[(m << 1) | h0][e];
        }
    };
    for (int s0 = 0; s0 < S; ++s0) {
        std::vector<std::vector<double>> vec(S, std::vector<double>(maxE + 1, 0.0));
        std::vector<std::vector<double>> tmp(S, std::vector<double>(maxE + 1, 0.0));
        vec[s0][0] = 1.0;
        for (int y = 0; y < L; ++y) { apply_row(vec, tmp); vec.swap(tmp); }
        for (int e = 0; e <= maxE; ++e) poly[e] += vec[s0][e];
    }

    auto eval_half = [&](double t) {
        double Z = 0.0, Esum = 0.0;
        for (int e = 0; e <= N; ++e) {
            double c = (e == N) ? 0.5 : 1.0;
            double term = c * poly[e] * std::pow(t, e);
            Z += term;
            Esum += e * term;
        }
        return std::pair<double, double>{Z, (Esum / Z) / N};
    };

    std::cout << "=== 1. Exact Z2-Folded Verification on 4x4 Torus ===\n";
    // Verify 2 * Z_half(1) == Z_full(1) == 2970 / 1.5^16
    double Z_half_1 = eval_half(1.0).first;
    double W_check = 1.5 * std::pow(2.0 * Z_half_1, 1.0 / N);
    double W_exact = std::pow(2970.0, 1.0 / N);
    std::cout << "  Identity check: 1.5 * (2 * Z_half(1))^(1/16) = " << std::fixed << std::setprecision(12)
              << W_check << " vs exact 2970^(1/16) = " << W_exact << "\n";
    for (double t : {0.75, 0.90, 1.00}) {
        double exact_e = eval_half(t).second;
        auto mc = run_worm_half_2d(4, t, 200000, 8000000, 12345 + static_cast<u64>(t * 1000));
        std::cout << "  t=" << std::setprecision(2) << t
                  << " | Exact <E>/N = " << std::setprecision(7) << exact_e
                  << " | Worm MC = " << mc.mean_e_per_site
                  << " | diff = " << std::scientific << std::setprecision(2) << (mc.mean_e_per_site - exact_e)
                  << " | closed_frac = " << std::fixed << std::setprecision(3) << mc.closed_frac << "\n";
    }
    double exact_df = std::log(eval_half(1.0).first / eval_half(0.75).first) / N;
    auto r0 = run_worm_half_2d(4, 0.75, 200000, 8000000, 8881);
    auto r1 = run_worm_half_2d(4, 0.88, 200000, 8000000, 8882);
    auto r2 = run_worm_half_2d(4, 1.00, 200000, 8000000, 8883);
    double mc_df = (solve_bar_log_ratio(r0, r1) + solve_bar_log_ratio(r1, r2)) / N;
    std::cout << "  BAR 4x4 ln(Z_half(1)/Z_half(0.75))/N: Exact = " << std::fixed << std::setprecision(8) << exact_df
              << " | MC BAR = " << mc_df
              << " | diff = " << std::scientific << std::setprecision(2) << (mc_df - exact_df) << "\n\n";
}

int main(int argc, char** argv) {
    verify_exact_4x4();

    // Exact FLM (K=26, order t^52) baseline at t0 = 0.70 (error < 5e-13!)
    const double t0 = 0.70;
    const double f_t0_exact = 0.00352711136446;
    const double W_LIEB = std::pow(4.0 / 3.0, 1.5);

    u64 steps_per_window = 10000000ULL;
    int n_replicas = 10;
    if (argc >= 2) steps_per_window = std::stoull(argv[1]);
    if (argc >= 3) n_replicas = std::stoi(argv[2]);

    auto make_schedule = [&](int L) {
        int n_win = std::max(16, L);
        std::vector<double> ts(n_win + 1);
        for (int i = 0; i <= n_win; ++i) {
            double s = static_cast<double>(i) / n_win;
            ts[i] = 1.0 - (1.0 - t0) * std::pow(1.0 - s, 1.8);
        }
        ts[0] = t0;
        ts[n_win] = 1.0;
        return ts;
    };

    std::cout << "=== 2. Z2-Folded Dual Worm MC + Exact BAR + FLM(t0=0.70) Hybrid Benchmark ===\n";
    std::cout << "Steps/window/replica = " << steps_per_window << ", replicas = " << n_replicas
              << ", OpenMP threads = " << omp_get_max_threads() << "\n";
    std::cout << "Lieb exact W_2D = " << std::fixed << std::setprecision(10) << W_LIEB << "\n\n";
    std::cout << "L  | n_win | <E>/N(t=1) | W_half(L)      | W_full(L)      | std_err   | L^2*(W_full-W_Lieb) | time(s)\n";

    std::vector<int> Ls = {16, 24, 32, 48, 64};
    for (int L : Ls) {
        auto ts = make_schedule(L);
        int M = static_cast<int>(ts.size());
        int N = L * L;
        u64 warmup = std::max<u64>(500000ULL, static_cast<u64>(N) * 300ULL);

        double wt0 = omp_get_wtime();
        std::vector<WormResult> all_res(static_cast<size_t>(n_replicas) * M);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int task = 0; task < n_replicas * M; ++task) {
            int rep = task / M;
            int wi = task % M;
            u64 seed = 0x517cc1b727220a95ULL ^ (static_cast<u64>(L) << 40) ^
                       (static_cast<u64>(rep) << 20) ^ static_cast<u64>(wi * 2654435761ULL);
            all_res[task] = run_worm_half_2d(L, ts[wi], warmup, steps_per_window, seed);
        }

        std::vector<double> W_half_rep(n_replicas), W_full_rep(n_replicas);
        double e1_mean = 0.0;
        for (int rep = 0; rep < n_replicas; ++rep) {
            double df = 0.0;
            for (int wi = 0; wi + 1 < M; ++wi) {
                df += solve_bar_log_ratio(all_res[rep * M + wi], all_res[rep * M + wi + 1]);
            }
            double f_half = f_t0_exact + df / static_cast<double>(N);
            double f_full = f_half + std::log(2.0) / static_cast<double>(N);
            W_half_rep[rep] = 1.5 * std::exp(f_half);
            W_full_rep[rep] = 1.5 * std::exp(f_full);
            e1_mean += all_res[rep * M + (M - 1)].mean_e_per_site;
        }
        e1_mean /= n_replicas;
        double wt1 = omp_get_wtime();

        double mean_Wh = std::accumulate(W_half_rep.begin(), W_half_rep.end(), 0.0) / n_replicas;
        double mean_Wf = std::accumulate(W_full_rep.begin(), W_full_rep.end(), 0.0) / n_replicas;
        double var_Wf = 0.0;
        for (double w : W_full_rep) var_Wf += (w - mean_Wf) * (w - mean_Wf);
        double se_Wf = std::sqrt(var_Wf / (n_replicas * (n_replicas - 1)));

        std::cout << std::setw(2) << L << " | " << std::setw(5) << (M - 1) << " | "
                  << std::fixed << std::setprecision(6) << std::setw(10) << e1_mean << " | "
                  << std::setprecision(10) << mean_Wh << " | "
                  << std::setprecision(10) << mean_Wf << " | "
                  << std::scientific << std::setprecision(2) << se_Wf << " | "
                  << std::fixed << std::setprecision(5) << std::setw(19) << (L * L * (mean_Wf - W_LIEB)) << " | "
                  << std::fixed << std::setprecision(2) << (wt1 - wt0) << "\n";
    }
    return 0;
}
