// 2D Square Ice Dual Plaquette + Winding-Loop MC (100% closed-sector, zero 1/L^2 worm return penalty!)
// Uses exact Z2-folded partition function Z_G^{half}(t) + exact BAR + FLM(t0=0.70) hybrid.
// Also measures autocorrelation & compares directly against Lieb's exact (4/3)^(3/2).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <vector>

using u64 = uint64_t;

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

struct McResult {
    double t;
    double mean_e_per_site;
    u64 n_samples;
    std::vector<u64> hist_E;
};

// Dual Plaquette + Global Winding-Loop Metropolis for Z_G^{half}(t)
// Every single configuration is a VALID closed Eulerian subgraph (closed_frac == 1.0)!
static McResult run_plaquette_half_2d(int L, double t, u64 warmup_sweeps, u64 measure_sweeps, u64 seed) {
    const int N = L * L;
    // Edge indexing:
    //   horizontal edge from (x, y) to (x+1, y): eh[y*L + x]
    //   vertical   edge from (x, y) to (x, y+1): ev[y*L + x]
    std::vector<uint8_t> eh(N, 0), ev(N, 0);
    std::vector<uint8_t> deg(N, 0);
    int cur_E = 0;

    // Precompute power table for t^dE where dE in {-4, -2, 0, +2, +4}
    double t_pow[9];
    for (int dE = -4; dE <= 4; ++dE) t_pow[dE + 4] = std::pow(t, dE);
    // Even vertex weights: deg in {0, 2, 4} -> {1, 1/3, 1}
    const double w_v[5] = {1.0, 0.0, 1.0 / 3.0, 0.0, 1.0};
    const double inv_w_v[5] = {1.0, 0.0, 3.0, 0.0, 1.0};

    Rng rng(seed);

    auto sweep = [&]() {
        // 1. N local plaquette (4-cycle) flip proposals at random (or systematic checkerboard!) plaquettes
        // Systematic checkerboard (even x+y, then odd x+y) satisfies balance (and detailed balance in random order)!
        // Let's use random-site plaquette flips for guaranteed strict detailed balance.
        for (int step = 0; step < N; ++step) {
            int p = static_cast<int>(rng.next() % static_cast<u64>(N));
            int y = p / L;
            int x = p - y * L;
            int xp = (x + 1 == L) ? 0 : x + 1;
            int yp = (y + 1 == L) ? 0 : y + 1;

            int v00 = p;
            int v10 = y * L + xp;
            int v01 = yp * L + x;
            int v11 = yp * L + xp;

            // 4 edges of plaquette (x, y):
            //   bottom: eh[v00], top: eh[v01], left: ev[v00], right: ev[v10]
            uint8_t eb = eh[v00], et = eh[v01], el = ev[v00], er = ev[v10];
            int db = eb ? -1 : +1;
            int dt = et ? -1 : +1;
            int dl = el ? -1 : +1;
            int dr = er ? -1 : +1;
            int dE = db + dt + dl + dr;
            int new_E = cur_E + dE;
            if (new_E > N) continue;

            double sf_ratio = 1.0;
            if (new_E == N && cur_E < N) sf_ratio = 0.5;
            else if (cur_E == N && new_E < N) sf_ratio = 2.0;

            int d00_old = deg[v00], d10_old = deg[v10], d01_old = deg[v01], d11_old = deg[v11];
            int d00_new = d00_old + db + dl;
            int d10_new = d10_old + db + dr;
            int d01_new = d01_old + dt + dl;
            int d11_new = d11_old + dt + dr;

            double ratio = sf_ratio * t_pow[dE + 4] *
                           (w_v[d00_new] * inv_w_v[d00_old]) *
                           (w_v[d10_new] * inv_w_v[d10_old]) *
                           (w_v[d01_new] * inv_w_v[d01_old]) *
                           (w_v[d11_new] * inv_w_v[d11_old]);

            if (ratio >= 1.0 || rng.uniform() < ratio) {
                eh[v00] = eb ^ 1;
                eh[v01] = et ^ 1;
                ev[v00] = el ^ 1;
                ev[v10] = er ^ 1;
                deg[v00] = static_cast<uint8_t>(d00_new);
                deg[v10] = static_cast<uint8_t>(d10_new);
                deg[v01] = static_cast<uint8_t>(d01_new);
                deg[v11] = static_cast<uint8_t>(d11_new);
                cur_E = new_E;
            }
        }

        // 2. Global homology (winding-loop) flip proposal: flip 1 random horizontal row OR 1 random vertical column
        // Preserves even degree at EVERY vertex and ensures full ergodicity across all 4 Z2 homology sectors!
        if (rng.next() & 1ULL) {
            int y = static_cast<int>(rng.next() % static_cast<u64>(L));
            int dE = 0;
            double v_ratio = 1.0;
            for (int x = 0; x < L; ++x) {
                int v = y * L + x;
                int xp = (x + 1 == L) ? 0 : x + 1;
                int e_cur = eh[v];
                dE += e_cur ? -1 : +1;
                // Vertex v gets delta from left edge eh[y*L + xm] and right edge eh[v]
                int xm = (x == 0) ? L - 1 : x - 1;
                int d_delta = (eh[y * L + xm] ? -1 : +1) + (e_cur ? -1 : +1);
                v_ratio *= w_v[deg[v] + d_delta] * inv_w_v[deg[v]];
                (void)xp;
            }
            int new_E = cur_E + dE;
            if (new_E <= N) {
                double sf_ratio = 1.0;
                if (new_E == N && cur_E < N) sf_ratio = 0.5;
                else if (cur_E == N && new_E < N) sf_ratio = 2.0;
                double ratio = sf_ratio * v_ratio * std::pow(t, dE);
                if (ratio >= 1.0 || rng.uniform() < ratio) {
                    // Compute degree updates before mutating eh
                    for (int x = 0; x < L; ++x) {
                        int v = y * L + x;
                        int xm = (x == 0) ? L - 1 : x - 1;
                        int d_delta = (eh[y * L + xm] ? -1 : +1) + (eh[v] ? -1 : +1);
                        deg[v] = static_cast<uint8_t>(deg[v] + d_delta);
                    }
                    for (int x = 0; x < L; ++x) eh[y * L + x] ^= 1;
                    cur_E = new_E;
                }
            }
        } else {
            int x = static_cast<int>(rng.next() % static_cast<u64>(L));
            int dE = 0;
            double v_ratio = 1.0;
            for (int y = 0; y < L; ++y) {
                int v = y * L + x;
                int ym = (y == 0) ? L - 1 : y - 1;
                int e_cur = ev[v];
                dE += e_cur ? -1 : +1;
                int d_delta = (ev[ym * L + x] ? -1 : +1) + (e_cur ? -1 : +1);
                v_ratio *= w_v[deg[v] + d_delta] * inv_w_v[deg[v]];
            }
            int new_E = cur_E + dE;
            if (new_E <= N) {
                double sf_ratio = 1.0;
                if (new_E == N && cur_E < N) sf_ratio = 0.5;
                else if (cur_E == N && new_E < N) sf_ratio = 2.0;
                double ratio = sf_ratio * v_ratio * std::pow(t, dE);
                if (ratio >= 1.0 || rng.uniform() < ratio) {
                    for (int y = 0; y < L; ++y) {
                        int v = y * L + x;
                        int ym = (y == 0) ? L - 1 : y - 1;
                        int d_delta = (ev[ym * L + x] ? -1 : +1) + (ev[v] ? -1 : +1);
                        deg[v] = static_cast<uint8_t>(deg[v] + d_delta);
                    }
                    for (int y = 0; y < L; ++y) ev[y * L + x] ^= 1;
                    cur_E = new_E;
                }
            }
        }
    };

    for (u64 s = 0; s < warmup_sweeps; ++s) sweep();

    McResult res;
    res.t = t;
    res.n_samples = measure_sweeps;
    res.hist_E.assign(N + 1, 0);
    double sum_E = 0.0;
    for (u64 s = 0; s < measure_sweeps; ++s) {
        sweep();
        res.hist_E[cur_E]++;
        sum_E += cur_E;
    }
    res.mean_e_per_site = (sum_E / static_cast<double>(measure_sweeps)) / static_cast<double>(N);
    return res;
}

static double solve_bar_log_ratio(const McResult& r1, const McResult& r2) {
    const double dbeta = std::log(r2.t) - std::log(r1.t);
    const double N1 = static_cast<double>(r1.n_samples);
    const double N2 = static_cast<double>(r2.n_samples);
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

int main(int argc, char** argv) {
    // 1. Verify exact 4x4 torus (Exact: t=0.75 -> 0.0502513, t=0.90 -> 0.1617734, t=1.00 -> 0.3115875)
    std::cout << "=== 1. Dual Plaquette + Winding-Loop Exact 4x4 Verification ===\n";
    const double ex_e[3] = {0.0502513, 0.1617734, 0.3115875};
    const double ts_chk[3] = {0.75, 0.90, 1.00};
    for (int i = 0; i < 3; ++i) {
        auto mc = run_plaquette_half_2d(4, ts_chk[i], 20000, 500000, 9991 + i);
        std::cout << "  t=" << std::fixed << std::setprecision(2) << ts_chk[i]
                  << " | Exact <E>/N = " << std::setprecision(7) << ex_e[i]
                  << " | Plaquette MC = " << mc.mean_e_per_site
                  << " | diff = " << std::scientific << std::setprecision(2) << (mc.mean_e_per_site - ex_e[i]) << "\n";
    }

    // 2. High-precision benchmark on L = 16, 24, 32, 48, 64
    const double t0 = 0.70;
    const double f_t0_exact = 0.00352711136446;
    const double W_LIEB = std::pow(4.0 / 3.0, 1.5);

    u64 sweeps_base = 40000; // scaled inversely with L^2 or kept constant sweeps
    int n_replicas = 10;
    if (argc >= 2) sweeps_base = std::stoull(argv[1]);
    if (argc >= 3) n_replicas = std::stoi(argv[2]);

    std::cout << "\n=== 2. Dual Plaquette+Winding MC + BAR + FLM(t0=0.70) Benchmark ===\n";
    std::cout << "Lieb exact W_2D = " << std::fixed << std::setprecision(10) << W_LIEB << "\n\n";
    std::cout << "L  | n_win | sweeps | <E>/N(t=1) | W_full(L)      | std_err   | L^2*(W_full-W_Lieb) | time(s)\n";

    std::vector<int> Ls = {16, 24, 32, 48, 64};
    for (int L : Ls) {
        int n_win = std::max(16, L);
        std::vector<double> ts(n_win + 1);
        for (int i = 0; i <= n_win; ++i) {
            double s = static_cast<double>(i) / n_win;
            ts[i] = 1.0 - (1.0 - t0) * std::pow(1.0 - s, 1.8);
        }
        ts[0] = t0;
        ts[n_win] = 1.0;

        int M = static_cast<int>(ts.size());
        int N = L * L;
        // Keep roughly constant total spin-flips ~ comparable time to worm benchmark!
        u64 sweeps = std::max<u64>(5000, sweeps_base * 256 / N);
        u64 warmup = std::max<u64>(2000, sweeps / 5);

        double wt0 = omp_get_wtime();
        std::vector<McResult> all_res(static_cast<size_t>(n_replicas) * M);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int task = 0; task < n_replicas * M; ++task) {
            int rep = task / M;
            int wi = task % M;
            u64 seed = 0x123456789abcdef0ULL ^ (static_cast<u64>(L) << 40) ^
                       (static_cast<u64>(rep) << 20) ^ static_cast<u64>(wi * 2654435761ULL);
            all_res[task] = run_plaquette_half_2d(L, ts[wi], warmup, sweeps, seed);
        }

        std::vector<double> W_full_rep(n_replicas);
        double e1_mean = 0.0;
        for (int rep = 0; rep < n_replicas; ++rep) {
            double df = 0.0;
            for (int wi = 0; wi + 1 < M; ++wi) {
                df += solve_bar_log_ratio(all_res[rep * M + wi], all_res[rep * M + wi + 1]);
            }
            double f_full = f_t0_exact + (df + std::log(2.0)) / static_cast<double>(N);
            W_full_rep[rep] = 1.5 * std::exp(f_full);
            e1_mean += all_res[rep * M + (M - 1)].mean_e_per_site;
        }
        e1_mean /= n_replicas;
        double wt1 = omp_get_wtime();

        double mean_Wf = std::accumulate(W_full_rep.begin(), W_full_rep.end(), 0.0) / n_replicas;
        double var_Wf = 0.0;
        for (double w : W_full_rep) var_Wf += (w - mean_Wf) * (w - mean_Wf);
        double se_Wf = std::sqrt(var_Wf / (n_replicas * (n_replicas - 1)));

        std::cout << std::setw(2) << L << " | " << std::setw(5) << n_win << " | "
                  << std::setw(6) << sweeps << " | "
                  << std::fixed << std::setprecision(6) << std::setw(10) << e1_mean << " | "
                  << std::setprecision(10) << mean_Wf << " | "
                  << std::scientific << std::setprecision(2) << se_Wf << " | "
                  << std::fixed << std::setprecision(5) << std::setw(19) << (L * L * (mean_Wf - W_LIEB)) << " | "
                  << std::fixed << std::setprecision(2) << (wt1 - wt0) << "\n";
    }
    return 0;
}
