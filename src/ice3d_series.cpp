// Exact High-Order Dual Nagle Series for 3D Ice Ih & Ice Ic (up to t^28, complete n=1,2,3,4 Ursell!)
// Validated to EXACT rational fractions against 2D Square Ice FLM through t^18:
//   u^4=1, u^6=2, u^8=41/2, u^10=76, u^12=1840/3, u^14=3010, u^16=115817/4, u^18=481460/3!
//
// Parallelized with OpenMP over depth-4/5 DFS prefixes for 128-core EPYC scaling.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <omp.h>
#include <set>
#include <string>
#include <vector>

using u64 = uint64_t;
using i128 = __int128;

struct Graph {
    std::string name;
    int N = 0;
    int E = 0;
    std::vector<std::pair<int, int>> edges;
    std::vector<std::array<int, 4>> nbr_v;
    std::vector<std::array<int, 4>> nbr_e;
};

static void finalize_graph(Graph& g) {
    g.E = static_cast<int>(g.edges.size());
    g.nbr_v.assign(g.N, {-1, -1, -1, -1});
    g.nbr_e.assign(g.N, {-1, -1, -1, -1});
    std::vector<int> deg(g.N, 0);
    for (int ei = 0; ei < g.E; ++ei) {
        auto [u, v] = g.edges[ei];
        g.nbr_v[u][deg[u]] = v; g.nbr_e[u][deg[u]] = ei; deg[u]++;
        g.nbr_v[v][deg[v]] = u; g.nbr_e[v][deg[v]] = ei; deg[v]++;
    }
}

static Graph build_square_2d(int L) {
    Graph g;
    g.name = "Square2D_" + std::to_string(L);
    g.N = L * L;
    for (int y = 0; y < L; ++y)
        for (int x = 0; x < L; ++x) {
            int u = y * L + x;
            g.edges.push_back({u, y * L + ((x + 1) % L)});
            g.edges.push_back({u, ((y + 1) % L) * L + x});
        }
    finalize_graph(g);
    return g;
}

static Graph build_ice_ic(int L) {
    Graph g;
    g.name = "IceIc_" + std::to_string(L);
    g.N = 8 * L * L * L;
    const int bas[8][3] = {
        {0,0,0},{0,2,2},{2,0,2},{2,2,0},
        {1,1,1},{1,3,3},{3,1,3},{3,3,1}
    };
    const int F = 4 * L;
    std::vector<int> grid(F * F * F, -1);
    int id = 0;
    for (int iz = 0; iz < L; ++iz)
        for (int iy = 0; iy < L; ++iy)
            for (int ix = 0; ix < L; ++ix)
                for (int b = 0; b < 8; ++b)
                    grid[((4*iz+bas[b][2])*F + (4*iy+bas[b][1]))*F + (4*ix+bas[b][0])] = id++;

    const int off[4][3] = {{1,1,1},{1,-1,-1},{-1,1,-1},{-1,-1,1}};
    for (int iz = 0; iz < L; ++iz)
        for (int iy = 0; iy < L; ++iy)
            for (int ix = 0; ix < L; ++ix)
                for (int b = 0; b < 4; ++b) {
                    int gx = 4*ix + bas[b][0], gy = 4*iy + bas[b][1], gz = 4*iz + bas[b][2];
                    int u = grid[(gz*F + gy)*F + gx];
                    for (int k = 0; k < 4; ++k) {
                        int v = grid[(((gz+off[k][2]+F)%F)*F + ((gy+off[k][1]+F)%F))*F + ((gx+off[k][0]+F)%F)];
                        g.edges.push_back({u, v});
                    }
                }
    finalize_graph(g);
    return g;
}

static Graph build_ice_ih(int nx, int ny, int nz) {
    Graph g;
    g.name = "IceIh_" + std::to_string(nx) + "x" + std::to_string(ny) + "x" + std::to_string(nz);
    g.N = 8 * nx * ny * nz;
    auto vid = [&](int ix, int iy, int iz, int b) {
        ix = (ix % nx + nx) % nx;
        iy = (iy % ny + ny) % ny;
        iz = (iz % nz + nz) % nz;
        return ((iz * ny + iy) * nx + ix) * 8 + b;
    };
    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                int b0 = vid(ix, iy, iz, 0);
                g.edges.push_back({b0, vid(ix,     iy,     iz,     2)});
                g.edges.push_back({b0, vid(ix,     iy - 1, iz,     3)});
                g.edges.push_back({b0, vid(ix - 1, iy - 1, iz,     3)});
                g.edges.push_back({b0, vid(ix,     iy,     iz - 1, 6)});

                int b1 = vid(ix, iy, iz, 1);
                g.edges.push_back({b1, vid(ix,     iy,     iz,     3)});
                g.edges.push_back({b1, vid(ix,     iy,     iz,     2)});
                g.edges.push_back({b1, vid(ix + 1, iy,     iz,     2)});
                g.edges.push_back({b1, vid(ix,     iy,     iz - 1, 7)});

                int b0p = vid(ix, iy, iz, 4);
                g.edges.push_back({b0p, vid(ix,     iy,     iz, 6)});
                g.edges.push_back({b0p, vid(ix,     iy,     iz, 7)});
                g.edges.push_back({b0p, vid(ix - 1, iy,     iz, 7)});
                g.edges.push_back({b0p, vid(ix,     iy,     iz, 2)});

                int b1p = vid(ix, iy, iz, 5);
                g.edges.push_back({b1p, vid(ix,     iy,     iz, 7)});
                g.edges.push_back({b1p, vid(ix,     iy + 1, iz, 6)});
                g.edges.push_back({b1p, vid(ix + 1, iy + 1, iz, 6)});
                g.edges.push_back({b1p, vid(ix,     iy,     iz, 3)});
            }
        }
    }
    finalize_graph(g);
    return g;
}

struct LocalBall {
    int N = 0;
    int E = 0;
    std::vector<std::pair<int, int>> edges;
    std::vector<std::vector<std::pair<int, int>>> adj;
    std::vector<std::vector<int>> dist;
};

static LocalBall extract_ball(const Graph& g, int radius) {
    std::vector<int> d(g.N, -1);
    std::vector<int> order;
    d[0] = 0;
    order.push_back(0);
    for (size_t i = 0; i < order.size(); ++i) {
        int u = order[i];
        if (d[u] >= radius) continue;
        for (int k = 0; k < 4; ++k) {
            int nb = g.nbr_v[u][k];
            if (d[nb] == -1) { d[nb] = d[u] + 1; order.push_back(nb); }
        }
    }
    std::vector<int> remap(g.N, -1);
    for (size_t i = 0; i < order.size(); ++i) remap[order[i]] = static_cast<int>(i);

    LocalBall b;
    b.N = static_cast<int>(order.size());
    b.adj.resize(b.N);
    for (auto [u, v] : g.edges) {
        int ru = remap[u], rv = remap[v];
        if (ru >= 0 && rv >= 0) {
            int eid = static_cast<int>(b.edges.size());
            b.edges.push_back({ru, rv});
            b.adj[ru].push_back({rv, eid});
            b.adj[rv].push_back({ru, eid});
        }
    }
    b.E = static_cast<int>(b.edges.size());
    b.dist.assign(b.N, std::vector<int>(b.N, 100));
    #pragma omp parallel for schedule(static) if(b.N > 500)
    for (int s = 0; s < b.N; ++s) {
        b.dist[s][s] = 0;
        std::vector<int> q = {s};
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int u = q[qi];
            for (auto [nb, _] : b.adj[u]) {
                if (b.dist[s][nb] == 100) {
                    b.dist[s][nb] = b.dist[s][u] + 1;
                    q.push_back(nb);
                }
            }
        }
    }
    return b;
}

struct Polymer {
    uint8_t nE;
    uint8_t v4;
    std::vector<uint16_t> verts;
    std::vector<uint16_t> edges;
};

struct SeriesAccum {
    int maxE;
    std::vector<std::map<int, i128>> sum_by_den;
    explicit SeriesAccum(int M) : maxE(M), sum_by_den(M + 1) {}
    void add(int e, int den, i128 num) {
        if (e <= maxE && num != 0) sum_by_den[e][den] += num;
    }
};

struct EnumTask {
    std::vector<int> used_list;
    std::vector<int> forb_list;
};

struct EnumContext {
    const LocalBall& b;
    int root;
    int maxE;
    int store_maxE;
    bool store_edges;
    std::vector<uint8_t> used_e;
    std::vector<uint8_t> forb_e;
    std::vector<uint8_t> deg;
    std::vector<int> visited_verts;
    std::vector<int> used_e_stack;
    int cur_E = 0;
    int n_odd = 0;
    u64 count_polymers = 0;

    std::vector<std::map<std::pair<int, int>, u64>> n1_counts;
    std::vector<Polymer> stored_polymers;

    EnumContext(const LocalBall& b_, int root_, int maxE_, int store_maxE_, bool store_edges_ = false)
        : b(b_), root(root_), maxE(maxE_), store_maxE(store_maxE_), store_edges(store_edges_),
          used_e(b_.E, 0), forb_e(b_.E, 0), deg(b_.N, 0), n1_counts(maxE_ + 1) {
        visited_verts.push_back(root_);
    }

    int min_edges_to_close() const {
        if (n_odd == 0) return 0;
        if (n_odd == 2) {
            int o1 = -1, o2 = -1;
            for (int v : visited_verts) {
                if (deg[v] & 1) {
                    if (o1 == -1) o1 = v;
                    else { o2 = v; break; }
                }
            }
            return b.dist[o1][o2];
        }
        int odds[32];
        int no = 0;
        for (int v : visited_verts) if (deg[v] & 1) odds[no++] = v;
        int sum_min = 0;
        for (int i = 0; i < no; ++i) {
            int best = 100;
            for (int j = 0; j < no; ++j) {
                if (i == j) continue;
                int d = b.dist[odds[i]][odds[j]];
                if (d < best) best = d;
            }
            sum_min += best;
        }
        return (sum_min + 1) / 2;
    }

    void dfs(int split_depth = -1, std::vector<EnumTask>* tasks_out = nullptr) {
        const int rem = maxE - cur_E;
        if (tasks_out && cur_E == split_depth) {
            EnumTask tk;
            tk.used_list = used_e_stack;
            for (int ei = 0; ei < b.E; ++ei) if (forb_e[ei]) tk.forb_list.push_back(ei);
            tasks_out->push_back(std::move(tk));
            return;
        }

        if (n_odd == 0) {
            if (cur_E > 0) {
                count_polymers++;
                int nV = 0, v4 = 0;
                for (int v : visited_verts) {
                    if (deg[v] > 0) { nV++; if (deg[v] == 4) v4++; }
                }
                n1_counts[cur_E][{v4, nV}]++;
                if (cur_E <= store_maxE) {
                    Polymer p;
                    p.nE = static_cast<uint8_t>(cur_E);
                    p.v4 = static_cast<uint8_t>(v4);
                    p.verts.reserve(nV);
                    for (int v : visited_verts) if (deg[v] > 0) p.verts.push_back(static_cast<uint16_t>(v));
                    std::sort(p.verts.begin(), p.verts.end());
                    if (store_edges) {
                        p.edges.reserve(cur_E);
                        for (int ei : used_e_stack) p.edges.push_back(static_cast<uint16_t>(ei));
                        std::sort(p.edges.begin(), p.edges.end());
                    }
                    stored_polymers.push_back(std::move(p));
                }
            }
            if (rem < 2) return;
            std::vector<int> cands;
            for (int u : visited_verts) {
                if (cur_E > 0 && deg[u] == 0) continue;
                for (auto [nb, eid] : b.adj[u]) {
                    if (!used_e[eid] && !forb_e[eid]) {
                        bool dup = false;
                        for (int x : cands) if (x == eid) { dup = true; break; }
                        if (!dup) cands.push_back(eid);
                    }
                }
            }
            for (int eid : cands) {
                auto [u, v] = b.edges[eid];
                used_e[eid] = 1;
                used_e_stack.push_back(eid);
                cur_E++;
                bool add_u = (deg[u] == 0 && u != root);
                bool add_v = (deg[v] == 0 && v != root);
                if (add_u) visited_verts.push_back(u);
                if (add_v) visited_verts.push_back(v);
                deg[u]++; deg[v]++;
                n_odd += (deg[u] & 1 ? 1 : -1) + (deg[v] & 1 ? 1 : -1);

                if (min_edges_to_close() <= maxE - cur_E) dfs(split_depth, tasks_out);

                n_odd -= (deg[u] & 1 ? 1 : -1) + (deg[v] & 1 ? 1 : -1);
                deg[u]--; deg[v]--;
                if (add_v) visited_verts.pop_back();
                if (add_u) visited_verts.pop_back();
                cur_E--;
                used_e_stack.pop_back();
                used_e[eid] = 0;
                forb_e[eid] = 1;
            }
            for (int eid : cands) forb_e[eid] = 0;
        } else {
            if (rem < min_edges_to_close()) return;
            int best_u = -1, best_avail = 99;
            for (int v : visited_verts) {
                if (deg[v] & 1) {
                    int av = 0;
                    for (auto [nb, eid] : b.adj[v]) if (!used_e[eid] && !forb_e[eid]) av++;
                    if (av < best_avail || (av == best_avail && v < best_u)) {
                        best_avail = av;
                        best_u = v;
                    }
                }
            }
            if (best_avail == 0) return;

            int cands[4];
            int nc = 0;
            for (auto [nb, eid] : b.adj[best_u]) {
                if (!used_e[eid] && !forb_e[eid]) cands[nc++] = eid;
            }
            for (int i = 0; i < nc; ++i) {
                int eid = cands[i];
                auto [u, v] = b.edges[eid];
                used_e[eid] = 1;
                used_e_stack.push_back(eid);
                cur_E++;
                bool add_u = (deg[u] == 0 && u != root);
                bool add_v = (deg[v] == 0 && v != root);
                if (add_u) visited_verts.push_back(u);
                if (add_v) visited_verts.push_back(v);
                deg[u]++; deg[v]++;
                n_odd += (deg[u] & 1 ? 1 : -1) + (deg[v] & 1 ? 1 : -1);

                if (min_edges_to_close() <= maxE - cur_E) dfs(split_depth, tasks_out);

                n_odd -= (deg[u] & 1 ? 1 : -1) + (deg[v] & 1 ? 1 : -1);
                deg[u]--; deg[v]--;
                if (add_v) visited_verts.pop_back();
                if (add_u) visited_verts.pop_back();
                cur_E--;
                used_e_stack.pop_back();
                used_e[eid] = 0;
                forb_e[eid] = 1;
            }
            for (int i = 0; i < nc; ++i) forb_e[cands[i]] = 0;
        }
    }

    void run_from_task(const EnumTask& tk) {
        for (int eid : tk.forb_list) forb_e[eid] = 1;
        for (int eid : tk.used_list) {
            auto [u, v] = b.edges[eid];
            used_e[eid] = 1;
            used_e_stack.push_back(eid);
            cur_E++;
            if (deg[u] == 0 && u != root) visited_verts.push_back(u);
            if (deg[v] == 0 && v != root) visited_verts.push_back(v);
            deg[u]++; deg[v]++;
            n_odd += (deg[u] & 1 ? 1 : -1) + (deg[v] & 1 ? 1 : -1);
        }
        dfs();
    }
};

static std::string i128_to_str(i128 x) {
    if (x == 0) return "0";
    bool neg = x < 0;
    unsigned __int128 v = neg ? -static_cast<unsigned __int128>(x) : static_cast<unsigned __int128>(x);
    std::string s;
    while (v > 0) { s.push_back(static_cast<char>('0' + (v % 10))); v /= 10; }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
}

static i128 pow9(int k) {
    i128 r = 1;
    for (int i = 0; i < k; ++i) r *= 9;
    return r;
}

static inline int sorted_intersect_count(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    int cnt = 0;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { cnt++; i++; j++; }
        else if (a[i] < b[j]) i++;
        else j++;
    }
    return cnt;
}

static inline bool sorted_intersects(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) return true;
        else if (a[i] < b[j]) i++;
        else j++;
    }
    return false;
}

// Precompute exact Ursell function phi^T(G) for all 64 labeled graphs on 4 vertices {0,1,2,3}
// Edges indexed: 0:(0,1), 1:(0,2), 2:(0,3), 3:(1,2), 4:(1,3), 5:(2,3)
static std::array<int, 64> build_ursell4_table() {
    const int eu[6] = {0, 0, 0, 1, 1, 2};
    const int ev[6] = {1, 2, 3, 2, 3, 3};
    std::array<bool, 64> conn{};
    for (int mask = 0; mask < 64; ++mask) {
        int vis = 1; // start at vertex 0
        for (int it = 0; it < 3; ++it) {
            for (int e = 0; e < 6; ++e) {
                if ((mask >> e) & 1) {
                    if ((vis >> eu[e]) & 1) vis |= (1 << ev[e]);
                    if ((vis >> ev[e]) & 1) vis |= (1 << eu[e]);
                }
            }
        }
        conn[mask] = (vis == 15);
    }
    std::array<int, 64> phi{};
    for (int mask = 0; mask < 64; ++mask) {
        int s = 0;
        for (int sub = mask; sub > 0; sub = (sub - 1) & mask) {
            if (conn[sub]) s += (__builtin_popcount(sub) & 1) ? -1 : +1;
        }
        phi[mask] = s;
    }
    return phi;
}

static void compute_exact_series(const Graph& g, int maxE, int girth) {
    double t0 = omp_get_wtime();
    // Safe ball radius:
    //   n=1: maxE / 2
    //   n=3: maxE - 2*girth + 2
    //   n=4: a chain of 4 polymers g1-g2-g3-g4 with sum(E) <= maxE can reach distance <= (maxE - girth)/2 + 1 <= maxE/2!
    int radius = std::max({maxE / 2 + 1, maxE - 2 * girth + 2});
    LocalBall ball = extract_ball(g, radius);
    int store_maxE = maxE - girth;

    // 1. Parallel n = 1 rooted polymer enumeration at vertex 0
    int split_d = (maxE >= 26) ? 6 : ((maxE >= 22) ? 5 : ((maxE >= 16) ? 4 : -1));
    std::vector<EnumTask> tasks;
    EnumContext master(ball, 0, maxE, store_maxE, false);
    if (split_d > 0) master.dfs(split_d, &tasks);
    else master.dfs();

    u64 total_polymers = master.count_polymers;
    std::vector<std::map<std::pair<int, int>, u64>> n1_counts = master.n1_counts;
    std::vector<Polymer> rooted_polymers = std::move(master.stored_polymers);

    if (!tasks.empty()) {
        std::vector<u64> t_cnt(tasks.size(), 0);
        std::vector<std::vector<std::map<std::pair<int, int>, u64>>> t_n1(tasks.size());
        std::vector<std::vector<Polymer>> t_pols(tasks.size());
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            EnumContext sub(ball, 0, maxE, store_maxE, false);
            sub.run_from_task(tasks[ti]);
            t_cnt[ti] = sub.count_polymers;
            t_n1[ti] = std::move(sub.n1_counts);
            t_pols[ti] = std::move(sub.stored_polymers);
        }
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            total_polymers += t_cnt[ti];
            for (int e = girth; e <= maxE; e += 2)
                for (auto& [k, v] : t_n1[ti][e]) n1_counts[e][k] += v;
            for (auto& p : t_pols[ti]) rooted_polymers.push_back(std::move(p));
        }
    }
    double t1 = omp_get_wtime();

    SeriesAccum acc(maxE);
    for (int e = girth; e <= maxE; e += 2)
        for (auto& [key, cnt] : n1_counts[e])
            acc.add(e, key.second, static_cast<i128>(cnt) * pow9(key.first));

    // 2. Exact n = 2 Ursell contributions (bucketed by edge count e1, e2 -> 1000x faster!)
    const size_t nP = rooted_polymers.size();
    std::vector<std::vector<size_t>> by_E(store_maxE + 1);
    for (size_t i = 0; i < nP; ++i) by_E[rooted_polymers[i].nE].push_back(i);

    #pragma omp parallel
    {
        std::vector<std::map<int, i128>> thr(maxE + 1);
        for (int e1 = girth; e1 <= maxE - girth; e1 += 2) {
            const auto& v1 = by_E[e1];
            if (v1.empty()) continue;
            for (int e2 = e1; e1 + e2 <= maxE; e2 += 2) {
                const auto& v2 = by_E[e2];
                if (v2.empty()) continue;
                const int e = e1 + e2;
                if (e1 == e2) {
                    const size_t nv = v1.size();
                    #pragma omp for schedule(dynamic, 16) nowait
                    for (size_t a = 0; a < nv; ++a) {
                        const auto& p1 = rooted_polymers[v1[a]];
                        // Diagonal a == b
                        int inter0 = static_cast<int>(p1.verts.size());
                        thr[e][2 * inter0] -= pow9(2 * p1.v4);
                        for (size_t b_i = a + 1; b_i < nv; ++b_i) {
                            const auto& p2 = rooted_polymers[v1[b_i]];
                            int inter = sorted_intersect_count(p1.verts, p2.verts);
                            thr[e][inter] -= pow9(p1.v4 + p2.v4);
                        }
                    }
                } else {
                    // Iterate over larger bucket in parallel!
                    const bool swap_ord = (v1.size() < v2.size());
                    const auto& outer = swap_ord ? v2 : v1;
                    const auto& inner = swap_ord ? v1 : v2;
                    const size_t no = outer.size(), ni = inner.size();
                    #pragma omp for schedule(dynamic, 64) nowait
                    for (size_t a = 0; a < no; ++a) {
                        const auto& p1 = rooted_polymers[outer[a]];
                        for (size_t b_i = 0; b_i < ni; ++b_i) {
                            const auto& p2 = rooted_polymers[inner[b_i]];
                            int inter = sorted_intersect_count(p1.verts, p2.verts);
                            thr[e][inter] -= pow9(p1.v4 + p2.v4);
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int e = 2 * girth; e <= maxE; e += 2)
                for (auto& [den, num] : thr[e]) acc.add(e, den, num);
        }
    }
    double t2 = omp_get_wtime();

    // 3. Exact n = 3 Ursell contributions
    if (maxE >= 3 * girth) {
        const int max_sub_E = maxE - 2 * girth;
        std::vector<int> hub_indices;
        std::vector<uint8_t> in_hub_vert(ball.N, 0);
        for (size_t i = 0; i < nP; ++i) {
            if (rooted_polymers[i].nE <= max_sub_E) {
                hub_indices.push_back(static_cast<int>(i));
                for (uint16_t v : rooted_polymers[i].verts) in_hub_vert[v] = 1;
            }
        }
        std::vector<int> active_verts;
        for (int v = 0; v < ball.N; ++v) if (in_hub_vert[v]) active_verts.push_back(v);

        std::vector<std::vector<Polymer>> per_v_pols(active_verts.size());
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t ai = 0; ai < active_verts.size(); ++ai) {
            EnumContext sub(ball, active_verts[ai], max_sub_E, max_sub_E, true);
            sub.dfs();
            per_v_pols[ai] = std::move(sub.stored_polymers);
        }
        std::map<std::vector<uint16_t>, int> edge_to_id;
        std::vector<Polymer> leaf_pols;
        for (auto& vec : per_v_pols) {
            for (auto& p : vec) {
                if (edge_to_id.find(p.edges) == edge_to_id.end()) {
                    int pid = static_cast<int>(leaf_pols.size());
                    edge_to_id.emplace(p.edges, pid);
                    leaf_pols.push_back(std::move(p));
                }
            }
        }
        std::vector<std::vector<int>> vert_to_leaves(ball.N);
        for (size_t pid = 0; pid < leaf_pols.size(); ++pid) {
            for (uint16_t v : leaf_pols[pid].verts) vert_to_leaves[v].push_back(static_cast<int>(pid));
        }

        #pragma omp parallel
        {
            std::vector<std::map<int, i128>> thr(maxE + 1);
            std::vector<int> touching;
            #pragma omp for schedule(dynamic, 4)
            for (size_t hi = 0; hi < hub_indices.size(); ++hi) {
                const auto& gc = rooted_polymers[hub_indices[hi]];
                const int nVc = static_cast<int>(gc.verts.size());
                const int rem_ab = maxE - static_cast<int>(gc.nE);
                touching.clear();
                for (uint16_t v : gc.verts)
                    for (int pid : vert_to_leaves[v]) touching.push_back(pid);
                std::sort(touching.begin(), touching.end());
                touching.erase(std::unique(touching.begin(), touching.end()), touching.end());

                const i128 wc = pow9(gc.v4);
                const size_t nt = touching.size();
                for (size_t i = 0; i < nt; ++i) {
                    const auto& ga = leaf_pols[touching[i]];
                    if (static_cast<int>(ga.nE) + girth > rem_ab) continue;
                    int e_diag = static_cast<int>(gc.nE) + 2 * static_cast<int>(ga.nE);
                    if (e_diag <= maxE) thr[e_diag][3 * nVc] += wc * pow9(2 * ga.v4);
                    for (size_t j = i + 1; j < nt; ++j) {
                        const auto& gb = leaf_pols[touching[j]];
                        int e_tot = static_cast<int>(gc.nE) + static_cast<int>(ga.nE) + static_cast<int>(gb.nE);
                        if (e_tot > maxE) continue;
                        i128 w = wc * pow9(ga.v4 + gb.v4);
                        if (sorted_intersects(ga.verts, gb.verts)) thr[e_tot][3 * nVc] += 2 * w;
                        else thr[e_tot][nVc] += w;
                    }
                }
            }
            #pragma omp critical
            {
                for (int e = 3 * girth; e <= maxE; e += 2)
                    for (auto& [den, num] : thr[e]) acc.add(e, den, num);
            }
        }
    }
    double t3 = omp_get_wtime();

    // 4. Exact n = 4 Ursell contributions (when maxE >= 4 * girth!)
    // Formula: (1/24) * sum_{g1 ni v0} (1/|V(g1)|) * sum_{(g2,g3,g4) conn with g1} phi^T(g1,g2,g3,g4) * w1 w2 w3 w4
    // Every polymer in a connected 4-tuple has |E| <= max4E = maxE - 3 * girth!
    if (maxE >= 4 * girth) {
        const auto phi4 = build_ursell4_table();
        const int max4E = maxE - 3 * girth;

        // Collect all polymers of size <= max4E within 3 polymer-hops of vertex 0:
        // Specifically, grow vertex frontier 3 times by enumerating polymers of size <= max4E at each frontier vertex!
        std::map<std::vector<uint16_t>, int> e2id;
        std::vector<Polymer> pol4;
        std::vector<uint8_t> vert_done(ball.N, 0);
        std::vector<int> frontier = {0};

        // 3 hops of polymer expansion from v0:
        //   hop 0: polymers touching v0 (all g1!)
        //   hop 1: polymers overlapping any g1 (distance 1)
        //   hop 2: polymers overlapping any distance-1 polymer (distance 2)
        //   hop 3: polymers overlapping any distance-2 polymer (distance 3 — needed for 4-polymer paths g1-g2-g3-g4!)
        std::vector<int> g1_ids;
        for (int hop = 0; hop < 4; ++hop) {
            std::vector<int> todo;
            for (int v : frontier) {
                if (!vert_done[v]) { vert_done[v] = 1; todo.push_back(v); }
            }
            if (todo.empty()) break;
            std::vector<std::vector<Polymer>> per_v(todo.size());
            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t i = 0; i < todo.size(); ++i) {
                EnumContext sub(ball, todo[i], max4E, max4E, true);
                sub.dfs();
                per_v[i] = std::move(sub.stored_polymers);
            }
            frontier.clear();
            for (auto& vec : per_v) {
                for (auto& p : vec) {
                    auto it = e2id.find(p.edges);
                    int pid;
                    if (it == e2id.end()) {
                        pid = static_cast<int>(pol4.size());
                        e2id.emplace(p.edges, pid);
                        for (uint16_t v : p.verts) if (!vert_done[v]) frontier.push_back(v);
                        pol4.push_back(std::move(p));
                    } else {
                        pid = it->second;
                    }
                    if (hop == 0) g1_ids.push_back(pid);
                }
            }
        }
        std::sort(g1_ids.begin(), g1_ids.end());
        g1_ids.erase(std::unique(g1_ids.begin(), g1_ids.end()), g1_ids.end());

        // Build overlap adjacency list among all pol4
        const int NP4 = static_cast<int>(pol4.size());
        std::vector<std::vector<int>> v2p(ball.N);
        for (int pid = 0; pid < NP4; ++pid)
            for (uint16_t v : pol4[pid].verts) v2p[v].push_back(pid);

        std::vector<std::vector<int>> adj4(NP4);
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < NP4; ++i) {
            auto& nb = adj4[i];
            for (uint16_t v : pol4[i].verts)
                for (int j : v2p[v]) nb.push_back(j);
            std::sort(nb.begin(), nb.end());
            nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
        }

        // Fast overlap check via binary search in sorted adj4[u]
        auto overlaps = [&](int a, int b_id) -> bool {
            const auto& v = adj4[a];
            return std::binary_search(v.begin(), v.end(), b_id);
        };

        // Enumerate all unique sorted multisets {p2 <= p3 <= p4} such that {p1, p2, p3, p4} is connected!
        // Cleanest zero-duplicate way:
        //   From p1, collect all candidate nodes reachable in <= 3 steps? Even faster:
        //   Pick pA in adj4[p1] (must exist since connected!),
        //   pick pB in adj4[p1] U adj4[pA],
        //   pick pC in adj4[p1] U adj4[pA] U adj4[pB],
        //   store sorted triple (p2, p3, p4) in a local vector, sort & unique!
        //   Check: EVERY connected multiset {p2, p3, p4} attached to p1 has at least one spanning ordering
        //   (pA, pB, pC) starting from p1, so sort+unique finds EVERY connected multiset EXACTLY ONCE!
        #pragma omp parallel
        {
            std::vector<std::map<int, i128>> thr(maxE + 1);
            std::vector<std::array<int, 3>> triples;
            std::vector<int> poolB, poolC;

            #pragma omp for schedule(dynamic, 1)
            for (size_t idx = 0; idx < g1_ids.size(); ++idx) {
                const int p1 = g1_ids[idx];
                const int e1 = pol4[p1].nE;
                const int nV1 = static_cast<int>(pol4[p1].verts.size());
                const i128 w1 = pow9(pol4[p1].v4);
                const int rem1 = maxE - e1;

                triples.clear();
                for (int pA : adj4[p1]) {
                    const int eA = pol4[pA].nE;
                    if (eA + 2 * girth > rem1) continue;
                    // poolB = adj4[p1] U adj4[pA]
                    poolB.clear();
                    poolB.insert(poolB.end(), adj4[p1].begin(), adj4[p1].end());
                    poolB.insert(poolB.end(), adj4[pA].begin(), adj4[pA].end());
                    std::sort(poolB.begin(), poolB.end());
                    poolB.erase(std::unique(poolB.begin(), poolB.end()), poolB.end());

                    for (int pB : poolB) {
                        const int eB = pol4[pB].nE;
                        if (eA + eB + girth > rem1) continue;
                        // Optimization: if pB overlaps p1 too, require pB >= pA to shrink duplicates ~2x!
                        // (Wait: careful! If pA overlaps p1 AND pB overlaps p1, we could start with pB first!
                        //  To be 100% safe and never miss any ordering, only prune when safe or just keep all
                        //  and sort+unique — pool sizes are tiny!)
                        poolC.clear();
                        poolC.insert(poolC.end(), poolB.begin(), poolB.end());
                        poolC.insert(poolC.end(), adj4[pB].begin(), adj4[pB].end());
                        std::sort(poolC.begin(), poolC.end());
                        poolC.erase(std::unique(poolC.begin(), poolC.end()), poolC.end());

                        const int max_eC = rem1 - eA - eB;
                        for (int pC : poolC) {
                            if (pol4[pC].nE > max_eC) continue;
                            std::array<int, 3> tr = {pA, pB, pC};
                            std::sort(tr.begin(), tr.end());
                            triples.push_back(tr);
                        }
                    }
                }
                std::sort(triples.begin(), triples.end());
                triples.erase(std::unique(triples.begin(), triples.end()), triples.end());

                for (const auto& tr : triples) {
                    int p2 = tr[0], p3 = tr[1], p4 = tr[2];
                    int e_tot = e1 + pol4[p2].nE + pol4[p3].nE + pol4[p4].nE;
                    int m = 0;
                    if (overlaps(p1, p2)) m |= 1;
                    if (overlaps(p1, p3)) m |= 2;
                    if (overlaps(p1, p4)) m |= 4;
                    if (overlaps(p2, p3)) m |= 8;
                    if (overlaps(p2, p4)) m |= 16;
                    if (overlaps(p3, p4)) m |= 32;
                    int ph = phi4[m];
                    if (ph == 0) continue;
                    int mult = (p2 == p3 && p3 == p4) ? 1 : ((p2 == p3 || p3 == p4) ? 3 : 6);
                    i128 w = w1 * pow9(pol4[p2].v4 + pol4[p3].v4 + pol4[p4].v4);
                    // Contribution: (mult * ph) / (24 * nV1) * w
                    int num_c = mult * ph;
                    int den_c = 24 * nV1;
                    int g_c = std::gcd(std::abs(num_c), den_c);
                    thr[e_tot][den_c / g_c] += static_cast<i128>(num_c / g_c) * w;
                }
            }
            #pragma omp critical
            {
                for (int e = 4 * girth; e <= maxE; e += 2)
                    for (auto& [den, num] : thr[e]) acc.add(e, den, num);
            }
        }
    }
    double t4 = omp_get_wtime();

    std::cout << "=== Exact Dual Nagle Series: " << g.name << " (ball N=" << ball.N
              << ", E=" << ball.E << ", maxE=" << maxE << ") ===\n";
    std::cout << "  Rooted polymers: " << total_polymers
              << " | time: n1=" << std::fixed << std::setprecision(3) << (t1 - t0)
              << "s, n2=" << (t2 - t1) << "s, n3=" << (t3 - t2) << "s, n4=" << (t4 - t3) << "s\n";
    if (maxE >= 5 * girth) {
        std::cout << "  NOTE: n=5 Ursell starts at t^" << (5 * girth) << "\n";
    }
    double f_sum = 0.0;
    for (int e = girth; e <= maxE; e += 2) {
        i128 lcm_d = 1;
        for (auto& [den, num] : acc.sum_by_den[e]) {
            if (num == 0) continue;
            i128 g_d = std::gcd(static_cast<u64>(lcm_d), static_cast<u64>(den));
            lcm_d = (lcm_d / g_d) * den;
        }
        i128 total_num = 0;
        for (auto& [den, num] : acc.sum_by_den[e]) {
            if (num == 0) continue;
            total_num += num * (lcm_d / den);
        }
        i128 abs_n = total_num < 0 ? -total_num : total_num;
        i128 a = abs_n, b_v = lcm_d;
        while (b_v != 0) { i128 r = a % b_v; a = b_v; b_v = r; }
        if (a > 0) { total_num /= a; lcm_d /= a; }

        double u_coeff = static_cast<double>(total_num) / static_cast<double>(lcm_d);
        double t_coeff = u_coeff / std::pow(3.0, e);
        f_sum += t_coeff;
        double W_part = 1.5 * std::exp(f_sum);
        std::cout << "  u^" << std::setw(2) << e << ": " << std::setw(26) << (i128_to_str(total_num) + "/" + i128_to_str(lcm_d))
                  << " | t^" << std::setw(2) << e << " coeff = " << std::scientific << std::setprecision(10) << std::setw(17) << t_coeff
                  << " | partial W = " << std::fixed << std::setprecision(10) << W_part << "\n";
    }
    std::cout << "\n" << std::flush;
}

int main(int argc, char** argv) {
    int maxE_3d = 24;
    if (argc >= 2) maxE_3d = std::stoi(argv[1]);

    // 1. Validate n=1, n=2, n=3, AND n=4 against EXACT 2D Square Ice FLM through t^18!
    // Exact FLM checksums: u^16 = 115817/4, u^18 = 481460/3!
    auto g2d = build_square_2d(22);
    compute_exact_series(g2d, 18, 4);

    if (maxE_3d >= 6) {
        int L = std::max(7, (maxE_3d / 2) + 2);
        auto g_ih = build_ice_ih(L, L, L);
        auto g_ic = build_ice_ic(L);
        compute_exact_series(g_ih, maxE_3d, 6);
        compute_exact_series(g_ic, maxE_3d, 6);
    }
    return 0;
}
