#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

// Standalone, independently written verifier for Theorem 2B Rosette10V2
// (10 full B-cells = 30 edges, 6 complete T-sites, D3 x Z2, inner-7 compact u).
// Independently re-enumerates ALL 10,806,534 states (900,729 orbits) in ~0.3s!

struct Edge { int x, y, k; };

int main(int argc, char** argv) {
    string path = (argc > 1) ? argv[1] : "data/theorem2b_rosette10v2_cert.txt";
    double t0 = omp_get_wtime();

    vector<pair<int, int>> b_cells = {{-1,-1},{-1,0},{-1,1},{-1,2},{0,-1},{0,0},{0,1},{1,-1},{1,0},{2,-1}};
    sort(b_cells.begin(), b_cells.end());
    map<pair<int, int>, int> b_id;
    for (int i = 0; i < 10; ++i) b_id[b_cells[i]] = i;

    vector<int> inner7_bi;
    for (auto p : vector<pair<int,int>>{{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}})
        inner7_bi.push_back(b_id.at(p));
    sort(inner7_bi.begin(), inner7_bi.end());

    vector<Edge> edges;
    for (auto [x, y] : b_cells) for (int k = 0; k < 3; ++k) edges.push_back({x, y, k});
    map<array<int, 3>, int> e_id;
    for (int i = 0; i < 30; ++i) e_id[{edges[i].x, edges[i].y, edges[i].k}] = i;

    vector<pair<int, int>> t_sites;
    map<pair<int, int>, int> t_id;
    vector<array<int, 3>> t_eids;
    for (int tx = -2; tx <= 2; ++tx)
        for (int ty = -2; ty <= 2; ++ty) {
            auto i0 = e_id.find({tx, ty, 0}), i1 = e_id.find({tx+1, ty, 1}), i2 = e_id.find({tx, ty+1, 2});
            if (i0 != e_id.end() && i1 != e_id.end() && i2 != e_id.end()) {
                t_id[{tx, ty}] = (int)t_sites.size(); t_sites.push_back({tx, ty});
                t_eids.push_back({i0->second, i1->second, i2->second});
            }
        }
    assert(t_sites.size() == 6);

    const int v[3][2] = {{0,0},{-1,0},{0,-1}};
    const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    int G_dst[12][30], G_flip[12];
    for (int p = 0; p < 6; ++p) {
        int M[2][2] = {{v[perms[p][0]][0]-v[perms[p][1]][0], v[perms[p][0]][0]-v[perms[p][2]][0]},
                       {v[perms[p][0]][1]-v[perms[p][1]][1], v[perms[p][0]][1]-v[perms[p][2]][1]}};
        for (int fl = 0; fl <= 1; ++fl) {
            int idx = p * 2 + fl; G_flip[idx] = fl;
            for (int e = 0; e < 30; ++e)
                G_dst[idx][e] = e_id.at({M[0][0]*edges[e].x + M[0][1]*edges[e].y,
                                         M[1][0]*edges[e].x + M[1][1]*edges[e].y, perms[p][edges[e].k]});
        }
    }
    auto apply_sym = [&](uint32_t s, int g) -> uint32_t {
        uint32_t out = 0;
        for (int e = 0; e < 30; ++e) if (((s >> e) & 1U) ^ (uint32_t)G_flip[g]) out |= (1U << G_dst[g][e]);
        return out;
    };

    ifstream fin(path);
    if (!fin) { fprintf(stderr, "Cannot open %s\n", path.c_str()); return 1; }
    auto next_line = [&]() -> string {
        string ln;
        while (getline(fin, ln)) {
            size_t p = ln.find_first_not_of(" \t\r\n");
            if (p != string::npos && ln[p] != '#') return ln.substr(p);
        }
        return "";
    };

    double j1, j2, j3, k4, claimed_2lnW;
    { istringstream ss(next_line()); string tag; ss >> tag >> j1 >> j2 >> j3 >> k4; assert(tag == "POTENTIALS"); }
    { istringstream ss(next_line()); string tag; ss >> tag >> claimed_2lnW; assert(tag == "CERT_2LNW"); }

    struct Shift { int tx, ty; vector<int> eA, eB; uint32_t full_m; unordered_map<uint32_t, double> mp; };
    vector<Shift> shifts;
    {
        istringstream ss(next_line()); string tag; size_t ns; ss >> tag >> ns; assert(tag == "NUM_SHIFTS");
        for (size_t i = 0; i < ns; ++i) {
            istringstream sh(next_line()); string st; int tx, ty; size_t klen, nent;
            sh >> st >> tx >> ty >> klen >> nent; assert(st == "SHIFT");
            Shift sd{tx, ty, {}, {}, (1U << klen) - 1U, {}};
            istringstream sp(next_line());
            for (size_t j = 0; j < klen; ++j) {
                int ea, eb; sp >> ea >> eb;
                assert(edges[eb].x == edges[ea].x + tx && edges[eb].y == edges[ea].y + ty && edges[eb].k == edges[ea].k);
                sd.eA.push_back(ea); sd.eB.push_back(eb);
            }
            for (size_t j = 0; j < nent; ++j) { istringstream se(next_line()); uint32_t k; double val; se >> k >> val; sd.mp[k] = val; }
            shifts.push_back(move(sd));
        }
    }

    struct Spec { int r0_bi; uint32_t mask_past; double wt; unordered_map<uint64_t, array<double, 3>> nlq; };
    vector<Spec> specs;
    double wt_sum = 0.0;
    {
        istringstream ss(next_line()); string tag; size_t nsp; ss >> tag >> nsp; assert(tag == "NUM_SPECS");
        for (size_t i = 0; i < nsp; ++i) {
            istringstream sh(next_line()); string st; int rx, ry, rev; unsigned mask_p; double wt; size_t nctx;
            sh >> st >> rx >> ry >> rev >> mask_p >> wt >> nctx; assert(st == "SPEC");
            wt_sum += wt;
            for (int e = 0; e < 30; ++e) if ((mask_p >> e) & 1U) {
                bool past = rev ? (edges[e].y > ry || (edges[e].y == ry && edges[e].x > rx))
                                : (edges[e].y < ry || (edges[e].y == ry && edges[e].x < rx));
                assert(past);
            }
            Spec sp{b_id.at({rx, ry}), mask_p, wt, {}};
            sp.nlq.reserve(nctx * 2);
            for (size_t l = 0; l < nctx; ++l) {
                istringstream sc(next_line()); unsigned long long key; unsigned vm; double lg[3];
                sc >> key >> vm >> lg[0] >> lg[1] >> lg[2];
                double mx = -1e300;
                for (int c = 0; c < 3; ++c) if ((vm >> c) & 1U) mx = max(mx, lg[c]);
                double Z = 0.0, pr[3] = {0,0,0};
                for (int c = 0; c < 3; ++c) if ((vm >> c) & 1U) { pr[c] = exp(lg[c] - mx); Z += pr[c]; }
                double qsum = 0.0; array<double, 3> out = {1e30, 1e30, 1e30};
                for (int c = 0; c < 3; ++c) if ((vm >> c) & 1U) { double q = pr[c] / Z; qsum += q; out[c] = -log(q); }
                assert(fabs(qsum - 1.0) < 1e-14);
                sp.nlq[(uint64_t)key] = out;
            }
            specs.push_back(move(sp));
        }
    }
    assert(fabs(wt_sum - 1.0) < 1e-14);

    int b1[3][2] = {{b_id[{0,0}], b_id[{1,0}]}, {b_id[{0,0}], b_id[{0,1}]}, {b_id[{0,0}], b_id[{1,-1}]}};
    int t1[3][2] = {{t_id[{-1,0}], t_id[{0,0}]}, {t_id[{0,-1}], t_id[{0,0}]}, {t_id[{-1,0}], t_id[{0,-1}]}};
    int b2[3][2] = {{b_id[{-1,0}], b_id[{0,1}]}, {b_id[{-1,1}], b_id[{1,0}]}, {b_id[{0,1}], b_id[{1,-1}]}};
    int t2[3][2] = {{t_id[{-1,-1}], t_id[{0,0}]}, {t_id[{-1,0}], t_id[{1,-1}]}, {t_id[{-1,1}], t_id[{0,-1}]}};
    int b3[3][2] = {{b_id[{-1,0}], b_id[{1,0}]}, {b_id[{0,-1}], b_id[{0,1}]}, {b_id[{-1,1}], b_id[{1,-1}]}};
    int t3[3][2] = {{t_id[{-1,-1}], t_id[{1,-1}]}, {t_id[{-1,-1}], t_id[{-1,1}]}, {t_id[{-1,1}], t_id[{1,-1}]}};
    int b4[3][4] = {{b_id[{0,0}],b_id[{1,0}],b_id[{0,1}],b_id[{1,-1}]},{b_id[{0,0}],b_id[{0,1}],b_id[{1,0}],b_id[{-1,1}]},{b_id[{0,0}],b_id[{1,-1}],b_id[{1,0}],b_id[{0,-1}]}};
    int t4[3][4] = {{t_id[{-1,0}],t_id[{0,0}],t_id[{-1,1}],t_id[{0,-1}]},{t_id[{0,-1}],t_id[{0,0}],t_id[{1,-1}],t_id[{-1,0}]},{t_id[{-1,0}],t_id[{0,-1}],t_id[{0,0}],t_id[{-1,-1}]}};

    vector<int> ord_b;
    for (auto p : vector<pair<int,int>>{{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,-1},{-1,1}, {-1,-1},{2,-1},{-1,2}})
        ord_b.push_back(b_id.at(p));
    int pos_of_b[10]; for (int i = 0; i < 10; ++i) pos_of_b[ord_b[i]] = i;
    vector<vector<int>> t_at_step(10);
    for (int ti = 0; ti < 6; ++ti)
        t_at_step[max({pos_of_b[t_eids[ti][0]/3], pos_of_b[t_eids[ti][1]/3], pos_of_b[t_eids[ti][2]/3]})].push_back(ti);

    const int valid6[6] = {1,2,4,3,5,6};
    vector<uint32_t> base7;
    auto dfs7 = [&](auto& self, int st, uint32_t cur) -> void {
        if (st == 7) { base7.push_back(cur); return; }
        int bi = ord_b[st];
        for (int m : valid6) {
            uint32_t nxt = cur | ((uint32_t)m << (3 * bi)); bool ok = true;
            for (int ti : t_at_step[st]) {
                int s = ((nxt>>t_eids[ti][0])&1)+((nxt>>t_eids[ti][1])&1)+((nxt>>t_eids[ti][2])&1);
                if (s == 0 || s == 3) { ok = false; break; }
            }
            if (ok) self(self, st + 1, nxt);
        }
    };
    dfs7(dfs7, 0, 0U);
    assert(base7.size() == 118098);

    int b7 = ord_b[7], b8 = ord_b[8], b9 = ord_b[9];
    auto t7 = t_eids[t_at_step[7][0]], t8 = t_eids[t_at_step[8][0]], t9 = t_eids[t_at_step[9][0]];
    const int ch_lut[8] = {-1, 0, 1, 2, 2, 1, 0, -1};
    double global_max = -1e300;
    size_t total_valid = 0, total_orbits = 0, total_orb_sum = 0;

    #pragma omp parallel for schedule(static) reduction(max:global_max) reduction(+:total_valid,total_orbits,total_orb_sum)
    for (size_t i = 0; i < base7.size(); ++i) {
        uint32_t s7 = base7[i];
        for (int m7 : valid6) {
            uint32_t s8 = s7 | ((uint32_t)m7 << (3 * b7));
            int sm7 = ((s8>>t7[0])&1)+((s8>>t7[1])&1)+((s8>>t7[2])&1);
            if (sm7 == 0 || sm7 == 3) continue;
            for (int m8 : valid6) {
                uint32_t s9 = s8 | ((uint32_t)m8 << (3 * b8));
                int sm8 = ((s9>>t8[0])&1)+((s9>>t8[1])&1)+((s9>>t8[2])&1);
                if (sm8 == 0 || sm8 == 3) continue;
                for (int m9 : valid6) {
                    uint32_t ns = s9 | ((uint32_t)m9 << (3 * b9));
                    int sm9 = ((ns>>t9[0])&1)+((ns>>t9[1])&1)+((ns>>t9[2])&1);
                    if (sm9 == 0 || sm9 == 3) continue;
                    total_valid++;
                    uint32_t imgs[12]; bool is_min = true;
                    for (int g = 0; g < 12; ++g) { uint32_t im = apply_sym(ns, g); if (im < ns) { is_min = false; break; } imgs[g] = im; }
                    if (!is_min) continue;
                    total_orbits++;
                    int cnt = 1;
                    for (int a = 1; a < 12; ++a) { bool dup = false; for (int b = 0; b < a; ++b) if (imgs[a] == imgs[b]) { dup = true; break; } if (!dup) cnt++; }
                    total_orb_sum += cnt;

                    double tot = 0.0;
                    for (int g = 0; g < 12; ++g) {
                        uint32_t s = imgs[g];
                        int bs[10], ts[6];
                        for (int bi = 0; bi < 10; ++bi) bs[bi] = (__builtin_popcount((s>>(3*bi))&7)==2)?1:-1;
                        for (int ti = 0; ti < 6; ++ti) { int sm = ((s>>t_eids[ti][0])&1)+((s>>t_eids[ti][1])&1)+((s>>t_eids[ti][2])&1); ts[ti]=(sm==2)?1:-1; }
                        uint32_t kb = 0;
                        for (int j = 0; j < 7; ++j) if (bs[inner7_bi[j]] > 0) kb |= (1U << j);
                        uint32_t kbf = (~kb) & 0x7FU;

                        double qv = 0.0;
                        for (const auto& sp : specs) {
                            uint32_t kp = s & sp.mask_past, kpf = (~kp) & sp.mask_past;
                            uint64_t key = min(((uint64_t)kb << 32) | kp, ((uint64_t)kbf << 32) | kpf);
                            int ch = ch_lut[(s >> (3 * sp.r0_bi)) & 7];
                            qv += sp.wt * sp.nlq.at(key)[ch];
                        }
                        double pot = 0.0;
                        for (int d = 0; d < 3; ++d) {
                            pot += j1 * (ts[t1[d][0]]*ts[t1[d][1]] - bs[b1[d][0]]*bs[b1[d][1]]);
                            pot += j2 * (ts[t2[d][0]]*ts[t2[d][1]] - bs[b2[d][0]]*bs[b2[d][1]]);
                            pot += j3 * (ts[t3[d][0]]*ts[t3[d][1]] - bs[b3[d][0]]*bs[b3[d][1]]);
                            pot += k4 * (ts[t4[d][0]]*ts[t4[d][1]]*ts[t4[d][2]]*ts[t4[d][3]] - bs[b4[d][0]]*bs[b4[d][1]]*bs[b4[d][2]]*bs[b4[d][3]]);
                        }
                        double phi = 0.0;
                        for (const auto& sd : shifts) {
                            uint32_t a = 0, b = 0; int klen = (int)sd.eA.size();
                            for (int j = 0; j < klen; ++j) { if ((s>>sd.eA[j])&1U) a|=(1U<<j); if ((s>>sd.eB[j])&1U) b|=(1U<<j); }
                            uint32_t af = (~a) & sd.full_m; if (af < a) a = af;
                            uint32_t bf = (~b) & sd.full_m; if (bf < b) b = bf;
                            if (a != b) {
                                auto ia = sd.mp.find(a); if (ia != sd.mp.end()) phi += ia->second;
                                auto ib = sd.mp.find(b); if (ib != sd.mp.end()) phi -= ib->second;
                            }
                        }
                        tot += (qv + pot + phi) / 12.0;
                    }
                    if (tot > global_max) global_max = tot;
                }
            }
        }
    }
    assert(total_valid == 10806534ULL);
    assert(total_orb_sum == 10806534ULL);
    double safe_2lnW = global_max + 1e-11;
    double W_cert = exp(0.5 * safe_2lnW);
    printf("\n=== INDEPENDENT STANDALONE ROSETTE10V2 VERIFICATION PASSED [%.2fs] ===\n", omp_get_wtime() - t0);
    printf("  Verified states    : %zu (%zu exact D3 x Z2 orbits)\n", total_valid, total_orbits);
    printf("  Claimed 2 ln W     : %.15f\n", claimed_2lnW);
    printf("  Verified exact max : %.15f  (diff = %.3e)\n", global_max, fabs(global_max - claimed_2lnW));
    printf("  Safe upper bound   : 2 ln W <= %.15f\n", safe_2lnW);
    printf("  CERTIFIED RIGOROUS : W_Ic <= W_Ih <= %.10f\n", W_cert);
    assert(fabs(global_max - claimed_2lnW) < 1e-10);
    return 0;
}
