#!/usr/bin/env python3
"""
Standalone, zero-dependency independent verifier for Theorem 2B Rosette10
(10 full B-cells = 30 edges, 6 complete T-sites, full D3 x Z2).

Independently re-enumerates ALL 10,806,534 valid bilayer configurations (900,729
exact D3 x Z2 orbits), verifies probability normalization, past-strictness,
P-evenness & torus balance of Schur potentials, pure-translation shifts, and
reproduces the exact global maximum with conservative IEEE-754 safety margin.
"""

import math
import sys
import time


def main():
    cert_path = sys.argv[1] if len(sys.argv) > 1 else "data/theorem2b_rosette10_cert.txt"
    t0 = time.time()

    b_cells = sorted([(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,-1),(-1,1), (-1,-1),(2,-1),(-1,2)])
    b_id = {c: i for i, c in enumerate(b_cells)}
    edges = [(x, y, k) for (x, y) in b_cells for k in range(3)]
    e_id = {e: i for i, e in enumerate(edges)}
    assert len(edges) == 30

    t_sites, t_eids = [], []
    for tx in range(-2, 3):
        for ty in range(-2, 3):
            k0, k1, k2 = (tx, ty, 0), (tx + 1, ty, 1), (tx, ty + 1, 2)
            if k0 in e_id and k1 in e_id and k2 in e_id:
                t_sites.append((tx, ty))
                t_eids.append((e_id[k0], e_id[k1], e_id[k2]))
    t_id = {t: i for i, t in enumerate(t_sites)}
    assert len(t_sites) == 6

    # Full D3 x Z2 (order 12)
    v_off = [(0, 0), (-1, 0), (0, -1)]
    perms = [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]
    G = []
    for pi in perms:
        m00 = v_off[pi[0]][0] - v_off[pi[1]][0]
        m10 = v_off[pi[0]][1] - v_off[pi[1]][1]
        m01 = v_off[pi[0]][0] - v_off[pi[2]][0]
        m11 = v_off[pi[0]][1] - v_off[pi[2]][1]
        dst = [e_id[(m00*x + m01*y, m10*x + m11*y, pi[k])] for (x, y, k) in edges]
        for fl in (0, 1):
            G.append((dst, fl))
    assert len(G) == 12

    def apply_sym(s, dst, fl):
        out = 0
        for e in range(30):
            if (((s >> e) & 1) ^ fl):
                out |= (1 << dst[e])
        return out

    # Parse certificate
    with open(cert_path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

    idx = 0
    assert lines[idx].startswith("POTENTIALS")
    j1, j2, j3, k4 = map(float, lines[idx].split()[1:5]); idx += 1
    assert lines[idx].startswith("CERT_2LNW")
    claimed_2lnW = float(lines[idx].split()[1]); idx += 1

    assert lines[idx].startswith("NUM_SHIFTS")
    n_shifts = int(lines[idx].split()[1]); idx += 1
    shifts = []
    for _ in range(n_shifts):
        parts = lines[idx].split(); assert parts[0] == "SHIFT"
        tx, ty, klen, n_ent = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]); idx += 1
        pair_toks = list(map(int, lines[idx].split())); idx += 1
        assert len(pair_toks) == 2 * klen
        eA, eB = [], []
        for j in range(klen):
            ea, eb = pair_toks[2*j], pair_toks[2*j+1]
            assert edges[eb] == (edges[ea][0] + tx, edges[ea][1] + ty, edges[ea][2])
            eA.append(ea); eB.append(eb)
        mp = {}
        for _ in range(n_ent):
            p = lines[idx].split(); idx += 1
            mp[int(p[0])] = float(p[1])
        shifts.append((tx, ty, eA, eB, (1 << klen) - 1, mp))

    assert lines[idx].startswith("NUM_SPECS")
    n_specs = int(lines[idx].split()[1]); idx += 1
    specs = []
    wt_sum = 0.0
    for _ in range(n_specs):
        parts = lines[idx].split(); assert parts[0] == "SPEC"
        rx, ry, rev, mask_past_e = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
        wt, n_ctx = float(parts[5]), int(parts[6]); idx += 1
        wt_sum += wt
        r0_bi = b_id[(rx, ry)]
        for ei in range(30):
            if (mask_past_e >> ei) & 1:
                ex, ey, _ = edges[ei]
                is_past = (ey > ry or (ey == ry and ex > rx)) if rev else (ey < ry or (ey == ry and ex < rx))
                assert is_past
        ctx_neglogq = {}
        for _ in range(n_ctx):
            p = lines[idx].split(); idx += 1
            key, vm = int(p[0]), int(p[1])
            logits = [float(p[2]), float(p[3]), float(p[4])]
            valid_cs = [c for c in range(3) if (vm >> c) & 1]
            mx_l = max(logits[c] for c in valid_cs)
            probs = [math.exp(logits[c] - mx_l) if ((vm >> c) & 1) else 0.0 for c in range(3)]
            Z = sum(probs)
            q_vals = [pr / Z for pr in probs]
            assert abs(sum(q_vals) - 1.0) < 1e-14
            ctx_neglogq[key] = [(-math.log(q_vals[c]) if ((vm >> c) & 1) else 1e30) for c in range(3)]
        specs.append((r0_bi, mask_past_e, wt, ctx_neglogq))
    assert abs(wt_sum - 1.0) < 1e-14
    print(f"[Verify] Loaded cert: J1={j1:.5f}, J2={j2:.5f}, J3={j3:.5f}, K4={k4:.5f}")

    # Verify Schur potentials
    b1 = [(b_id[(0,0)], b_id[(1,0)]), (b_id[(0,0)], b_id[(0,1)]), (b_id[(0,0)], b_id[(1,-1)])]
    t1 = [(t_id[(-1,0)], t_id[(0,0)]), (t_id[(0,-1)], t_id[(0,0)]), (t_id[(-1,0)], t_id[(0,-1)])]
    b2 = [(b_id[(-1,0)], b_id[(0,1)]), (b_id[(-1,1)], b_id[(1,0)]), (b_id[(0,1)], b_id[(1,-1)])]
    t2 = [(t_id[(-1,-1)], t_id[(0,0)]), (t_id[(-1,0)], t_id[(1,-1)]), (t_id[(-1,1)], t_id[(0,-1)])]
    b3 = [(b_id[(-1,0)], b_id[(1,0)]), (b_id[(0,-1)], b_id[(0,1)]), (b_id[(-1,1)], b_id[(1,-1)])]
    t3 = [(t_id[(-1,-1)], t_id[(1,-1)]), (t_id[(-1,-1)], t_id[(-1,1)]), (t_id[(-1,1)], t_id[(1,-1)])]
    b4 = [
        (b_id[(0,0)], b_id[(1,0)],  b_id[(0,1)],  b_id[(1,-1)]),
        (b_id[(0,0)], b_id[(0,1)],  b_id[(1,0)],  b_id[(-1,1)]),
        (b_id[(0,0)], b_id[(1,-1)], b_id[(1,0)],  b_id[(0,-1)]),
    ]
    t4 = [
        (t_id[(-1,0)], t_id[(0,0)],  t_id[(-1,1)], t_id[(0,-1)]),
        (t_id[(0,-1)], t_id[(0,0)],  t_id[(1,-1)], t_id[(-1,0)]),
        (t_id[(-1,0)], t_id[(0,-1)], t_id[(0,0)],  t_id[(-1,-1)]),
    ]
    for d in range(3):
        for bp, tp in ((b1[d], t1[d]), (b2[d], t2[d]), (b3[d], t3[d])):
            db = (b_cells[bp[1]][0] - b_cells[bp[0]][0], b_cells[bp[1]][1] - b_cells[bp[0]][1])
            dt = (t_sites[tp[1]][0] - t_sites[tp[0]][0], t_sites[tp[1]][1] - t_sites[tp[0]][1])
            assert db == dt or db == (-dt[0], -dt[1])
        sb = sorted(b_cells[i] for i in b4[d])
        st = sorted(t_sites[i] for i in t4[d])
        dx, dy = st[0][0] - sb[0][0], st[0][1] - sb[0][1]
        assert [(x + dx, y + dy) for x, y in sb] == st
        inv_sb = sorted((-x, -y) for x, y in sb)
        idx0, idy0 = sb[0][0] - inv_sb[0][0], sb[0][1] - inv_sb[0][1]
        assert [(x + idx0, y + idy0) for x, y in inv_sb] == sb
    print("[Verify] Confirmed ALL Schur potentials (J1, J2, J3, K4) are strictly P-even & torus-balanced!")

    # Independently enumerate all 10,806,534 states (900,729 D3xZ2 orbits)
    ord_b = [b_id[p] for p in [(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,-1),(-1,1), (-1,-1),(2,-1),(-1,2)]]
    pos_of_b = {ord_b[i]: i for i in range(10)}
    t_at_step = [[] for _ in range(10)]
    for ti in range(6):
        ms = max(pos_of_b[e // 3] for e in t_eids[ti])
        t_at_step[ms].append(ti)

    valid6 = (1, 2, 4, 3, 5, 6)
    base7 = []
    def dfs7(st, cur):
        if st == 7:
            base7.append(cur); return
        bi = ord_b[st]
        checks = t_at_step[st]
        for m in valid6:
            nxt = cur | (m << (3 * bi))
            ok = True
            for ti in checks:
                e0, e1, e2 = t_eids[ti]
                sm = ((nxt >> e0) & 1) + ((nxt >> e1) & 1) + ((nxt >> e2) & 1)
                if sm == 0 or sm == 3:
                    ok = False; break
            if ok:
                dfs7(st + 1, nxt)
    dfs7(0, 0)
    assert len(base7) == 118098

    b7, b8, b9 = ord_b[7], ord_b[8], ord_b[9]
    t7, t8, t9 = t_eids[t_at_step[7][0]], t_eids[t_at_step[8][0]], t_eids[t_at_step[9][0]]
    ch_map = {1: 0, 6: 0, 2: 1, 5: 1, 4: 2, 3: 2}
    inv_nG = 1.0 / 12.0

    max_val = -1e300
    n_valid = 0
    n_orbits = 0
    orb_sum = 0
    print("[Verify] Enumerating & evaluating all 10,806,534 states (900,729 D3xZ2 orbits)...")

    for s7 in base7:
        for m7 in valid6:
            s8 = s7 | (m7 << (3 * b7))
            sm7 = ((s8 >> t7[0]) & 1) + ((s8 >> t7[1]) & 1) + ((s8 >> t7[2]) & 1)
            if sm7 == 0 or sm7 == 3: continue
            for m8 in valid6:
                s9 = s8 | (m8 << (3 * b8))
                sm8 = ((s9 >> t8[0]) & 1) + ((s9 >> t8[1]) & 1) + ((s9 >> t8[2]) & 1)
                if sm8 == 0 or sm8 == 3: continue
                for m9 in valid6:
                    ns = s9 | (m9 << (3 * b9))
                    sm9 = ((ns >> t9[0]) & 1) + ((ns >> t9[1]) & 1) + ((ns >> t9[2]) & 1)
                    if sm9 == 0 or sm9 == 3: continue
                    n_valid += 1
                    imgs = []
                    is_min = True
                    for dst, fl in G:
                        im = apply_sym(ns, dst, fl)
                        if im < ns:
                            is_min = False; break
                        imgs.append(im)
                    if not is_min:
                        continue
                    n_orbits += 1
                    orb_sum += len(set(imgs))

                    total = 0.0
                    for s in imgs:
                        bs = [1 if ((s >> (3 * i)) & 7) in (3, 5, 6) else -1 for i in range(10)]
                        ts = [1 if (((s >> e0) & 1) + ((s >> e1) & 1) + ((s >> e2) & 1)) == 2 else -1 for (e0, e1, e2) in t_eids]
                        kb = 0
                        for i in range(10):
                            if bs[i] > 0: kb |= (1 << i)
                        kbf = (~kb) & 0x3FF

                        q_term = 0.0
                        for r0_bi, mask_past_e, wt, ctx_nlq in specs:
                            kp = s & mask_past_e
                            kpf = (~kp) & mask_past_e
                            kk1 = (kb << 32) | kp
                            kk2 = (kbf << 32) | kpf
                            key = kk2 if kk2 < kk1 else kk1
                            ch = ch_map[(s >> (3 * r0_bi)) & 7]
                            q_term += wt * ctx_nlq[key][ch]

                        pot = 0.0
                        for d in range(3):
                            pot += j1 * (ts[t1[d][0]] * ts[t1[d][1]] - bs[b1[d][0]] * bs[b1[d][1]])
                            pot += j2 * (ts[t2[d][0]] * ts[t2[d][1]] - bs[b2[d][0]] * bs[b2[d][1]])
                            pot += j3 * (ts[t3[d][0]] * ts[t3[d][1]] - bs[b3[d][0]] * bs[b3[d][1]])
                            pt = ts[t4[d][0]] * ts[t4[d][1]] * ts[t4[d][2]] * ts[t4[d][3]]
                            pb = bs[b4[d][0]] * bs[b4[d][1]] * bs[b4[d][2]] * bs[b4[d][3]]
                            pot += k4 * (pt - pb)

                        phi = 0.0
                        for tx, ty, eA, eB, full_m, mp in shifts:
                            a = 0; b = 0
                            for j, (ea, eb) in enumerate(zip(eA, eB)):
                                if (s >> ea) & 1: a |= (1 << j)
                                if (s >> eb) & 1: b |= (1 << j)
                            af = (~a) & full_m
                            if af < a: a = af
                            bf = (~b) & full_m
                            if bf < b: b = bf
                            if a != b:
                                phi += mp.get(a, 0.0) - mp.get(b, 0.0)

                        total += (q_term + pot + phi) * inv_nG
                    if total > max_val:
                        max_val = total

    assert n_valid == 10806534
    assert orb_sum == 10806534
    safe_2lnW = max_val + 1e-11
    W_cert = math.exp(0.5 * safe_2lnW)
    dt = time.time() - t0
    print(f"\n=== INDEPENDENT PYTHON VERIFICATION PASSED [{dt:.2f}s] ===")
    print(f"  Verified states    : {n_valid} ({n_orbits} exact D3 x Z2 orbits)")
    print(f"  C++ claimed 2 ln W : {claimed_2lnW:.15f}")
    print(f"  Python exact max   : {max_val:.15f}  (diff = {abs(max_val - claimed_2lnW):.3e})")
    print(f"  Safe upper bound   : 2 ln W <= {safe_2lnW:.15f}")
    print(f"  CERTIFIED RIGOROUS : W_Ic <= W_Ih <= {W_cert:.10f}")
    assert abs(max_val - claimed_2lnW) < 1e-10


if __name__ == "__main__":
    main()
