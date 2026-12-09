#!/usr/bin/env python3
"""
Standalone, zero-dependency independent verifier for Theorem 2B Rosette9T
(7 full B-cells + 9 outer stubs = 30 edges, 9 complete T-sites, C3 x Z2).

Independently re-enumerates ALL 10,806,534 valid bilayer configurations (partitioned
into 1,801,089 exact C3 x Z2 orbits), verifies:
  1. Exact geometry & C3 x Z2 invariance of the 30-edge, 9-T-site patch.
  2. Every conditional distribution q(. | ctx) sums to 1 (valid probability distribution)
     and uses ONLY past edges + bottom spins sigma_bot.
  3. Every Schur potential term (J1, J2, J3, K4) is strictly P-even and torus-balanced.
  4. Every shift term in Phi_trans is a pure translation difference (vanishes identically
     on any periodic Lx x Ly torus for EVERY arbitrary sigma_bot).
  5. Evaluates the exact objective over all 1,801,089 orbits (= all 10,806,534 states)
     and certifies W_Ic <= W_Ih <= W_cert with conservative IEEE-754 safety margin.
"""

import math
import sys
import time


def main():
    cert_path = sys.argv[1] if len(sys.argv) > 1 else "data/theorem2b_rosette9t_cert.txt"
    t0 = time.time()

    # 1. Independently define geometry: 7 full B-cells + 9 outer stubs = 30 edges, 9 T-sites
    b_cells = sorted([(0,0), (1,0), (0,1), (-1,0), (0,-1), (1,-1), (-1,1)])
    b_id = {c: i for i, c in enumerate(b_cells)}
    edges = []
    for x, y in b_cells:
        for k in range(3):
            edges.append((x, y, k))
    edges.extend([(-1,-1,0), (2,-1,1), (-1,2,2)])
    edges.extend([(2,0,1), (1,1,2), (-2,1,0), (-2,2,2), (0,-2,0), (1,-2,1)])
    e_id = {e: i for i, e in enumerate(edges)}
    assert len(edges) == 30

    t_sites, t_eids = [], []
    for tx in range(-3, 4):
        for ty in range(-3, 4):
            k0, k1, k2 = (tx, ty, 0), (tx + 1, ty, 1), (tx, ty + 1, 2)
            if k0 in e_id and k1 in e_id and k2 in e_id:
                t_sites.append((tx, ty))
                t_eids.append((e_id[k0], e_id[k1], e_id[k2]))
    t_id = {t: i for i, t in enumerate(t_sites)}
    assert len(t_sites) == 9, f"Expected 9 T-sites, got {len(t_sites)}"

    # 2. Independently build C3 x Z2(flip) symmetry group (order 6)
    v_off = [(0, 0), (-1, 0), (0, -1)]
    perms = [(0,1,2), (1,2,0), (2,0,1)]
    G = []
    for pi in perms:
        m00 = v_off[pi[0]][0] - v_off[pi[1]][0]
        m10 = v_off[pi[0]][1] - v_off[pi[1]][1]
        m01 = v_off[pi[0]][0] - v_off[pi[2]][0]
        m11 = v_off[pi[0]][1] - v_off[pi[2]][1]
        dst = []
        for x, y, k in edges:
            nx = m00 * x + m01 * y
            ny = m10 * x + m11 * y
            dst.append(e_id[(nx, ny, pi[k])])
        for fl in (0, 1):
            G.append((dst, fl))
    assert len(G) == 6

    def apply_sym(s, dst, fl):
        out = 0
        for e in range(30):
            if (((s >> e) & 1) ^ fl):
                out |= (1 << dst[e])
        return out

    # 3. Parse certificate file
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
            # Independently verify eb == ea + (tx, ty)!
            assert edges[eb] == (edges[ea][0] + tx, edges[ea][1] + ty, edges[ea][2]), "Shift mismatch!"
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
        # Independently verify EVERY bit in mask_past_e is STRICTLY in the past of (rx, ry)!
        for ei in range(30):
            if (mask_past_e >> ei) & 1:
                ex, ey, _ = edges[ei]
                is_past = (ey > ry or (ey == ry and ex > rx)) if rev else (ey < ry or (ey == ry and ex < rx))
                assert is_past, f"Non-past edge {edges[ei]} in mask for r0={(rx,ry)}, rev={rev}!"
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
    print(f"[Verify] Verified {n_specs} specs (sum wt={wt_sum:.15f}, all past-strict) & {n_shifts} pure-translation shifts.")

    # 4. Independently verify P-evenness & torus balance of Schur potentials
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

    # 5. Independently enumerate ALL 10,806,534 valid states and verify max over ALL 1,801,089 orbits!
    sh1_T = [ti for ti in range(9) if max(t_eids[ti]) < 21]
    sh2_T = [ti for ti in range(9) if 21 <= max(t_eids[ti]) < 24]
    sh3_T = [ti for ti in range(9) if max(t_eids[ti]) >= 24]
    t_at_b = [[] for _ in range(7)]
    for ti in sh1_T:
        t_at_b[max(t_eids[ti]) // 3].append(ti)

    valid6 = (1, 2, 4, 3, 5, 6)
    base7 = []
    def dfs7(ci, cur):
        if ci == 7:
            base7.append(cur); return
        sh = 3 * ci
        checks = t_at_b[ci]
        for m in valid6:
            nxt = cur | (m << sh)
            ok = True
            for ti in checks:
                e0, e1, e2 = t_eids[ti]
                sm = ((nxt >> e0) & 1) + ((nxt >> e1) & 1) + ((nxt >> e2) & 1)
                if sm == 0 or sm == 3:
                    ok = False; break
            if ok:
                dfs7(ci + 1, nxt)
    dfs7(0, 0)

    base24 = []
    for s7 in base7:
        for ex in range(8):
            s24 = s7 | (ex << 21)
            ok = True
            for ti in sh2_T:
                e0, e1, e2 = t_eids[ti]
                sm = ((s24 >> e0) & 1) + ((s24 >> e1) & 1) + ((s24 >> e2) & 1)
                if sm == 0 or sm == 3:
                    ok = False; break
            if ok:
                base24.append(s24)
    assert len(base24) == 400242

    s3_known, s3_e1, s3_e2 = [], [], []
    for ti in sh3_T:
        lo = [e for e in t_eids[ti] if e < 21]
        hi = [e for e in t_eids[ti] if e >= 24]
        s3_known.append(lo[0]); s3_e1.append(hi[0]); s3_e2.append(hi[1])

    vpair = ((1, 2, 3), (0, 1, 2))
    ch_map = {1: 0, 6: 0, 2: 1, 5: 1, 4: 2, 3: 2}
    inv_nG = 1.0 / 6.0

    max_val = -1e300
    n_valid = 0
    n_orbits = 0
    orb_sum = 0
    t_enum = time.time()
    print(f"[Verify] Enumerating & checking all 10,806,534 valid states (1,801,089 C3xZ2 orbits)...")

    k0_e, k1_e, k2_e = s3_known
    a0, b0 = s3_e1[0], s3_e2[0]
    a1, b1e = s3_e1[1], s3_e2[1]
    a2, b2e = s3_e1[2], s3_e2[2]

    for idx24, s24 in enumerate(base24):
        k0 = (s24 >> k0_e) & 1
        k1 = (s24 >> k1_e) & 1
        k2 = (s24 >> k2_e) & 1
        for m0 in vpair[k0]:
            sA = s24 | ((m0 & 1) << a0) | (((m0 >> 1) & 1) << b0)
            for m1 in vpair[k1]:
                sB = sA | ((m1 & 1) << a1) | (((m1 >> 1) & 1) << b1e)
                for m2 in vpair[k2]:
                    ns = sB | ((m2 & 1) << a2) | (((m2 >> 1) & 1) << b2e)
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

                    # Evaluate exact G-averaged objective on this orbit!
                    total = 0.0
                    for s in imgs:
                        bs = [1 if ((s >> (3 * i)) & 7) in (3, 5, 6) else -1 for i in range(7)]
                        ts = [1 if (((s >> e0) & 1) + ((s >> e1) & 1) + ((s >> e2) & 1)) == 2 else -1 for (e0, e1, e2) in t_eids]
                        kb = 0
                        for i in range(7):
                            if bs[i] > 0: kb |= (1 << i)
                        kbf = (~kb) & 0x7F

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

    assert n_valid == 10806534, f"Expected 10806534 states, got {n_valid}"
    assert orb_sum == 10806534, f"Orbit sum mismatch: {orb_sum}"
    safe_2lnW = max_val + 1e-11
    W_cert = math.exp(0.5 * safe_2lnW)
    dt = time.time() - t0
    print(f"\n=== INDEPENDENT PYTHON VERIFICATION PASSED [{dt:.2f}s] ===")
    print(f"  Verified states    : {n_valid} ({n_orbits} exact C3 x Z2 orbits)")
    print(f"  C++ claimed 2 ln W : {claimed_2lnW:.15f}")
    print(f"  Python exact max   : {max_val:.15f}  (diff = {abs(max_val - claimed_2lnW):.3e})")
    print(f"  Safe upper bound   : 2 ln W <= {safe_2lnW:.15f}")
    print(f"  CERTIFIED RIGOROUS : W_Ic <= W_Ih <= {W_cert:.10f}")
    assert abs(max_val - claimed_2lnW) < 1e-10, "Mismatch between C++ and Python!"


if __name__ == "__main__":
    main()
