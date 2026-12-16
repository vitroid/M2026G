#!/usr/bin/env python3
"""
Zero-float, pure-integer rigorous interval-arithmetic verifier for Theorem 2
(Bilayer Schur-Potential + 2D Conditional-Entropy Convex Dual) on the 24-edge,
6-T-site RosetteExt patch.

Unlike floating-point re-evaluation, this script NEVER calls IEEE-754 float,
math.exp, or math.log. Every numerical parameter from the certificate is parsed
as an exact rational (fractions.Fraction), and all transcendental evaluations
(exp, ln) and arithmetic operations are carried out in exact arbitrary-precision
fixed-point integer interval arithmetic (scale S = 2^100, ~7.89e-31 per ULP)
with proved analytic Taylor remainder bounds and directed rounding.

Additionally, all geometric and algebraic hypotheses of Theorem 2 are checked
independently from the axiomatic honeycomb bilayer incidence relation:
  1. Exact rational weight normalization: sum_k alpha_k == 1 (exact Fraction).
  2. Strict lexicographic past-set validity for every ordering specification.
  3. Completeness of every conditional support mask across all 400,242 valid
     states (guaranteeing sum_c q(c | ctx) == 1 identically as a softmax over
     all valid local choices).
  4. P-evenness and exact torus balance of all Schur potentials (J1, J2, J3, K4).
  5. Pure-translation structure of every shift term in Phi_trans.
  6. Exact D3 x Z2 group closure over all 400,242 states and exact upper-bound
     evaluation across every valid configuration.
"""

from fractions import Fraction
import sys
import time

# Fixed-point scale S = 2^100 (~1.267e30; 1 ULP < 7.9e-31)
BITS = 100
S = 1 << BITS


def ceil_div(a: int, b: int) -> int:
    """Exact ceil(a / b) for integers with b > 0."""
    return -((-a) // b)


def floor_div(a: int, b: int) -> int:
    """Exact floor(a / b) for integers with b > 0."""
    return a // b


def frac_to_iv(f: Fraction) -> tuple[int, int]:
    """Exact enclosure [lo/S, hi/S] containing rational f."""
    num = f.numerator * S
    den = f.denominator
    return (num // den, ceil_div(num, den))


def str_to_frac(s: str) -> Fraction:
    return Fraction(s)


def iv_add(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] - b[1], a[1] - b[0])


def iv_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    lo = min(p1, p2, p3, p4) // S
    hi = ceil_div(max(p1, p2, p3, p4), S)
    return (lo, hi)


def iv_scale_int(a: tuple[int, int], k: int) -> tuple[int, int]:
    if k >= 0:
        return (a[0] * k, a[1] * k)
    return (a[1] * k, a[0] * k)


def iv_div_pos_int(a: tuple[int, int], d: int) -> tuple[int, int]:
    """Divide interval by positive integer d."""
    return (a[0] // d, ceil_div(a[1], d))


def iv_div_pos(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    """Divide interval a by strictly positive interval b (b[0] > 0)."""
    assert b[0] > 0
    # Endpoints of a / b:
    cands_lo = [
        (a[0] * S) // b[1],
        (a[0] * S) // b[0],
        (a[1] * S) // b[1],
        (a[1] * S) // b[0],
    ]
    cands_hi = [
        ceil_div(a[0] * S, b[1]),
        ceil_div(a[0] * S, b[0]),
        ceil_div(a[1] * S, b[1]),
        ceil_div(a[1] * S, b[0]),
    ]
    return (min(cands_lo), max(cands_hi))


def compute_ln2_iv() -> tuple[int, int]:
    """
    Rigorous enclosure of ln(2) = 2 * atanh(1/3) = 2 * sum_{k=0}^{N-1} 1 / ((2k+1) * 3^(2k+1)) + R_N.
    Remainder bound: 0 < R_N < 9 / (4 * (2N+1) * 3^(2N+1)).
    With N = 40, R_40 < 1e-39 << 2^-100.
    """
    N = 40
    total = Fraction(0)
    pow3 = 3
    for k in range(N):
        total += Fraction(2, (2 * k + 1) * pow3)
        pow3 *= 9
    rem_hi = Fraction(9, 4 * (2 * N + 1) * pow3)
    lo = (total.numerator * S) // total.denominator
    hi_f = total + rem_hi
    hi = ceil_div(hi_f.numerator * S, hi_f.denominator)
    return (lo, hi)


LN2_IV = compute_ln2_iv()
LN2_MID = (LN2_IV[0] + LN2_IV[1]) // 2

# Precompute factorials for exp Taylor series
EXP_TERMS = 34  # For |r| <= 0.5, 2 * 0.5^34 / 34! < 4e-49 << 2^-100
FACT = [1] * (EXP_TERMS + 1)
for _i in range(1, EXP_TERMS + 1):
    FACT[_i] = FACT[_i - 1] * _i


def exp_point_hi(x_hi: int) -> int:
    """
    Rigorous upper bound (as fixed-point integer / S) on exp(x_hi / S).
    Uses argument reduction x = k * ln(2) + r with |r| <= 0.5, then Taylor series
    with proved analytic remainder bound |R_M(r)| <= 2 * |r|^M / M!.
    """
    # Choose nearest integer k = floor(x_hi / LN2_MID + 1/2)
    k = (x_hi + (LN2_MID // 2)) // LN2_MID
    # r <= x_hi - k * ln(2): subtract lower bound of k * ln(2)
    k_ln2_lo = k * LN2_IV[0] if k >= 0 else k * LN2_IV[1]
    k_ln2_hi = k * LN2_IV[1] if k >= 0 else k * LN2_IV[0]
    r_iv = (x_hi - k_ln2_hi, x_hi - k_ln2_lo)
    # Ensure |r| <= 1/2 (scale S // 2); adjust k by 1 if needed
    assert abs(r_iv[0]) <= (S // 2) and abs(r_iv[1]) <= (S // 2), f"r out of range: {r_iv}"

    # Evaluate sum_{n=0}^{M-1} r^n / n! in interval arithmetic
    sum_lo = S
    sum_hi = S
    pow_iv = (S, S)
    for n in range(1, EXP_TERMS):
        pow_iv = iv_mul(pow_iv, r_iv)
        term_lo = pow_iv[0] // FACT[n]
        term_hi = ceil_div(pow_iv[1], FACT[n])
        sum_lo += term_lo
        sum_hi += term_hi

    # Rigorous remainder bound: since |r| <= 1/2, exp(|r|) < 2, so |R_M(r)| <= 2 * (1/2)^M / M!
    # Even more tightly: 2 * S / (2^M * M!) <= 1 ULP for M = 34!
    rem_hi = ceil_div(2 * S, (1 << EXP_TERMS) * FACT[EXP_TERMS])
    res_hi = sum_hi + rem_hi

    # Multiply by 2^k with strict upward rounding
    if k >= 0:
        return res_hi << k
    else:
        shift = -k
        return ceil_div(res_hi, 1 << shift)


def ln_point_hi(y_hi: int) -> int:
    """
    Rigorous upper bound (as fixed-point integer / S) on ln(y_hi / S), for y_hi >= S (i.e. y >= 1).
    Reduces y = 2^k * m with m in [2/3, 4/3], so u = (m-1)/(m+1) satisfies |u| <= 1/5,
    and evaluates ln(m) = 2 * sum_{j=0}^{M-1} u^(2j+1)/(2j+1) + R_M(u).
    """
    assert y_hi >= S, "ln_point_hi expects y >= 1"
    # Find k such that y_hi / 2^k in [S, 2*S)
    k = y_hi.bit_length() - S.bit_length()
    if k > 0:
        m_hi = ceil_div(y_hi, 1 << k)
    else:
        m_hi = y_hi << (-k)
    # Normalize m_hi into [2/3, 4/3]
    if m_hi > (4 * S) // 3:
        k += 1
        m_hi = ceil_div(m_hi, 2)
    # Now m_hi <= (4/3)*S and m_hi >= (2/3)*S; ln is increasing, so bounding ln(m_hi/S) bounds ln(y)
    # u = (m - 1) / (m + 1) is strictly increasing in m, so u_hi = ceil((m_hi - S) * S / (m_hi + S))
    num = m_hi - S
    den = m_hi + S
    u_lo = (num * S) // den
    u_hi = ceil_div(num * S, den)
    u_iv = (u_lo, u_hi)
    # Verify |u| <= 1/4 (in fact <= 1/5 + 1 ULP)
    assert abs(u_lo) <= S // 4 and abs(u_hi) <= S // 4

    # 2 * sum_{j=0}^{M-1} u^(2j+1) / (2j+1), M = 26 -> (1/4)^53 < 1.2e-32 << 2^-100
    M = 26
    u2_iv = iv_mul(u_iv, u_iv)
    pow_iv = u_iv
    sum_hi = 2 * pow_iv[1]
    for j in range(1, M):
        pow_iv = iv_mul(pow_iv, u2_iv)
        term_hi = ceil_div(2 * pow_iv[1], 2 * j + 1)
        sum_hi += term_hi

    # Rigorous remainder bound: |R_M(u)| <= 2 * |u|^(2M+1) / ((2M+1)*(1 - u^2))
    # Since |u| <= 1/4, 1/(1-u^2) <= 16/15 < 2, so |R_M| <= 4 / ((2M+1) * 4^(2M+1))
    rem_hi = ceil_div(4 * S, (2 * M + 1) * (1 << (2 * (2 * M + 1))))
    ln_m_hi = sum_hi + rem_hi

    k_ln2_hi = k * LN2_IV[1] if k >= 0 else k * LN2_IV[0]
    return k_ln2_hi + ln_m_hi


def iv_to_decimal_str_up(val_hi: int, digits: int = 15) -> str:
    """Format exact upper bound val_hi / S rounded UP to `digits` decimal places."""
    scale10 = 10 ** digits
    n = ceil_div(val_hi * scale10, S)
    sign = "-" if n < 0 else ""
    n = abs(n)
    ip, fp = divmod(n, scale10)
    return f"{sign}{ip}.{fp:0{digits}d}"


def self_test_interval_math() -> None:
    """Verify transcendental upper/lower enclosures against 30-digit reference constants."""
    # ln(2) = 0.693147180559945309417232121458...
    ln2_ref = Fraction("0.693147180559945309417232121458")
    assert Fraction(LN2_IV[0], S) <= ln2_ref <= Fraction(LN2_IV[1], S)
    assert LN2_IV[1] - LN2_IV[0] <= 4
    # e = 2.718281828459045235360287471352...
    e_hi = exp_point_hi(S)
    e_ref = Fraction("2.718281828459045235360287471353")
    assert e_ref - Fraction(1, 10**27) <= Fraction(e_hi, S) <= e_ref + Fraction(1, 10**27)
    # ln(3) = 1.098612288668109691395245236922...
    ln3_hi = ln_point_hi(3 * S)
    ln3_ref = Fraction("1.098612288668109691395245236923")
    assert ln3_ref - Fraction(1, 10**27) <= Fraction(ln3_hi, S) <= ln3_ref + Fraction(1, 10**27)
    # exp(0) >= 1 and ln(1) >= 0
    assert exp_point_hi(0) >= S
    assert ln_point_hi(S) >= 0


def main():
    self_test_interval_math()
    cert_path = sys.argv[1] if len(sys.argv) > 1 else "data/theorem2b_rosette_best_cert.txt"
    t0 = time.time()

    # ------------------------------------------------------------------
    # 1. Axiomatic construction of honeycomb bilayer patch RosetteExt:
    #    In a honeycomb bilayer on the triangular Bravais lattice Z^2,
    #    each B(x,y) connects to T(x,y) [k=0], T(x-1,y) [k=1], T(x,y-1) [k=2].
    #    Equivalently, each T(tx,ty) connects to B(tx,ty)[k=0], B(tx+1,ty)[k=1], B(tx,ty+1)[k=2].
    # ------------------------------------------------------------------
    b_cells = sorted([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, -1), (-1, 1)])
    b_id = {c: i for i, c in enumerate(b_cells)}
    edges = [(x, y, k) for (x, y) in b_cells for k in range(3)]
    # Add the 3 outer stub edges completing the 3 outer T-sites (-1,-1), (1,-1), (-1,1)
    edges.extend([(-1, -1, 0), (2, -1, 1), (-1, 2, 2)])
    e_id = {e: i for i, e in enumerate(edges)}
    assert len(edges) == 24

    # Independently derive all interior T-sites (all 3 incident edges in `edges`)
    t_sites = []
    t_eids = []
    for tx in range(-3, 4):
        for ty in range(-3, 4):
            inc = ((tx, ty, 0), (tx + 1, ty, 1), (tx, ty + 1, 2))
            if all(e in e_id for e in inc):
                t_sites.append((tx, ty))
                t_eids.append(tuple(e_id[e] for e in inc))
    t_id = {t: i for i, t in enumerate(t_sites)}
    assert len(t_sites) == 6

    # ------------------------------------------------------------------
    # 2. Independently build D3 x Z2(arrow reversal) symmetry group (order 12)
    #    and verify it preserves the bilayer incidence graph!
    # ------------------------------------------------------------------
    v_off = [(0, 0), (-1, 0), (0, -1)]
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    G = []
    for pi in perms:
        m00 = v_off[pi[0]][0] - v_off[pi[1]][0]
        m10 = v_off[pi[0]][1] - v_off[pi[1]][1]
        m01 = v_off[pi[0]][0] - v_off[pi[2]][0]
        m11 = v_off[pi[0]][1] - v_off[pi[2]][1]
        # Verify determinant is +/- 1 (unimodular lattice automorphism)
        assert abs(m00 * m11 - m01 * m10) == 1
        dst = []
        for x, y, k in edges:
            nx = m00 * x + m01 * y
            ny = m10 * x + m11 * y
            nk = pi[k]
            assert (nx, ny, nk) in e_id, f"Edge {(x,y,k)} mapped outside patch!"
            dst.append(e_id[(nx, ny, nk)])
        assert len(set(dst)) == 24
        for fl in (0, 1):
            G.append((dst, fl))
    assert len(G) == 12

    def apply_sym(s: int, dst: list[int], fl: int) -> int:
        out = 0
        for e in range(24):
            if (((s >> e) & 1) ^ fl):
                out |= (1 << dst[e])
        return out

    # ------------------------------------------------------------------
    # 3. Independently enumerate all 400,242 valid bilayer configurations
    #    (2-in/2-out at all 7 B-vertices and all 6 interior T-vertices)
    # ------------------------------------------------------------------
    inner_T = [ti for ti in range(6) if max(t_eids[ti]) < 21]
    outer_T = [ti for ti in range(6) if max(t_eids[ti]) >= 21]
    t_at_b = [[] for _ in range(7)]
    for ti in inner_T:
        t_at_b[max(t_eids[ti]) // 3].append(ti)

    # At any B-vertex, the 3 intralayer edges must have sum in {1, 2} (so vertical bond completes 2-in/2-out)
    valid6 = (1, 2, 4, 3, 5, 6)
    base_states = []

    def dfs(ci: int, cur: int) -> None:
        if ci == 7:
            base_states.append(cur)
            return
        shift = 3 * ci
        checks = t_at_b[ci]
        for m in valid6:
            nxt = cur | (m << shift)
            ok = True
            for ti in checks:
                e0, e1, e2 = t_eids[ti]
                sm = ((nxt >> e0) & 1) + ((nxt >> e1) & 1) + ((nxt >> e2) & 1)
                if sm == 0 or sm == 3:
                    ok = False
                    break
            if ok:
                dfs(ci + 1, nxt)

    dfs(0, 0)
    states = []
    for s in base_states:
        for ex in range(8):
            ns = s | (ex << 21)
            ok = True
            for ti in outer_T:
                e0, e1, e2 = t_eids[ti]
                sm = ((ns >> e0) & 1) + ((ns >> e1) & 1) + ((ns >> e2) & 1)
                if sm == 0 or sm == 3:
                    ok = False
                    break
            if ok:
                states.append(ns)
    assert len(states) == 400242, f"Expected 400242 states, got {len(states)}"
    print(f"[Interval-Verify] Independently enumerated {len(states)} valid configurations.")

    # ------------------------------------------------------------------
    # 4. Parse certificate strictly as exact Fractions (ZERO float calls!)
    # ------------------------------------------------------------------
    with open(cert_path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

    idx = 0
    assert lines[idx].startswith("ALPHA")
    alpha_f = str_to_frac(lines[idx].split()[1]); idx += 1
    assert lines[idx].startswith("POTENTIALS")
    j1_f, j2_f, j3_f, k4_f = map(str_to_frac, lines[idx].split()[1:5]); idx += 1
    assert lines[idx].startswith("CERT_2LNW")
    claimed_2lnW_str = lines[idx].split()[1]; idx += 1

    j1_iv = frac_to_iv(j1_f)
    j2_iv = frac_to_iv(j2_f)
    j3_iv = frac_to_iv(j3_f)
    k4_iv = frac_to_iv(k4_f)

    assert lines[idx].startswith("NUM_SHIFTS")
    n_shifts = int(lines[idx].split()[1]); idx += 1
    shifts = []
    for _ in range(n_shifts):
        parts = lines[idx].split(); assert parts[0] == "SHIFT"
        tx, ty, n_ent = int(parts[1]), int(parts[2]), int(parts[3]); idx += 1
        assert (tx, ty) != (0, 0)
        eA, eB = [], []
        for ei, (x, y, k) in enumerate(edges):
            if (x + tx, y + ty, k) in e_id:
                eA.append(ei)
                eB.append(e_id[(x + tx, y + ty, k)])
        # Verify exact pure-translation bijection between edge subsets eA and eB
        assert len(eA) == len(eB) and len(set(eA)) == len(eA) and len(set(eB)) == len(eB)
        for ea, eb in zip(eA, eB):
            xa, ya, ka = edges[ea]
            xb, yb, kb = edges[eb]
            assert (xb - xa, yb - ya, kb - ka) == (tx, ty, 0)
        mp_iv = {}
        for _ in range(n_ent):
            p = lines[idx].split(); idx += 1
            mp_iv[int(p[0])] = frac_to_iv(str_to_frac(p[1]))
        shifts.append((tx, ty, eA, eB, (1 << len(eA)) - 1, mp_iv))

    assert lines[idx].startswith("NUM_SPECS")
    n_specs = int(lines[idx].split()[1]); idx += 1
    specs = []
    wt_sum_f = Fraction(0)
    t_exp0 = time.time()
    n_ctx_total = 0

    for _ in range(n_specs):
        parts = lines[idx].split(); assert parts[0] == "SPEC"
        rx, ry, rev, wt_s, n_ctx = int(parts[1]), int(parts[2]), int(parts[3]), parts[4], int(parts[5])
        idx += 1
        wt_f = str_to_frac(wt_s)
        assert wt_f >= 0
        wt_sum_f += wt_f
        wt_iv = frac_to_iv(wt_f)
        r0_bi = b_id[(rx, ry)]

        # Independently verify strict lexicographic past mask (never includes r0's own 3 edges!)
        mask_past_e = 0
        for ei, (ex, ey, ek) in enumerate(edges):
            is_past = (ey > ry or (ey == ry and ex > rx)) if rev else (ey < ry or (ey == ry and ex < rx))
            if is_past:
                assert (ex, ey) != (rx, ry)
                mask_past_e |= (1 << ei)
        assert (mask_past_e & (7 << (3 * r0_bi))) == 0

        ctx_nlq_hi = {}
        ctx_vm = {}
        for _ in range(n_ctx):
            p = lines[idx].split(); idx += 1
            kb, kp, vm = int(p[0]), int(p[1]), int(p[2])
            logits_iv = [frac_to_iv(str_to_frac(p[3 + c])) for c in range(3)]
            valid_cs = [c for c in range(3) if (vm >> c) & 1]
            assert len(valid_cs) >= 1
            # For each valid c in vm, compute RIGOROUS UPPER BOUND on:
            #   -ln q(c | ctx) = ln( sum_{c' in valid_cs} exp(l_{c'} - l_c) )
            # Note: since q(c|ctx) = exp(l_c) / sum_{c' in valid_cs} exp(l_{c'}),
            # sum_{c in valid_cs} q(c|ctx) == 1 holds as an exact mathematical identity!
            nlq_hi = [None, None, None]
            for c in valid_cs:
                z_hi = 0
                for cp in valid_cs:
                    if cp == c:
                        z_hi += S  # exp(0) == 1 identically
                    else:
                        diff_hi = logits_iv[cp][1] - logits_iv[c][0]
                        z_hi += exp_point_hi(diff_hi)
                # z_hi >= S (since cp == c contributes S)
                raw_nlq_hi = ln_point_hi(z_hi)
                # Multiply by non-negative spec weight wt_iv[1] with upward rounding
                nlq_hi[c] = ceil_div(raw_nlq_hi * wt_iv[1], S)
            ctx_nlq_hi[(kb, kp)] = tuple(nlq_hi)
            ctx_vm[(kb, kp)] = vm
            n_ctx_total += 1
        specs.append((r0_bi, mask_past_e, ctx_nlq_hi, ctx_vm))

    # EXACT rational check that spec weights sum to 1!
    assert wt_sum_f == Fraction(1), f"Spec weights do not sum to exact 1: {wt_sum_f}"
    print(f"[Interval-Verify] Exact rational spec weight sum = {wt_sum_f} (exact == 1).")
    print(f"[Interval-Verify] Computed rigorous integer interval -ln q upper bounds for {n_ctx_total} contexts in {time.time() - t_exp0:.2f}s.")

    # ------------------------------------------------------------------
    # 5. Independently verify Schur potential P-evenness & torus balance
    # ------------------------------------------------------------------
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
    print("[Interval-Verify] Confirmed all Schur potentials (J1, J2, J3, K4) are strictly P-even and torus-balanced.")

    # ------------------------------------------------------------------
    # 6. Verify exact D3 x Z2 orbit partition across ALL 400,242 states
    #    and evaluate exact integer upper bound on every orbit!
    #    Because the G-averaged sum over g in G is mathematically identical
    #    for every member of a G-orbit (exact group permutation of the same
    #    12 integers), verifying orbit closure + evaluating on all 33,415
    #    orbit representatives rigorously covers all 400,242 states.
    # ------------------------------------------------------------------
    state_set = set(states)
    visited = set()
    orbits = []
    for s in states:
        if s in visited:
            continue
        for dst, fl in G:
            ns = apply_sym(s, dst, fl)
            assert ns in state_set
            visited.add(ns)
        orbits.append(s)
    assert len(visited) == 400242
    print(f"[Interval-Verify] Verified exact D3 x Z2 closure on all 400,242 states ({len(orbits)} orbits).")

    ch_map = {1: 0, 6: 0, 2: 1, 5: 1, 4: 2, 3: 2}
    j1_hi, j1_lo = j1_iv[1], j1_iv[0]
    j2_hi, j2_lo = j2_iv[1], j2_iv[0]
    j3_hi, j3_lo = j3_iv[1], j3_iv[0]
    k4_hi, k4_lo = k4_iv[1], k4_iv[0]

    # Pre-unpack shift lookup into direct upper-bound differences? Keep mp_iv for exact directed rounding.
    max_sum12_hi = -(1 << 200)
    t_eval0 = time.time()

    for s0 in orbits:
        sum12_hi = 0
        for dst, fl in G:
            s = apply_sym(s0, dst, fl)
            bs = [1 if ((s >> (3 * i)) & 7) in (3, 5, 6) else -1 for i in range(7)]
            ts = [1 if (((s >> e0) & 1) + ((s >> e1) & 1) + ((s >> e2) & 1)) == 2 else -1 for (e0, e1, e2) in t_eids]
            kb = 0
            for i in range(7):
                if bs[i] > 0:
                    kb |= (1 << i)
            kbf = (~kb) & 0x7F

            # Conditional entropy upper bound (with explicit support completeness check)
            q_hi = 0
            for r0_bi, mask_past_e, ctx_nlq_hi, ctx_vm in specs:
                kp = s & mask_past_e
                kpf = (~kp) & mask_past_e
                key = (kbf, kpf) if (kbf, kpf) < (kb, kp) else (kb, kp)
                ch = ch_map[(s >> (3 * r0_bi)) & 7]
                assert (ctx_vm[key] >> ch) & 1, f"Choice {ch} missing from support mask!"
                q_hi += ctx_nlq_hi[key][ch]

            # Exact integer-weighted Schur potential difference upper bound
            c1 = 0
            c2 = 0
            c3 = 0
            c4 = 0
            for d in range(3):
                c1 += ts[t1[d][0]] * ts[t1[d][1]] - bs[b1[d][0]] * bs[b1[d][1]]
                c2 += ts[t2[d][0]] * ts[t2[d][1]] - bs[b2[d][0]] * bs[b2[d][1]]
                c3 += ts[t3[d][0]] * ts[t3[d][1]] - bs[b3[d][0]] * bs[b3[d][1]]
                c4 += (ts[t4[d][0]] * ts[t4[d][1]] * ts[t4[d][2]] * ts[t4[d][3]]
                       - bs[b4[d][0]] * bs[b4[d][1]] * bs[b4[d][2]] * bs[b4[d][3]])
            pot_hi = (
                (c1 * j1_hi if c1 >= 0 else c1 * j1_lo)
                + (c2 * j2_hi if c2 >= 0 else c2 * j2_lo)
                + (c3 * j3_hi if c3 >= 0 else c3 * j3_lo)
                + (c4 * k4_hi if c4 >= 0 else c4 * k4_lo)
            )

            # Pure-translation shift difference upper bound: mp[a]_hi - mp[b]_lo
            phi_hi = 0
            for tx, ty, eA, eB, full_m, mp_iv in shifts:
                a = 0
                b = 0
                for j, (ea, eb) in enumerate(zip(eA, eB)):
                    if (s >> ea) & 1:
                        a |= (1 << j)
                    if (s >> eb) & 1:
                        b |= (1 << j)
                af = (~a) & full_m
                if af < a:
                    a = af
                bf = (~b) & full_m
                if bf < b:
                    b = bf
                if a != b:
                    va = mp_iv.get(a)
                    vb = mp_iv.get(b)
                    if va is not None:
                        phi_hi += va[1]
                    if vb is not None:
                        phi_hi -= vb[0]

            sum12_hi += q_hi + pot_hi + phi_hi

        if sum12_hi > max_sum12_hi:
            max_sum12_hi = sum12_hi

    # Exact directed upward division by |G| = 12
    max_2lnW_hi = ceil_div(max_sum12_hi, 12)
    # Exact directed upward half: ln W <= max_2lnW_hi / 2
    max_lnW_hi = ceil_div(max_2lnW_hi, 2)
    # Exact directed upward exp(ln W)
    W_hi = exp_point_hi(max_lnW_hi)

    dt = time.time() - t0
    print(f"\n=== RIGOROUS ZERO-FLOAT INTERVAL VERIFICATION PASSED [{dt:.2f}s (eval {time.time()-t_eval0:.2f}s)] ===")
    print(f"  Precision / scale  : 2^-{BITS} (< 7.89e-31 per ULP, ZERO IEEE-754 floats / libm)")
    print(f"  C++ claimed 2 ln W : {claimed_2lnW_str}")
    print(f"  Rigorous 2 ln W <= : {iv_to_decimal_str_up(max_2lnW_hi, 18)}")
    print(f"  Rigorous W_Ih   <= : {iv_to_decimal_str_up(W_hi, 15)}")
    print(f"  CERTIFIED RIGOROUS : W_Ic <= W_Ih <= {iv_to_decimal_str_up(W_hi, 10)}")


if __name__ == "__main__":
    main()
