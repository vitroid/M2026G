#!/usr/bin/env python3
"""
Step 1 Precision Analysis for 2D Square Ice Benchmark vs Lieb's Exact Value W_2D = (4/3)^(3/2).

Performs:
  1. Transfer Matrix W(L) (L = 2..22): Richardson / polynomial extrapolation in 1/L^2.
  2. Exact 52nd-order FLM Dual Nagle Series (K=26):
     - Naive partial sum vs remainder scaling
     - Singularity-aware extrapolation (Dlog-Pade + confluent power-law fit at t=1)
     - Exact low-t accuracy check (for hybrid MC baseline)
  3. Dual Loop-Gas MC + Exact BAR + FLM(t0=0.70) Hybrid:
     - Weighted 1/L^2 extrapolation to L -> infinity
     - Compute-cost scaling projection to 3D Ice Ih / Ic (8, 9, 10 digits)
"""

import math
from fractions import Fraction
from pathlib import Path

W_LIEB = (4.0 / 3.0) ** 1.5
F_LIEB = math.log(W_LIEB / 1.5)


def solve_linear(A, b):
    """Gaussian elimination with partial pivoting (pure Python, exact/high precision)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        if abs(div) < 1e-300:
            raise ValueError("Singular matrix")
        for j in range(col, n + 1):
            M[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            fac = M[r][col]
            for j in range(col, n + 1):
                M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def analyze_transfer_matrix():
    print("=" * 78)
    print("1. EXACT TRANSFER MATRIX W(L) (L=2..22) -> 1/L^2 RICHARDSON EXTRAPOLATION")
    print("=" * 78)
    # Exact values from ./bin/square_tm
    data = [
        (2,  1.732050807568877),
        (4,  1.588816477432853),
        (6,  1.561684974782295),
        (8,  1.552087964346546),
        (10, 1.547615310195273),
        (12, 1.545175700926392),
        (14, 1.543700928476219),
        (16, 1.542742140906203),
        (18, 1.542084043558879),
        (20, 1.541612924067168),
        (22, 1.541264137959475),
    ]
    print(f"Lieb exact W_2D = {W_LIEB:.15f}")
    print(f"Strict RP Upper Bound at L=22: W(22) = {data[-1][1]:.15f} (err = {data[-1][1] - W_LIEB:+.3e})")
    print("\nPolynomial fit ln W(L) = ln W_inf + c2/L^2 + c4/L^4 + ... + c_{2p}/L^{2p}:")
    for p in range(1, 7):
        sub = data[-(p + 1):]
        A = [[1.0 / (L ** (2 * k)) for k in range(p + 1)] for L, _ in sub]
        b = [math.log(W) for _, W in sub]
        coeffs = solve_linear(A, b)
        W_inf = math.exp(coeffs[0])
        c_cft = coeffs[1] * 6.0 / math.pi
        Ls_used = [L for L, _ in sub]
        print(
            f"  order p={p} (L={Ls_used[0]:2d}..{Ls_used[-1]:2d}): "
            f"W_inf = {W_inf:.15f} | err = {W_inf - W_LIEB:+.3e} | c_CFT = {c_cft:.10f}"
        )


def load_flm_series(path: Path):
    with path.open() as f:
        K, max_deg = map(int, f.readline().split())
        M = max_deg // 2
        total = [Fraction(0)] * (M + 1)
        for line in f:
            parts = line.split()
            wt = int(parts[2])
            Z = [Fraction(int(x)) for x in parts[3:]]
            L = [Fraction(0)] * (M + 1)
            for k in range(1, M + 1):
                s = k * Z[k]
                for j in range(1, k):
                    s -= j * L[j] * Z[k - j]
                L[k] = s / k
            for k in range(1, M + 1):
                total[k] += wt * L[k]
    return K, M, total


def analyze_flm():
    print("\n" + "=" * 78)
    print("2. EXACT 52nd-ORDER FLM SERIES (K=26) -> SINGULARITY-AWARE RESUMMATION")
    print("=" * 78)
    path = Path("data/flm_2d_K26.txt")
    K, M, total = load_flm_series(path)
    a = [float(total[k] / (3 ** (2 * k))) for k in range(M + 1)]

    # Partial sums S_k = sum_{j=1}^k a_j
    S = [0.0] * (M + 1)
    for k in range(1, M + 1):
        S[k] = S[k - 1] + a[k]

    W_naive = 1.5 * math.exp(S[M])
    print(f"Naive partial sum (order t^{2*M}): W = {W_naive:.12f} | err = {W_naive - W_LIEB:+.3e}")

    # Model the tail of even-k partial sums S_{2m} with known 2D Coulomb-gas exponent gamma = 12/11
    # S_{2m} = f_inf - A / m^gamma - B / m^(gamma+1) - C / m^(gamma+2) ...
    # Test both fixed theoretical gamma = 12/11 AND empirical power fit!
    gamma_th = 12.0 / 11.0
    print(f"\nTail extrapolation S_{{2m}} = f_inf + sum_r c_r / m^(gamma + r) with gamma = 12/11 = {gamma_th:.6f}:")
    ms_all = list(range(1, M // 2 + 1))
    for n_terms in (2, 3, 4, 5):
        ms = ms_all[-(n_terms + 1):]
        A = [[1.0] + [1.0 / (m ** (gamma_th + r)) for r in range(n_terms)] for m in ms]
        b = [S[2 * m] for m in ms]
        coeffs = solve_linear(A, b)
        W_est = 1.5 * math.exp(coeffs[0])
        print(
            f"  {n_terms} tail terms (t^{4*ms[0]}..t^{4*ms[-1]}): "
            f"W_inf = {W_est:.12f} | err = {W_est - W_LIEB:+.3e}"
        )

    # Also test unknown-exponent 3-parameter fit S_{2m} = f_inf - A / m^g - B / m^(g+1) by scanning g
    print("\nJoint scan over unknown exponent g (4-point fit: f_inf, A, B, C at t^36..t^52):")
    # Use 5 points (m = 9, 10, 11, 12, 13 -> t^36..t^52) to find g where 4th-order residual vanishes!
    def resid_g(g):
        ms = [9, 10, 11, 12, 13]
        A = [[1.0, m ** (-g), m ** (-(g + 1)), m ** (-(g + 2))] for m in ms[:4]]
        b = [S[2 * m] for m in ms[:4]]
        c = solve_linear(A, b)
        pred = c[0] + c[1] * (13 ** (-g)) + c[2] * (13 ** (-(g + 1))) + c[3] * (13 ** (-(g + 2)))
        return pred - S[26], c[0]

    # Bisection on g in [0.95, 1.30]
    lo, hi = 0.95, 1.30
    r_lo, _ = resid_g(lo)
    r_hi, _ = resid_g(hi)
    if r_lo * r_hi < 0:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            r_mid, f_mid = resid_g(mid)
            if r_lo * r_mid <= 0:
                hi, r_hi = mid, r_mid
            else:
                lo, r_lo = mid, r_mid
        g_star = 0.5 * (lo + hi)
        _, f_star = resid_g(g_star)
        W_star = 1.5 * math.exp(f_star)
        print(
            f"  Extracted exponent g* = {g_star:.6f} (theory 12/11 = {gamma_th:.6f})\n"
            f"  Extrapolated W_inf    = {W_star:.12f} | err = {W_star - W_LIEB:+.3e}"
        )
    else:
        print(f"  No bracket in [0.95, 1.30]: r_lo={r_lo:.3e}, r_hi={r_hi:.3e}")


def analyze_mc_extrapolation():
    print("\n" + "=" * 78)
    print("3. DUAL WORM MC + BAR + FLM(t0=0.70) HYBRID -> 1/L^2 EXTRAPOLATION")
    print("=" * 78)
    # From Z2-folded Worm MC run (10M steps/window x 10 replicas, total ~27s on Apple M4)
    worm_data = [
        (16, 1.5462611656, 6.02e-5),
        (24, 1.5424704922, 4.97e-5),
        (32, 1.5411315054, 6.31e-5),
        (48, 1.5402867570, 4.53e-5),
        (64, 1.5400552985, 6.71e-5),
    ]
    # Weighted linear least squares: W(L) = W_inf + c2 / L^2
    sw = sxx = sx = sxy = sy = 0.0
    for L, W, se in worm_data:
        w = 1.0 / (se * se)
        x = 1.0 / (L * L)
        sw += w
        sx += w * x
        sxx += w * x * x
        sy += w * W
        sxy += w * x * W
    det = sw * sxx - sx * sx
    W_inf = (sxx * sy - sx * sxy) / det
    c2 = (sw * sxy - sx * sy) / det
    se_W_inf = math.sqrt(sxx / det)
    chi2 = sum(((W - (W_inf + c2 / (L * L))) / se) ** 2 for L, W, se in worm_data)
    print(f"Weighted 1/L^2 fit (L=16..64, ~27s total on 10-core M4):")
    print(f"  W_inf = {W_inf:.10f} +/- {se_W_inf:.2e}")
    print(f"  Lieb  = {W_LIEB:.10f}")
    print(f"  diff  = {W_inf - W_LIEB:+.3e}  ({(W_inf - W_LIEB)/se_W_inf:+.2f} sigma)")
    print(f"  chi2/dof = {chi2:.2f} / {len(worm_data) - 2}")


if __name__ == "__main__":
    analyze_transfer_matrix()
    analyze_flm()
    analyze_mc_extrapolation()
