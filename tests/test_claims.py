"""Automated verification suite for M2026G scientific claims and manuscript sync.

Run from the repository root:
    python3 -m unittest discover -s tests -v

Target runtime: < 15 seconds (including full zero-float 100-bit interval-arithmetic
verification of all 400,242 RosetteExt states in scripts/verify_theorem2b_interval.py).
"""

from fractions import Fraction
import math
import pathlib
import re
import subprocess
import sys
import unittest

try:
    import yaml
except ImportError:
    yaml = None

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MANUSCRIPT_FILES = [
    REPO_ROOT / "paper" / "M2026G_chemrxiv.tex",
    REPO_ROOT / "paper" / "M2026G_ja.tex",
]

CERTIFIED_W_UPPER = "1.5225693461"
CERTIFIED_2LNW_UPPER = "0.840798534039782670"
CERTIFIED_W_IH_LOWER = "1.5045724212"
CERTIFIED_W_IC_LOWER = "1.5045434938"
CERTIFIED_BRACKET_WIDTH = "0.017997"
CERTIFIED_BRACKET_PCT = "51.1"


class TestPaperClaims(unittest.TestCase):
    """Verify machine-readable specifications, code-vs-LaTeX sync, and claims C1-C6."""

    def test_00_metadata_and_utf8(self):
        """Ensure all required Agent-Native files exist, are valid UTF-8, and lack placeholders."""
        required = (
            "AGENTS.md",
            "claims.yaml",
            "EXPLORATION.md",
            "CITATION.cff",
            "LICENSE",
            "README.md",
            ".github/ISSUE_TEMPLATE/peer-review.yml",
            ".github/ISSUE_TEMPLATE/config.yml",
        )
        for rel in required:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing required file: {rel}")
            text = p.read_text(encoding="utf-8")
            self.assertTrue(text.strip(), f"Empty required file: {rel}")
            placeholders = re.findall(r"\{\{[A-Z0-9_]+\}\}", text)
            self.assertEqual(placeholders, [], f"Unfilled placeholders in {rel}: {placeholders}")

        self.assertTrue((REPO_ROOT / "tests" / "test_claims.py").read_text(encoding="utf-8").strip())

        for fname in ("claims.yaml", "CITATION.cff"):
            raw = (REPO_ROOT / fname).read_text(encoding="utf-8")
            if yaml is not None:
                parsed = yaml.safe_load(raw)
                self.assertIsInstance(parsed, dict, f"{fname} did not parse as YAML mapping")
            if fname == "claims.yaml":
                for key in ("artifact:", "assumptions:", "models:", "claims:", "non_claims:"):
                    self.assertIn(key, raw)
            if fname == "CITATION.cff":
                for key in ("cff-version:", "title:", "authors:", "version:", "preferred-citation:"):
                    self.assertIn(key, raw)

    def test_C1_theorem1_q0_audit_and_sync(self):
        """Claim C1: Verify strict Q=0 MC audit log metrics and sync with both manuscripts."""
        log_path = REPO_ROOT / "data" / "theorem1_sys_check.log"
        self.assertTrue(log_path.exists(), "Missing data/theorem1_sys_check.log")
        log = log_path.read_text(encoding="utf-8")

        # 1. Exact 3x4 TM finite-Lz audit: Lz=16 relative diff < 1e-8
        m_lz16 = re.search(r"Lz=16\s*\(mirror sep\s*8\):.*?rel diff vs inf\s*=\s*([+-]?[0-9.eE+-]+)", log)
        self.assertIsNotNone(m_lz16, "Missing Lz=16 exact TM entry in log")
        self.assertLess(abs(float(m_lz16.group(1))), 1.0e-8)

        # 2. Q=0 ergodicity cross-check: all L=6,8,10 differences <= 1.2 sigma
        erg_matches = re.findall(
            r"L=\s*(6|8|10)\s*\|\s*Strict Q=0:.*?diff=([+-]?[0-9.]+)s \(del\),\s*([+-]?[0-9.]+)s \(chi\)",
            log,
        )
        self.assertEqual(len(erg_matches), 3, "Expected 3 ergodicity cross-check sizes (6,8,10)")
        for _, z_del, z_chi in erg_matches:
            self.assertLessEqual(abs(float(z_del)), 1.2)
            self.assertLessEqual(abs(float(z_chi)), 1.2)

        # 3. Strict Q=0 Lz convergence across ALL 5 heights Lz = 8, 12, 16, 24, 32
        part3 = log.split("=== Part 3:")[1].split("=== Part 4:")[0]
        lz_chis = re.findall(r"L=10 Lz=\s*(8|12|16|24|32).*?chi=([0-9.]+)", part3)
        self.assertEqual(len(lz_chis), 5, "Expected all 5 Lz values (8,12,16,24,32)")
        for lz_str, chi_str in lz_chis:
            chi_val = float(chi_str)
            self.assertGreater(chi_val, 0.258, f"Anomalous low chi at Lz={lz_str}")
            self.assertLess(chi_val, 0.263, f"Anomalous high chi at Lz={lz_str}")

        # 4. Pooled plateau delta_hk, chi2/dof, and direct RR(eta*) rescaled by certified W_Ic lower bound
        m_plat = re.search(
            r"Constant plateau delta_hk = ([0-9.eE+-]+) \+/- ([0-9.eE+-]+) \(([0-9.]+) sigma\) \| chi2/dof = ([0-9.]+)/4",
            log,
        )
        self.assertIsNotNone(m_plat)
        self.assertAlmostEqual(float(m_plat.group(1)), 1.1564e-3, delta=1e-6)
        self.assertAlmostEqual(float(m_plat.group(2)), 3.9123e-5, delta=1e-7)
        self.assertAlmostEqual(float(m_plat.group(3)), 29.6, delta=0.1)
        self.assertAlmostEqual(float(m_plat.group(4)), 3.18, delta=0.05)

        m_rr = re.search(
            r"Direct RR\(eta\*=-0\.0048\) plateau dW >= ([0-9.eE+-]+) \+/- ([0-9.eE+-]+) \(([0-9.]+) sigma\)",
            log,
        )
        self.assertIsNotNone(m_rr)
        W0_log = 1.50747
        W_min = float(CERTIFIED_W_IC_LOWER)
        rr_dlnW = float(m_rr.group(1)) / W0_log
        rr_dW_cert = rr_dlnW * W_min
        self.assertAlmostEqual(rr_dlnW, 1.2557e-6, delta=2e-9)
        self.assertAlmostEqual(rr_dW_cert, 1.8893e-6, delta=2e-9)
        self.assertAlmostEqual(float(m_rr.group(3)), 13.4, delta=0.1)

        # 5. Check Jensen bias across Part 4 is < 2e-9
        part4 = log.split("=== Part 4:")[1]
        dreps = [abs(float(x)) for x in re.findall(r"dRep=([+-]?[0-9.eE+-]+)", part4)]
        self.assertGreaterEqual(len(dreps), 14)
        self.assertLess(max(dreps), 2.0e-9)

        # 6. Verify sync with both English and Japanese manuscripts
        for tex_path in MANUSCRIPT_FILES:
            tex = tex_path.read_text(encoding="utf-8")
            self.assertIn("1.156", tex, f"Missing pooled delta_hk in {tex_path.name}")
            self.assertIn("29.6", tex, f"Missing +29.6 sigma in {tex_path.name}")
            self.assertIn("1.89", tex, f"Missing direct RR bound 1.89 in {tex_path.name}")
            self.assertIn("1.256", tex, f"Missing d(ln W) bound 1.256 in {tex_path.name}")

    def test_C2_nagle_series_28_exact_arithmetic(self):
        """Claim C2: Recompute exact rational 28th-order Nagle series differences from raw data."""
        ser_path = REPO_ROOT / "data" / "series_3d_28.txt"
        self.assertTrue(ser_path.exists())
        raw = ser_path.read_text(encoding="utf-8")

        def parse_block(header: str) -> dict[int, Fraction]:
            for block in raw.split("=== Exact Dual Nagle Series:"):
                if block.strip().startswith(header):
                    coeffs = {}
                    for m in re.finditer(r"u\^\s*(\d+):\s*([0-9]+/[0-9]+)", block):
                        coeffs[int(m.group(1))] = Fraction(m.group(2))
                    return coeffs
            raise AssertionError(f"Block not found: {header}")

        ih = parse_block("IceIh")
        ic = parse_block("IceIc")
        self.assertEqual(sorted(ih.keys()), list(range(6, 30, 2)))
        self.assertEqual(sorted(ic.keys()), list(range(6, 30, 2)))

        # Exact equality through t^14
        for deg in (6, 8, 10, 12, 14):
            self.assertEqual(ih[deg], ic[deg], f"Unexpected mismatch at t^{deg}")

        # First splitting at t^16: Delta u_16 = +192
        self.assertEqual(ih[16] - ic[16], Fraction(192, 1))

        # Check exact partial-sum differences (both direct W_Ih(t)-W_Ic(t) and bulk-scaled W0 * sum da)
        s_ih = 0.0
        s_ic = 0.0
        s_da = 0.0
        cum_dW_direct = {}
        cum_dW_bulk = {}
        W0 = 1.50747
        for deg in range(6, 30, 2):
            a_ih = float(ih[deg]) / (3 ** deg)
            a_ic = float(ic[deg]) / (3 ** deg)
            s_ih += a_ih
            s_ic += a_ic
            s_da += (a_ih - a_ic)
            cum_dW_direct[deg] = 1.5 * math.exp(s_ih) - 1.5 * math.exp(s_ic)
            cum_dW_bulk[deg] = W0 * s_da

        self.assertAlmostEqual(cum_dW_bulk[16], 6.724e-6, delta=2e-9)
        self.assertAlmostEqual(cum_dW_bulk[28], 4.132e-6, delta=2e-9)
        self.assertAlmostEqual(cum_dW_direct[28], 4.130e-6, delta=2e-9)

        for tex_path in MANUSCRIPT_FILES:
            tex = tex_path.read_text(encoding="utf-8")
            self.assertIn("6.724", tex)
            self.assertIn("4.132", tex)
            self.assertIn("2.8\\text{--}4.1", tex)

    def test_C3_theorem2_interval_certificate(self):
        """Claim C3: Execute zero-float 100-bit interval-arithmetic verifier on RosetteExt certificate."""
        script = REPO_ROOT / "scripts" / "verify_theorem2b_interval.py"
        cert = REPO_ROOT / "data" / "theorem2b_rosette_best_cert.txt"
        proc = subprocess.run(
            [sys.executable, str(script), str(cert)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=60,
        )
        out = proc.stdout
        self.assertIn("RIGOROUS ZERO-FLOAT INTERVAL VERIFICATION PASSED", out)
        self.assertIn(f"Rigorous 2 ln W <= : {CERTIFIED_2LNW_UPPER}", out)
        self.assertIn(f"CERTIFIED RIGOROUS : W_Ic <= W_Ih <= {CERTIFIED_W_UPPER}", out)

        for tex_path in MANUSCRIPT_FILES:
            tex = tex_path.read_text(encoding="utf-8")
            self.assertIn("\\newcommand{\\WupBest}{" + CERTIFIED_W_UPPER + "}", tex)
            self.assertIn("\\newcommand{\\WupCertLog}{" + CERTIFIED_2LNW_UPPER + "}", tex)

    def test_C4_theorem3_lower_bounds_and_bracket(self):
        """Claim C4: Verify open-tube lower-bound logs, floor rounding, and -51.1% bracket width."""
        small_log = (REPO_ROOT / "data" / "theorem2d_small.log").read_text(encoding="utf-8")
        log_4x6 = (REPO_ROOT / "data" / "theorem2d_4x6.log").read_text(encoding="utf-8")
        log_5x6 = (REPO_ROOT / "data" / "theorem2d_5x6.log").read_text(encoding="utf-8")

        self.assertIn("1.5033603955", small_log)
        self.assertIn("1.5040525106", small_log)
        self.assertIn("1.5042297276", log_4x6)
        self.assertIn("1.5042577492", log_4x6)
        self.assertIn("1.5045434939", log_5x6)
        self.assertIn("1.5045724213", log_5x6)

        # Conservative -1e-10 floor decrement on pre-archived 5x6 log
        w_up = float(CERTIFIED_W_UPPER)
        w_lo_ih = float(CERTIFIED_W_IH_LOWER)
        w_lo_ic = float(CERTIFIED_W_IC_LOWER)
        self.assertAlmostEqual(w_lo_ih, 1.5045724213 - 1e-10, places=12)
        self.assertAlmostEqual(w_lo_ic, 1.5045434939 - 1e-10, places=12)

        width = w_up - w_lo_ih
        self.assertLessEqual(width, float(CERTIFIED_BRACKET_WIDTH))
        reduction_pct = (1.0 - width / 0.036836) * 100.0
        self.assertAlmostEqual(reduction_pct, float(CERTIFIED_BRACKET_PCT), delta=0.1)

        for tex_path in MANUSCRIPT_FILES:
            tex = tex_path.read_text(encoding="utf-8")
            self.assertIn("\\newcommand{\\WloIhBest}{" + CERTIFIED_W_IH_LOWER + "}", tex)
            self.assertIn("\\newcommand{\\WloIcBest}{" + CERTIFIED_W_IC_LOWER + "}", tex)
            self.assertIn("\\newcommand{\\BracketWidthIh}{" + CERTIFIED_BRACKET_WIDTH + "}", tex)

    def test_C5_lean_zero_sorry_and_axioms(self):
        """Claim C5: Confirm Lean 4 files contain zero sorry/custom axioms and print 20 theorem axioms."""
        lean_dir = REPO_ROOT / "lean"
        lean_files = [lean_dir / "IceEntropy.lean"] + sorted((lean_dir / "IceEntropy").glob("*.lean"))
        self.assertEqual(len(lean_files), 4)

        for lf in lean_files:
            code = lf.read_text(encoding="utf-8")
            # Strip comments before checking for sorry / axiom declarations
            code_no_block = re.sub(r"/-.*?-/", "", code, flags=re.DOTALL)
            code_clean = re.sub(r"--.*", "", code_no_block)
            self.assertIsNone(re.search(r"\bsorry\b", code_clean), f"Found sorry in {lf.name}")
            self.assertIsNone(re.search(r"^\s*axiom\b", code_clean, flags=re.MULTILINE), f"Found custom axiom in {lf.name}")
            self.assertIsNone(re.search(r"\bnative_decide\b", code_clean), f"Found native_decide in {lf.name}")

        top = (lean_dir / "IceEntropy.lean").read_text(encoding="utf-8")
        print_axioms = re.findall(r"^#print axioms\s+IceEntropy\.", top, flags=re.MULTILINE)
        self.assertEqual(len(print_axioms), 20, "Expected 20 #print axioms checks in lean/IceEntropy.lean")

    def test_C6_code_docs_manuscript_sync(self):
        """Claim C6: Ensure headline bounds and non-overclaiming phrasing match across docs & TeX."""
        doc_files = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "THEOREM1_NOTE.md",
            REPO_ROOT / "THEOREM2_NOTE.md",
            REPO_ROOT / "claims.yaml",
            *MANUSCRIPT_FILES,
        ]
        for path in doc_files:
            text = path.read_text(encoding="utf-8")
            # No stale rounded-down upper bound 1.5225693460 (allow explicit 15-digit 1.522569346000588)
            stale_up = re.findall(r"1\.5225693460(?!00588)", text)
            self.assertEqual(stale_up, [], f"Stale rounded-down upper bound in {path.name}")
            # No stale un-decremented 5x6 lower bounds
            self.assertNotIn("1.5045724213", text, f"Stale un-floored 5x6 Ih bound in {path.name}")
            self.assertNotIn("1.5045434939", text, f"Stale un-floored 5x6 Ic bound in {path.name}")
            self.assertNotIn("assumption-free", text, f"Stale overclaiming phrase in {path.name}")


if __name__ == "__main__":
    unittest.main()
