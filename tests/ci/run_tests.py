"""Latexify test suite (what GitHub CI runs). Needs ./build.sh to have run; Python stdlib only.

  python3 tests/ci/run_tests.py [-v] [-k pattern]

Groups:
  Bundle     the built app: version from VERSION, both MoE models present, valid signature
  RowLatex   text → LaTeX conversion (pure logic): exact match with golden outputs
  Scoring    the benchmark normaliser
  Ternary    model file format, and the C kernel against PyTorch reference logits
  InkReader  the MoE alone on 40 synthetic handwritten crops, ternary (C) and fp16 (Core ML)
  Pipeline   whole-image recognition (Vision + MoE) on rendered, paragraph and handwritten fixtures
  Barcodes   20 QR / barcode fixtures, one with no code; mixed pages with text and codes
  AppUI      the Shortcuts window, driven by the app's --shortcut-test hook (needs a GUI session)

Vision ships with macOS and its readings shift between releases, so the Vision-dependent groups
assert floors below this machine's results (see FLOORS), not exact outputs. Everything that does
not depend on Vision must match exactly. Scores go to build/test-results.json and, on GitHub,
to the job summary.
"""

import json
import os
import plistlib
import re
import struct
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / "tests" / "ci"
FIX = CI / "fixtures"
GOLD = CI / "golden"
BUILD = ROOT / "build"
CLI = BUILD / "lxcli"
APP = BUILD / "Latexify.app"
TERNARY = ROOT / "Models" / "moe-ternary"
FP16 = ROOT / "Models" / "moe"
sys.path.insert(0, str(ROOT / "tests"))
from evaluate import distance, norm  # noqa: E402

# Measured on macOS 27 (22 Dec 2026): rendered 5/15, paragraphs 2/6, hand-synthetic 28/40 (ternary) and
# 30/40 (fp16), codes 18/20, MoE alone 35/40 (ternary) and 36/40 (fp16).
FLOORS = {"rendered": 3, "hand-synthetic": 18, "codes": 15, "ink-ternary": 33, "ink-fp16": 32, "ink-ternary-golden": 38}
MAX_PARAGRAPH_CER = 0.15
MUST_DECODE = ["codes/qr_large.png", "codes/qr_small.png", "codes/qr_in_page.png", "codes/qr_two.png",
               "codes/code128.png", "codes/aztec.png", "codes/none.png"]
RESULTS = {}


def lxcli(mode, *args):
    out = subprocess.run([str(CLI), mode, *map(str, args)], capture_output=True, text=True, check=True, timeout=600).stdout
    return {Path(d["file"]).resolve().relative_to(FIX).as_posix(): d for d in map(json.loads, out.splitlines())}


def cases(kind=None):
    c = json.loads((FIX / "cases.json").read_text())
    return [x for x in c if kind is None or x["kind"] == kind]


class Bundle(unittest.TestCase):
    def test_version_and_contents(self):
        info = plistlib.loads((APP / "Contents" / "Info.plist").read_bytes())
        version = (ROOT / "VERSION").read_text().strip()
        self.assertRegex(version, r"^\d+\.\d+\.\d+$")
        self.assertEqual(info["CFBundleShortVersionString"], version)
        self.assertEqual(info["CFBundleIdentifier"], "com.marksongtech.latex")
        self.assertTrue(info["LSUIElement"])
        res = APP / "Contents" / "Resources"
        self.assertEqual((res / info["CFBundleIconFile"]).read_bytes(), (ROOT / "assets/Latexify.icns").read_bytes())
        self.assertEqual((res / "LICENSE").read_bytes(), (ROOT / "LICENSE").read_bytes())
        self.assertTrue((res / "moe-ternary" / "ternary.bin").is_file())
        self.assertTrue((res / "moe-ternary" / "router.json").is_file())
        for m in ("trunk", "word", "equation"):
            self.assertTrue((res / "moe" / f"{m}.mlmodelc").is_dir(), m)

    def test_signature(self):
        r = subprocess.run(["codesign", "--verify", "--deep", "--strict", str(APP)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


class RowLatex(unittest.TestCase):
    def test_golden_rows(self):
        for c in json.loads((GOLD / "row_cases.json").read_text()):
            with self.subTest(input=c["input"]):
                out = subprocess.run([str(CLI), "row", c["input"]], capture_output=True, text=True, check=True).stdout.rstrip("\n")
                self.assertEqual(out, c["latex"])


class Scoring(unittest.TestCase):
    def test_norm(self):
        self.assertEqual(norm(r"\[ x^{2} + 1 \]"), norm("$x^2+1$"))
        self.assertEqual(norm(r"a \le b"), norm(r"a\leq b"))
        self.assertNotEqual(norm("x^{23}"), norm("x^23"))
        self.assertEqual(distance("kitten", "sitting"), 3)


class Ternary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = BUILD / "parity"
        subprocess.run(["clang", "-O2", "-I", str(ROOT / "Sources"), str(ROOT / "tests/ternary/parity.c"),
                        str(ROOT / "Sources/ternary.c"), "-o", str(cls.tool)], check=True)

    def test_file_format(self):
        data = (TERNARY / "ternary.bin").read_bytes()
        self.assertEqual(data[:4], b"TERN")
        version, layers = struct.unpack_from("<II", data, 4)
        self.assertEqual((version, layers), (2, 10))  # 2 bits per weight; trunk 2 + word 4 + equation 4
        self.assertLess(len(data), 64 * 1024)

    def test_kernel_matches_pytorch(self):
        n = 8
        out = BUILD / "parity.f32"
        r = subprocess.run([str(self.tool), str(TERNARY / "ternary.bin"), str(GOLD / "ternary_inputs.f32"), str(n), str(out)],
                           capture_output=True, text=True, check=True)
        self.assertIn("206388 weights", r.stderr)
        got = struct.unpack(f"<{n * 11880}f", out.read_bytes())
        ref = struct.unpack(f"<{n * 2280}f", (GOLD / "ternary_logits.f32").read_bytes())
        worst = 0.0
        for i in range(n):
            mine = got[i * 11880 + 9600:(i + 1) * 11880]  # skip features: word (38×40) + equation (19×40) logits
            theirs = ref[i * 2280:(i + 1) * 2280]
            worst = max(worst, max(abs(a - b) for a, b in zip(mine, theirs)))
            for start, classes in ((0, 38), (1520, 19)):  # argmax per time step must be identical
                for t in range(40):
                    col = lambda v: [v[start + k * 40 + t] for k in range(classes)]
                    a, b = col(mine), col(theirs)
                    self.assertEqual(a.index(max(a)), b.index(max(b)), f"input {i} t={t}")
        RESULTS["ternary max |C - PyTorch|"] = worst
        self.assertLess(worst, 1e-3)


class InkReader(unittest.TestCase):
    def check(self, models, floor, label):
        hand = cases("hand-synthetic")
        got = lxcli("ink", models, *[FIX / c["file"] for c in hand])
        ok = sum(norm(c["truth"]) == norm(got[c["file"]]["text"]) for c in hand)
        RESULTS[f"MoE alone, {label}"] = f"{ok}/{len(hand)}"
        self.assertGreaterEqual(ok, FLOORS[floor])
        return got

    def test_ternary(self):
        got = self.check(TERNARY, "ink-ternary", "ternary (C kernel)")
        golden = json.loads((GOLD / "ink_ternary.json").read_text())
        same = sum(got[f]["text"] == t for f, t in golden.items())
        RESULTS["MoE alone, ternary identical to golden"] = f"{same}/{len(golden)}"
        self.assertGreaterEqual(same, FLOORS["ink-ternary-golden"])

    def test_fp16(self):
        self.check(FP16, "ink-fp16", "fp16 (Core ML)")


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = cases()
        cls.got = lxcli("latex", TERNARY, *[FIX / c["file"] for c in cls.cases])

    def exact(self, kind):
        cs = [c for c in self.cases if c["kind"] == kind]
        ok = sum(norm(c["truth"]) == norm(self.got[c["file"]]["latex"].replace("\n", " ")) for c in cs)
        RESULTS[f"pipeline {kind}"] = f"{ok}/{len(cs)}"
        return ok

    def test_rendered(self):
        self.assertGreaterEqual(self.exact("rendered"), FLOORS["rendered"])

    def test_handwritten(self):
        self.assertGreaterEqual(self.exact("hand-synthetic"), FLOORS["hand-synthetic"])

    def test_paragraphs(self):
        cs = [c for c in self.cases if c["kind"].startswith("paragraph")]
        cer = sum(min(1, distance(norm(c["truth"]), norm(self.got[c["file"]]["latex"].replace("\n", " "))) / len(norm(c["truth"])))
                  for c in cs) / len(cs)
        RESULTS["pipeline paragraphs mean CER"] = round(cer, 3)
        self.assertLessEqual(cer, MAX_PARAGRAPH_CER)

    def test_every_image_reads_something(self):
        empty = [c["file"] for c in self.cases if not self.got[c["file"]]["latex"].strip()]
        self.assertLessEqual(len(empty), 2, empty)


class Barcodes(unittest.TestCase):
    def test_codes(self):
        codes = json.loads((FIX / "codes" / "codes.json").read_text())
        got = lxcli("qr", *[FIX / c["file"] for c in codes])
        ok = [c["file"] for c in codes if got[c["file"]]["codes"] == c["truth"]]
        RESULTS["codes"] = f"{len(ok)}/{len(codes)}"
        for f in MUST_DECODE:
            self.assertIn(f, ok)
        self.assertGreaterEqual(len(ok), FLOORS["codes"])

    def test_mixed_pages_keep_codes(self):
        mixed = json.loads((FIX / "mixed" / "mixed.json").read_text())
        got = lxcli("both", TERNARY, *[FIX / c["file"] for c in mixed])
        for c in mixed:
            for payload in c["codes"]:
                self.assertIn(payload, got[c["file"]]["latex"], c["file"])


class AppUI(unittest.TestCase):
    """The Shortcuts window: the app opens it, feeds key events to its recorders and logs each outcome."""

    def test_shortcut_window(self):
        log = Path.home() / "Library" / "Logs" / "Latexify" / "latexify.log"
        start = log.stat().st_size if log.exists() else 0
        subprocess.run([str(APP / "Contents" / "MacOS" / "Latexify"), "--shortcut-test"], timeout=120, check=True)
        time.sleep(0.5)
        text = log.read_bytes()[start:].decode()
        RESULTS["app shortcut test"] = "ran"
        for expected in ["plain L → 'Add ⌘, ⌃ or ⌥", "⌃⌥L → 'Saved ⌃⌥L.'", "is already the LaTeX shortcut.",
                         "Esc → recording=0", "F5 → 'Saved F5.'", "restore → 'Restored ⇧⌘2 and ⌥⇧⌘2.'"]:
            self.assertIn(expected, text)


def main():
    BUILD.mkdir(exist_ok=True)
    if not CLI.exists() or not APP.exists():
        sys.exit("Run ./build.sh first.")
    prog = unittest.main(module=__name__, exit=False, verbosity=2 if "-v" in sys.argv else 1, argv=[sys.argv[0]] + [a for a in sys.argv[1:] if a != "-v"])
    r = prog.result
    (BUILD / "test-results.json").write_text(json.dumps({"scores": RESULTS, "tests": r.testsRun, "failures": len(r.failures),
                                                          "errors": len(r.errors)}, indent=1, ensure_ascii=False))
    lines = ["| Check | Result |", "|---|---|"] + [f"| {k} | {v} |" for k, v in RESULTS.items()]
    print("\n" + "\n".join(lines))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            status = "passed" if r.wasSuccessful() else "FAILED"
            f.write(f"## Latexify tests: {r.testsRun} run, {status}\n\n" + "\n".join(lines) + "\n")
    sys.exit(0 if r.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
