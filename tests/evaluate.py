"""Run build/lxcli over tests/fixtures and score it. Usage: python3 -B tests/evaluate.py [--show] [--out results.json]

LaTeX is compared after normalisation: delimiters ($, \\[ \\]) and whitespace removed, \\, dropped,
one-character groups unwrapped (x^{2} == x^2), \\le == \\leq. "exact" means identical after that;
"cer" is the character error rate (edit distance / truth length) on the same normalised strings.
"""

import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"
CLI = HERE.parent / "build" / "lxcli"
MODELS = HERE.parent / "Models" / "moe-ternary"


def norm(s):
    s = s.replace(r"\[", "").replace(r"\]", "").replace("$", "").replace(r"\,", "").replace(r"\displaystyle", "")
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(r"\\le(?![a-z])", r"\\leq", s)
    s = re.sub(r"\\ge(?![a-z])", r"\\geq", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"([\^_])\{([^{}\\])\}", r"\1\2", s)
    return s


def norm_delimited(s):
    """Like norm, but keeps inline $ so math-span placement counts (display \\[ \\] → $)."""
    s = s.replace(r"\[", "$").replace(r"\]", "$")
    return "$".join(norm(part) for part in s.split("$"))


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def run(mode, files):
    args = [str(CLI), mode] + ([str(MODELS)] if mode in ("latex", "both") else []) + [str(FIX / f) for f in files]
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    return {Path(d["file"]).relative_to(FIX).as_posix(): d for d in map(json.loads, out.splitlines())}


def screen(path):
    """Score the app's --selftest output (real on-screen captures)."""
    groups = defaultdict(lambda: {"n": 0, "exact": 0, "cer": 0.0, "ms": 0.0, "errors": 0})
    for r in json.loads(Path(path).read_text()):
        g = groups[r["kind"]]
        g["n"] += 1; g["ms"] += r["ms"]; g["errors"] += bool(r["error"])
        if r["kind"] == "code":
            ok, cer = r["codes"] == r["truth"], 0.0
        elif r["kind"] == "mixed":
            t, o = norm_delimited(r["truth"]), norm_delimited(r["output"].replace("\n", " "))
            ok, cer = t == o, min(1, distance(t, o) / max(1, len(t)))
        else:
            t, o = norm(r["truth"]), norm(r["output"].replace("\n", " "))
            ok, cer = t == o, min(1, distance(t, o) / max(1, len(t)))
        g["exact"] += ok; g["cer"] += cer
        if "--show" in sys.argv:
            print(f"{'✓' if ok else '✗'} {r['file']:24} {r['captured']:>12}  got={(r['codes'] if r['kind'] == 'code' else r['output'])!r} {r['error']}")
    print(f"\n{'kind (on screen)':18} {'exact':>9} {'mean CER':>9} {'errors':>7} {'mean ms':>8}")
    for k, g in groups.items():
        print(f"{k:18} {g['exact']:>4}/{g['n']:<4} {g['cer'] / g['n']:>9.2f} {g['errors']:>7} {g['ms'] / g['n']:>8.0f}")


def main():
    if "--screen" in sys.argv:
        return screen(sys.argv[sys.argv.index("--screen") + 1])
    if "--screen-cases" in sys.argv:  # one case list for the app's --selftest
        cases = json.loads((FIX / "cases.json").read_text()) + json.loads((FIX / "codes" / "codes.json").read_text())
        Path(sys.argv[sys.argv.index("--screen-cases") + 1]).write_text(json.dumps(cases, indent=1))
        return
    show = "--show" in sys.argv
    cases = json.loads((FIX / "cases.json").read_text())
    codes = json.loads((FIX / "codes" / "codes.json").read_text())
    got = run("latex", [c["file"] for c in cases])
    rows, groups = [], defaultdict(lambda: {"n": 0, "exact": 0, "cer": 0.0, "ms": 0.0, "inkKept": 0})
    for c in cases:
        d = got[c["file"]]
        out = d["latex"].replace("\n", " ")
        t, o = norm(c["truth"]), norm(out)
        cer = distance(t, o) / max(1, len(t))
        g = groups[c["kind"]]
        g["n"] += 1; g["exact"] += t == o; g["cer"] += min(cer, 1); g["ms"] += d["ms"]; g["inkKept"] += d["inkKept"] > 0
        delimited = norm_delimited(c["truth"]) == norm_delimited(out)
        g["delimited"] = g.get("delimited", 0) + delimited
        rows.append({"file": c["file"], "kind": c["kind"], "truth": c["truth"], "output": d["latex"], "exact": t == o,
                     "cer": round(cer, 3), "sources": [l["source"] for l in d["lines"]], "ms": round(d["ms"], 1)})
        if show:
            print(f"{'✓' if t == o else '✗'} {c['file']:24} cer={cer:.2f}  truth={c['truth']!r}\n{'':27}got={out!r}")
    mixed_path = FIX / "mixed" / "mixed.json"
    mixed = json.loads(mixed_path.read_text()) if mixed_path.exists() else []
    got = run("both", [c["file"] for c in mixed]) if mixed else {}
    for c in mixed:
        d, g = got[c["file"]], groups["mixed"]
        t, o = norm_delimited(c["truth"]), norm_delimited(d["latex"].replace("\n", " "))
        cer = distance(t, o) / max(1, len(t))
        g["n"] += 1; g["exact"] += t == o; g["cer"] += min(cer, 1); g["ms"] += d["ms"]
        rows.append({"file": c["file"], "kind": "mixed", "truth": c["truth"], "output": d["latex"], "exact": t == o, "cer": round(cer, 3)})
        if show:
            print(f"{'✓' if t == o else '✗'} {c['file']:24} cer={cer:.2f}\n{'':27}got={d['latex']!r}")
    got = run("qr", [c["file"] for c in codes])
    g = groups["code"]
    for c in codes:
        d = got[c["file"]]
        ok = d["codes"] == c["truth"]
        g["n"] += 1; g["exact"] += ok; g["ms"] += d["ms"]
        rows.append({"file": c["file"], "kind": "code", "truth": c["truth"], "output": d["codes"], "exact": ok, "ms": round(d["ms"], 1)})
        if show:
            print(f"{'✓' if ok else '✗'} {c['file']:24} truth={c['truth']} got={d['codes']}")
    print(f"\n{'kind':18} {'exact':>9} {'with $':>7} {'mean CER':>9} {'MoE used':>9} {'mean ms':>8}")
    summary = {}
    for k, g in groups.items():
        summary[k] = {"n": g["n"], "exact": g["exact"], "meanCER": round(g["cer"] / g["n"], 3), "moeUsed": g["inkKept"],
                      "meanMs": round(g["ms"] / g["n"], 1)}
        summary[k]["exactWithDelimiters"] = g.get("delimited", g["exact"])
        print(f"{k:18} {g['exact']:>4}/{g['n']:<4} {(str(g['delimited']) if k.startswith('paragraph') else ''):>7} {g['cer'] / g['n']:>9.2f} {g['inkKept']:>9} {g['ms'] / g['n']:>8.0f}")
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text(json.dumps({"summary": summary, "cases": rows}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
