"""Score build/bench.json (from build/lxbench) against tests/data/bench/*/cases.json.

Math: the output's delimiters, spacing commands and spaces are dropped, one-character groups are
unwrapped (x^{2} == x^2), \\left/\\right removed; "exact" is equality after that, "CER" the
character edit distance over the truth length (capped at 1), "≤10% CER" the share within 10%.
GNHK words: case-insensitive equality of the letters (Vision may wrap a lone letter as $x$).
ZXing: the decoded payload equals the reference text exactly; compared with the counts ZXing's own
blackbox tests require of its reader (QRCodeBlackBox{1..6}TestCase).
Usage: python3 -B tests/score_benchmark.py [build/bench.json] [--md]
"""

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE / "data" / "bench"
ZXING_REFERENCE = {  # (0°, 90°, 180°, 270°) images ZXing must decode, from its test cases
    "qrcode-1": (17, 14, 17, 14), "qrcode-2": (32, 30, 31, 31), "qrcode-3": (38, 39, 36, 39),
    "qrcode-4": (36, 35, 35, 35), "qrcode-5": (19, 19, 19, 19), "qrcode-6": (15, 14, 13, 14),
}


def norm(s):
    s = s.replace(r"\[", "").replace(r"\]", "").replace("$", "")
    s = re.sub(r"\\(displaystyle|left|right|,|;|!|quad|qquad)(?![a-zA-Z])", "", s)
    s = s.replace("~", "")
    s = re.sub(r"\\(le|ge)(?![a-z])", r"\\\1q", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"([\^_])\{([^{}\\])\}", r"\1\2", s)
    return s


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def main():
    path = Path(next((a for a in sys.argv[1:] if not a.startswith("--")), HERE.parent / "build" / "bench.json"))
    bench = json.loads(path.read_text())
    # Runs before the fix counted rusage CPU time in Mach ticks (41.67 ns on Apple silicon) as ns.
    tick = 1 if bench.get("machine", {}).get("cpuTimeUnits") == "ns" else 125 / 3
    for data in bench["sets"].values():
        e = data.get("energy") or {}
        if e.get("cpuCoresBusy") is not None:
            e["cpuCoresBusy"] *= tick
    report = {"coldStart": bench["coldStart"], "peakFootprintMB": bench["peakFootprintMB"], "idle": bench.get("idle"), "sets": {}}
    for name, data in bench["sets"].items():
        truth = {c["file"]: c for c in json.loads((BENCH / name / "cases.json").read_text())}
        rows, ms = data["cases"], [r["ms"] for r in data["cases"] if "ms" in r]
        res = {"n": len(rows), "p50ms": statistics.median(ms), "p95ms": pct(ms, .95), "energy": data.get("energy")}
        if name == "zxing":
            by = defaultdict(lambda: [0, 0])
            for r in rows:
                c = truth[r["file"]]
                ok = [x.strip() for x in r.get("codes", [])] == [t.strip() for t in c["truth"]]
                by[(c["set"], c["rotation"])][0] += ok
                by[(c["set"], c["rotation"])][1] += 1
            res["exact"] = sum(v[0] for v in by.values())
            res["byRotation"] = {deg: sum(v[0] for (s, d), v in by.items() if d == deg) for deg in (0, 90, 180, 270)}
            res["perRotationTotal"] = sum(v[1] for (s, d), v in by.items() if d == 0)
            res["zxingReference"] = {deg: sum(r[i] for r in ZXING_REFERENCE.values()) for i, deg in enumerate((0, 90, 180, 270))}
            res["bySet"] = {s: [sum(by[(s, d)][0] for d in (0, 90, 180, 270)), sum(by[(s, d)][1] for d in (0, 90, 180, 270)),
                                sum(ZXING_REFERENCE[s])] for s in ZXING_REFERENCE}
        elif name == "gnhk":
            hits, cers = 0, []
            for r in rows:
                t = truth[r["file"]]["truth"].lower()
                o = re.sub(r"[^a-z]", "", r.get("output", "").lower())
                hits += t == o
                cers.append(min(1, distance(t, o) / len(t)))
            res.update(exact=hits, meanCER=statistics.mean(cers))
        else:
            hits, cers, empty, moe = 0, [], 0, 0
            for r in rows:
                t, o = norm(truth[r["file"]]["truth"]), norm(r.get("output", ""))
                hits += t == o
                cers.append(min(1, distance(t, o) / max(1, len(t))))
                empty += not o
                moe += r.get("inkKept", 0) > 0
            res.update(exact=hits, meanCER=statistics.mean(cers), within10=sum(c <= .1 for c in cers), empty=empty, moeUsed=moe)
        report["sets"][name] = res
    out = path.with_name(path.stem + "_scores.json")
    out.write_text(json.dumps(report, indent=1))
    for name, r in report["sets"].items():
        e = r.get("energy") or {}
        acc = f"{r['exact']}/{r['n']}" + (f"  CER {r['meanCER']:.2f}" if "meanCER" in r else "")
        print(f"{name:12} {acc:22} p50 {r['p50ms']:6.0f} ms  p95 {r['p95ms']:6.0f} ms  "
              f"CPU {e.get('processCpuMJPerImage', float('nan')):6.1f} mJ/read {e.get('cpuCoresBusy', float('nan')):4.2f} cores  +system {e.get('addedSystemMJPerImage') or float('nan'):6.0f} mJ/read")
    if "zxing" in report["sets"]:
        z = report["sets"]["zxing"]
        print("zxing by rotation", z["byRotation"], "of", z["perRotationTotal"], "each; ZXing's reader is required to reach", z["zxingReference"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
