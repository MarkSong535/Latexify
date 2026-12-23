"""Score build/variants_{latex,qr}.json (from build/lxvariants): accuracy per variant on the image mix,
and cost averaged over the rounds (each round runs the variants in the opposite order).

Accuracy uses the same rules as score_benchmark.py. "changed" counts images whose output differs
from the baseline's. Cost columns: wall ms per read; process CPU time and CPU energy per read
(exact, this process only); GPU W (system-wide, idle subtracted); system W added over idle (whole
Mac including the Neural Engine, noisy). Usage: python3 -B tests/score_variants.py [--md]
"""

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_benchmark import distance, norm  # noqa: E402

BENCH = HERE / "data" / "bench"
BUILD = HERE.parent / "build"


def truths():
    t = {}
    for f in BENCH.glob("*/cases.json"):
        for c in json.loads(f.read_text()):
            t[c["file"]] = c
    return t


def score_latex(rows, truth):
    by = defaultdict(lambda: [0, 0, []])
    for r in rows:
        c = truth[r["file"]]
        s = r["file"].split("/")[0]
        if s == "gnhk":
            t, o = c["truth"].lower(), re.sub(r"[^a-z]", "", r["output"].lower())
        else:
            t, o = norm(c["truth"]), norm(r["output"])
        by[s][0] += t == o
        by[s][1] += 1
        by[s][2].append(min(1, distance(t, o) / max(1, len(t))))
    return {s: (v[0], v[1], statistics.mean(v[2])) for s, v in sorted(by.items())}


def score_qr(rows, truth):
    ok = sum([x.strip() for x in r["codes"]] == [t.strip() for t in truth[r["file"]]["truth"]] for r in rows)
    return {"zxing": (ok, len(rows), None)}


def main():
    truth = truths()
    md = "--md" in sys.argv
    for mode in ("latex", "qr"):
        path = BUILD / f"variants_{mode}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        idle_gpu, idle_sys = data["idle"]["gpuW"], data["idle"]["systemW"]
        runs = defaultdict(list)
        for r in data["runs"]:
            runs[r["variant"]].append(r)
        base_out = {c["file"]: c.get("output", c.get("codes")) for c in runs["baseline"][0]["cases"]}
        print(f"\n{mode}: {data['images']} images, idle system {idle_sys:.1f} W")
        rows = []
        for name, rs in runs.items():
            cases = next(r["cases"] for r in rs if "cases" in r)
            acc = (score_latex if mode == "latex" else score_qr)(cases, truth)
            changed = sum(c.get("output", c.get("codes")) != base_out[c["file"]] for c in cases)
            ms = statistics.mean(r["msPerRead"] for r in rs)
            cpu_ms = statistics.mean(r["cpuSecondsPerRead"] for r in rs) * 1000
            cpu_mj = statistics.mean(r["cpuMJPerRead"] for r in rs)
            gpu = statistics.mean(r["window"]["gpuJ"] / r["window"]["seconds"] for r in rs) - idle_gpu
            sysw = [r["window"]["systemW"] for r in rs if r["window"]["systemW"] is not None]
            sys_mj = statistics.mean((r["window"]["systemW"] - idle_sys) * r["window"]["seconds"] * 1000 / r["reads"] for r in rs if r["window"]["systemW"])
            rows.append((name, acc, changed, ms, cpu_ms, cpu_mj, gpu, statistics.mean(sysw) - idle_sys if sysw else float("nan"), sys_mj,
                         [round(x - idle_sys, 1) for x in sysw]))
        sets = list(rows[0][1])
        head = ["variant"] + [f"{s} exact" for s in sets] + (["mean CER"] if mode == "latex" else []) + \
               ["changed", "ms/read", "CPU ms/read", "CPU mJ/read", "+GPU W", "+system W", "+system mJ/read", "rounds +W"]
        out = []
        for name, acc, changed, ms, cpu_ms, cpu_mj, gpu, sysw, sys_mj, per in rows:
            cer = statistics.mean(v[2] for k, v in acc.items()) if mode == "latex" else None
            out.append([name] + [f"{v[0]}/{v[1]}" for v in acc.values()] + ([f"{cer:.3f}"] if cer is not None else []) +
                       [str(changed), f"{ms:.1f}", f"{cpu_ms:.1f}", f"{cpu_mj:.1f}", f"{gpu:+.2f}", f"{sysw:+.1f}", f"{sys_mj:.0f}", str(per)])
        if md:
            print("| " + " | ".join(head) + " |")
            print("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
            for o in out:
                print("| " + " | ".join(o) + " |")
        else:
            w = [max(len(h), *(len(o[i]) for o in out)) for i, h in enumerate(head)]
            print("  ".join(h.ljust(w[i]) for i, h in enumerate(head)))
            for o in out:
                print("  ".join(x.ljust(w[i]) for i, x in enumerate(o)))


if __name__ == "__main__":
    main()
