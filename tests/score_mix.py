"""Accuracy of every pipeline design and quantized MoE on one fixed image mix (no power).

LaTeX mix: the first 100 synthetic, 150 GNHK, 150 im2latex, 100 mw_typeset and 100 MathWriting
images of tests/data/bench (as tests/lxvariants.m uses). QR: all 716 ZXing images.
Each variant is build/lxcli under LX_* switches (see LXOptions) or with another MoE directory.
Runs in parallel: one lxcli process per (variant, 50-image chunk), as many at once as there are cores.
Usage: python3 -B tests/score_mix.py <quantized-moe-root> [extra-moe-dir ...] [--md]
  <quantized-moe-root>: output of tests/quantize_moe.py (one directory per variant).
"""

import json
import os
import re
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from score_benchmark import distance, norm  # noqa: E402

BENCH = HERE / "data" / "bench"
MIX = {"synthetic": 100, "gnhk": 150, "im2latex": 150, "mw_typeset": 100, "mathwriting": 100}
MODELS = str(ROOT / "Models" / "moe-ternary")

DESIGN = [
    ("baseline (current app)", {}),
    ("no MoE (Vision only)", {"LX_NO_MOE": "1"}),
    ("no second opinion", {"LX_SECOND_OPINION": "0"}),
    ("no script re-reads", {"LX_SCRIPT_READS": "0"}),
    ("upscale to 200 px", {"LX_UPSCALE": "200"}),
    ("upscale to 300 px", {"LX_UPSCALE": "300"}),
    ("upscale to 400 px (old default)", {"LX_UPSCALE": "400"}),
    ("upscale to 600 px", {"LX_UPSCALE": "600"}),
    ("Vision fast level", {"LX_FAST": "1"}),
    ("Vision on Neural Engine", {"LX_VISION_DEVICE": "ane"}),
    ("Vision on GPU", {"LX_VISION_DEVICE": "gpu"}),
    ("Vision on CPU", {"LX_VISION_DEVICE": "cpu"}),
    ("MoE on CPU", {"LX_MOE_UNITS": "cpu"}),
    ("MoE on CPU+Neural Engine", {"LX_MOE_UNITS": "cpune"}),
    ("MoE on CPU+GPU", {"LX_MOE_UNITS": "cpugpu"}),
]
QUANT = []  # extra quantized builds under <quantized-moe-root>, if any (tests/quantize_moe.py makes them)
QR = [
    ("baseline (current app)", {}),
    ("no retry variants", {"LX_CODE_RETRIES": "0"}),
    ("upscale to 300 px", {"LX_CODE_UPSCALE": "300"}),
    ("upscale to 400 px (old default)", {"LX_CODE_UPSCALE": "400"}),
]
# Quantized MoE builds are also scored with the old 400 px upscaling, for comparison.
QUANT_UPSCALED = {"LX_UPSCALE": "400"}


def cases(sets):
    out = []
    for s, n in sets.items():
        out += json.loads((BENCH / s / "cases.json").read_text())[:n]
    return out


def run(mode, models, env, files):
    e = dict(os.environ, **env)
    args = [str(ROOT / "build" / "lxcli"), mode] + ([models] if mode == "latex" else []) + [str(BENCH / f) for f in files]
    lines = subprocess.run(args, env=e, capture_output=True, text=True, check=True).stdout.splitlines()
    out = {}
    for line in lines:
        r = json.loads(line)
        key = str(Path(r["file"]).relative_to(BENCH))
        out[key] = r.get("latex", r.get("codes"))
    return out


def score_latex(out, cs):
    by = {}
    for c in cs:
        s = c["file"].split("/")[0]
        o = out.get(c["file"], "")
        if s == "gnhk":
            t, o = c["truth"].lower(), re.sub(r"[^a-z]", "", o.lower())
        else:
            t, o = norm(c["truth"]), norm(o)
        b = by.setdefault(s, [0, 0, []])
        b[0] += t == o
        b[1] += 1
        b[2].append(min(1, distance(t, o) / max(1, len(t))))
    return by


def table(head, rows, md):
    if md:
        print("| " + " | ".join(head) + " |")
        print("|---" + "|---:" * (len(head) - 1) + "|")
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        w = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(head)]
        print("  ".join(h.ljust(w[i]) for i, h in enumerate(head)))
        for r in rows:
            print("  ".join(x.ljust(w[i]) for i, x in enumerate(r)))


def main():
    qroot = Path(sys.argv[1])
    md = "--md" in sys.argv
    latex_cases = cases(MIX)
    files = [c["file"] for c in latex_cases]
    extra = [Path(a) for a in sys.argv[2:] if not a.startswith("--")]  # more MoE dirs, e.g. Models/moe-ternary
    quant = [(q, str(qroot / q)) for q in QUANT] + [(p.name, str(p)) for p in extra]
    jobs = [(name, MODELS, env) for name, env in DESIGN] + [(f"MoE {q}", d, {}) for q, d in quant] + \
           [(f"MoE {q}, upscaled 400 px", d, QUANT_UPSCALED) for q, d in quant]
    qr_cases = cases({"zxing": 716})
    qr_files = [c["file"] for c in qr_cases]
    # Every (variant, chunk of 50 images) is its own lxcli process, one per core at a time.
    def chunks(fs):
        return [fs[i:i + 50] for i in range(0, len(fs), 50)]
    tasks = [("latex", j[1], j[2], k, part) for k, j in enumerate(jobs) for part in chunks(files)] + \
            [("qr", None, q[1], len(jobs) + k, part) for k, q in enumerate(QR) for part in chunks(qr_files)]
    merged = [{} for _ in range(len(jobs) + len(QR))]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for t, out in zip(tasks, pool.map(lambda t: run(t[0], t[1], t[2], t[4]), tasks)):
            merged[t[3]].update(out)
    outs, qr_outs = merged[:len(jobs)], merged[len(jobs):]
    base = outs[0]
    sets = list(MIX)
    head = ["variant"] + [f"{s} exact" for s in sets] + ["all exact", "mean CER", "changed vs baseline"]
    rows, results = [], {}
    for (name, _, _), out in zip(jobs, outs):
        by = score_latex(out, latex_cases)
        exact = sum(by[s][0] for s in sets)
        cer = statistics.mean(x for s in sets for x in by[s][2])
        changed = sum(out.get(f) != base.get(f) for f in files)
        results[name] = {"bySet": {s: [by[s][0], by[s][1], statistics.mean(by[s][2])] for s in sets}, "exact": exact, "meanCER": cer,
                         "changed": changed, "outputs": out}
        rows.append([name] + [f"{by[s][0]}/{by[s][1]}" for s in sets] + [f"{exact}/{len(files)}", f"{cer:.3f}", str(changed)])
    print(f"LaTeX mix ({len(files)} images)\n")
    table(head, rows, md)
    print(f"\nQR: ZXing blackbox qrcode-1..6, {len(qr_cases)} images (179 × 4 rotations)\n")
    qrows = []
    for (name, _), out in zip(QR, qr_outs):
        ok = sum([x.strip() for x in out.get(c["file"]) or []] == [t.strip() for t in c["truth"]] for c in qr_cases)
        results["qr " + name] = {"exact": ok}
        qrows.append([name, f"{ok}/{len(qr_cases)}"])
    table(["variant", "exact payload"], qrows, md)
    (ROOT / "build" / "mix_scores.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
