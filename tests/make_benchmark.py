"""Benchmark sets from known datasets → tests/data/bench/<set>/ (PNG files + cases.json).

  gnhk           GNHK test pages: handwritten English words, cut out along their polygons (500 words)
  mathwriting    MathWriting excerpt (human ink: train, valid, test splits): 300 handwritten formulas
  mw_typeset     the same 300 MathWriting labels typeset by pdflatex at 144 dpi
  im2latex       im2latex-100k test split: 1,000 typeset formulas, a fixed random sample
  zxing          ZXing blackbox qrcode-1..6: 179 photographed QR codes, each at 0/90/180/270°
  synthetic      Muly's 100 synthetic handwritten equations (runs/native), the MoE's own domain

Datasets: GNHK and MathWriting from experiments/local_ocr/data/source (already on disk);
im2latex and ZXing downloaded into tests/data (see BENCHMARK.md). Run: python3 -B tests/make_benchmark.py
"""

import json
import os
import random
import re
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "bench"
# Source datasets live in Muly's experiments (set MULY to its checkout; default ../muly next to this repo).
MULY = Path(os.environ.get("MULY", HERE.parent.parent / "muly"))
LOCAL = MULY / "experiments" / "local_ocr"
SRC = LOCAL / "data" / "source"


def save(name, cases):
    (OUT / name / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"{name}: {len(cases)} cases")


def folder(name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def gnhk(limit=500, per_page=10):
    d, cases = folder("gnhk"), []
    pages = pq.ParquetFile(SRC / "gnhk-test.parquet")
    for batch in pages.iter_batches(1, use_threads=False):
        row = batch.to_pylist()[0]
        img = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
        n = 0
        for i, a in enumerate(json.loads(row["annotations"])):
            # Same selection as handwriting_external.word_cases: handwritten, 3-12 letters.
            if a["type"] != "H" or not re.fullmatch("[A-Za-z]{3,12}", a["text"]):
                continue
            p = a["polygon"]
            xy = np.float32([[p[f"x{j}"], p[f"y{j}"]] for j in range(4)])
            sides = np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1)
            if min(sides) < 2:
                continue
            h = 48
            w = int(np.clip(h * (sides[1] + sides[3]) / (sides[0] + sides[2]), 12, 600))
            dest = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            crop = cv2.warpPerspective(img, cv2.getPerspectiveTransform(xy, dest), (w, h), borderValue=255)
            # As it would sit on screen: the photographed word with some paper around it.
            crop = cv2.copyMakeBorder(crop, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
            name = f"{len(cases):04d}.png"
            cv2.imwrite(str(d / name), crop)
            cases.append({"file": f"gnhk/{name}", "kind": "gnhk", "mode": "latex", "truth": a["text"]})
            n += 1
            if n == per_page or len(cases) == limit:
                break
        if len(cases) == limit:
            break
    save("gnhk", cases)


def mathwriting():
    d, cases = folder("mathwriting"), []
    with tarfile.open(SRC / "mathwriting-excerpt.tgz") as archive:
        for f in archive:
            split = f.name.split("/")[1] if "/" in f.name else ""
            if not f.name.endswith(".inkml") or split not in ("train", "valid", "test"):
                continue
            root = ET.fromstring(archive.extractfile(f).read())
            attrs = {a.attrib["type"]: a.text for a in root.findall("{*}annotation")}
            strokes = [np.array([list(map(float, p.split()[:2])) for p in t.text.split(",")]) for t in root.findall("{*}trace")]
            pts = np.vstack(strokes)
            size = np.ptp(pts, axis=0)
            scale = min(900 / max(1, size[0]), 96 / max(1, size[1]))
            img = np.full(tuple(np.ceil(size[::-1] * scale).astype(int) + 48), 255, np.uint8)
            for s in strokes:
                q = np.rint((s - pts.min(0)) * scale + 24).astype(np.int32)
                cv2.polylines(img, [q], False, 0, 2, cv2.LINE_AA) if len(q) > 1 else cv2.circle(img, tuple(q[0]), 1, 0, -1)
            name = f"{split}_{attrs['sampleId']}.png"
            cv2.imwrite(str(d / name), img)
            cases.append({"file": f"mathwriting/{name}", "kind": "mathwriting", "mode": "latex", "truth": attrs["normalizedLabel"]})
    save("mathwriting", cases)
    return cases


def typeset(formula, path):
    doc = (r"\documentclass[12pt,border=6pt]{standalone}\usepackage{amsmath,amssymb}"
           r"\begin{document}$\displaystyle " + formula + r"$\end{document}")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "x.tex").write_text(doc)
        r = subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", "x.tex"], cwd=tmp, capture_output=True)
        if r.returncode:
            return False
        subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pnggray", "-r144", "-dTextAlphaBits=4",
                        "-dGraphicsAlphaBits=4", f"-sOutputFile={path}", "x.pdf"], cwd=tmp, check=True, capture_output=True)
    return True


def mw_typeset(hand):
    d = folder("mw_typeset")

    def one(c):
        name = Path(c["file"]).name
        ok = typeset(c["truth"], d / name)
        return {"file": f"mw_typeset/{name}", "kind": "mw_typeset", "mode": "latex", "truth": c["truth"]} if ok else None

    with ThreadPoolExecutor(8) as pool:
        cases = [c for c in pool.map(one, hand) if c]
    save("mw_typeset", cases)


def im2latex(n=1000):
    d, cases = folder("im2latex"), []
    t = pq.read_table(HERE / "data" / "im2latex" / "test.parquet").to_pylist()
    for row in random.Random(0).sample(t, n):
        name = row["filename"]
        (d / name).write_bytes(row["image"]["bytes"])
        cases.append({"file": f"im2latex/{name}", "kind": "im2latex", "mode": "latex", "truth": row["formula"]})
    save("im2latex", cases)


def zxing():
    d, cases = folder("zxing"), []
    for sub in sorted((HERE / "data" / "zxing").glob("qrcode-*")):
        for img in sorted(sub.iterdir()):
            if img.suffix.lower() not in (".png", ".jpg", ".jpeg", ".gif"):
                continue
            truth = (img.with_suffix(".txt")).read_text(encoding="utf-8")
            pic = cv2.imread(str(img), cv2.IMREAD_COLOR)
            for deg, rot in [(0, None), (90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)]:
                name = f"{sub.name}_{img.stem}_{deg}.png"
                cv2.imwrite(str(d / name), pic if rot is None else cv2.rotate(pic, rot))
                cases.append({"file": f"zxing/{name}", "kind": "zxing", "mode": "qr", "truth": [truth], "set": sub.name, "rotation": deg})
    save("zxing", cases)


def synthetic():
    d, cases = folder("synthetic"), []
    native = json.loads((LOCAL / "runs/native/cases.json").read_text())
    for c in [c for c in native if c["category"] == "equation"]:
        img = cv2.imread(str(LOCAL / "runs/native" / c["file"]), cv2.IMREAD_GRAYSCALE)
        img = cv2.copyMakeBorder(255 - img, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
        cv2.imwrite(str(d / c["file"]), img)
        cases.append({"file": f"synthetic/{c['file']}", "kind": "synthetic", "mode": "latex", "truth": c["truth"].strip("$")})
    save("synthetic", cases)


if __name__ == "__main__":
    gnhk()
    hand = mathwriting()
    mw_typeset(hand)
    im2latex()
    zxing()
    synthetic()
