"""Build Latexify's test images in tests/fixtures (git-ignored) with a truth file, cases.json.

rendered/   equations typeset by pdflatex, rasterised by Ghostscript at Retina-like 144 dpi
paragraph/  paragraphs with inline math (pdflatex), and web-style ones with Unicode math
hand/       handwritten equations: Muly's synthetic test crops (runs/native) and MathWriting excerpt
codes/      made by make_codes.swift
"""

import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "fixtures"
# Source datasets live in Muly's experiments (set MULY to its checkout; default ../muly next to this repo).
MULY = Path(os.environ.get("MULY", HERE.parent.parent / "muly"))
LOCAL = MULY / "experiments" / "local_ocr"

EQUATIONS = [
    r"E = mc^2",
    r"a^2 + b^2 = c^2",
    r"f(x) = 3x + 2",
    r"e^{i\pi} + 1 = 0",
    r"\alpha + \beta \leq \gamma",
    r"x_1 + x_2 = 5",
    r"\sin^2\theta + \cos^2\theta = 1",
    r"y = x^3 - 2x + 7",
    r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}",
    r"\int_0^1 x^2 \, dx = \frac{1}{3}",
    r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2}",
    r"\lim_{x \to 0} \frac{\sin x}{x} = 1",
    # Printed linear equations the MoE's grammar covers: they measure whether its second opinion
    # wrongly overrides correct printed reads.
    r"x + 2 = 5",
    r"3y - 4 = 11",
    r"2x^2 + 3 = 21",
]

PARAGRAPHS = [
    r"Let $x$ be a real number with $x^2 = 4$. Then $x = 2$ or $x = -2$, and no other value works.",
    r"The energy of a photon is $E = h\nu$, where $h$ is Planck's constant and $\nu$ is the frequency. For a free particle, $E^2 = p^2c^2 + m^2c^4$.",
    r"If $a + b = 10$ and $a - b = 2$, then $a = 6$ and $b = 4$. The mean is $\mu = 5$ and the variance $\sigma^2$ is small.",
    r"A function $f(x) = x^3$ is odd because $f(-x) = -f(x)$ for every $x$, while $g(x) = x^2$ is even.",
]

# Web pages usually show math as Unicode text in the body font.
WEB = [
    ("The area of a circle is A = πr², and its circumference is C = 2πr.",
     r"The area of a circle is $A = \pi r^{2}$, and its circumference is $C = 2\pi r$."),
    ("Solve 3x + 5 = 20 to get x = 5, then check that 3·5 + 5 = 20.",
     r"Solve $3x + 5 = 20$ to get $x = 5$, then check that $3\cdot 5 + 5 = 20$."),
]


def latex_png(body, path, width="12cm", display=False):
    doc = (r"\documentclass[12pt,border=6pt,varwidth=" + width + r"]{standalone}"
           r"\usepackage{amsmath}\begin{document}" + (r"$\displaystyle " + body + "$" if display else body) +
           r"\end{document}")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "x.tex").write_text(doc)
        subprocess.run(["pdflatex", "-interaction=batchmode", "x.tex"], cwd=tmp, check=True, capture_output=True)
        subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pnggray", "-r144",
                        "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={path}", "x.pdf"],
                       cwd=tmp, check=True, capture_output=True)


def web_png(text, path):
    # Body text as a browser draws it: Helvetica 16 px at 2x.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(9, 0.6), dpi=144)
    fig.text(0.01, 0.5, text, fontsize=12, family="Helvetica", va="center", usetex=False, math_fontfamily="dejavusans")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    cases = []
    for sub in ["rendered", "paragraph", "hand"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    for i, eq in enumerate(EQUATIONS):
        p = OUT / "rendered" / f"eq{i:02d}.png"
        latex_png(eq, p, display=True)
        cases.append({"file": str(p.relative_to(OUT)), "kind": "rendered", "truth": eq})
    for i, par in enumerate(PARAGRAPHS):
        p = OUT / "paragraph" / f"tex{i}.png"
        latex_png(par, p)
        cases.append({"file": str(p.relative_to(OUT)), "kind": "paragraph", "truth": par})
    for i, (shown, truth) in enumerate(WEB):
        p = OUT / "paragraph" / f"web{i}.png"
        web_png(shown.replace("$", r"\$"), p)
        cases.append({"file": str(p.relative_to(OUT)), "kind": "paragraph-web", "truth": truth})

    # Muly's synthetic handwritten equations: bright ink on black → pen on paper, with a margin.
    native = json.loads((LOCAL / "runs/native/cases.json").read_text())
    for c in [c for c in native if c["category"] == "equation"][:40]:
        img = cv2.imread(str(LOCAL / "runs/native" / c["file"]), cv2.IMREAD_GRAYSCALE)
        img = cv2.copyMakeBorder(255 - img, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
        p = OUT / "hand" / f"syn{c['file']}"
        cv2.imwrite(str(p), img)
        cases.append({"file": str(p.relative_to(OUT)), "kind": "hand-synthetic", "truth": c["truth"].strip("$")})

    # Real handwritten, complex math (MathWriting test excerpt), drawn as in handwriting_external.py.
    n = 0
    with tarfile.open(LOCAL / "data/source/mathwriting-excerpt.tgz") as archive:
        for f in archive:
            if n >= 20 or not f.name.endswith(".inkml") or "/test/" not in f.name:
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
            p = OUT / "hand" / f"mw{n:02d}.png"
            cv2.imwrite(str(p), img)
            cases.append({"file": str(p.relative_to(OUT)), "kind": "hand-mathwriting", "truth": attrs["normalizedLabel"]})
            n += 1
    (OUT / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"{len(cases)} cases in {OUT}")


if __name__ == "__main__":
    sys.exit(main())
