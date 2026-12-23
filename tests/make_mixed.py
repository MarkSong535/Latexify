"""Pages that mix text, math and codes, for the ⌘⌥⇧2 mode. Run after make_fixtures.py and make_codes.swift."""

import json
from pathlib import Path

import cv2
import numpy as np

FIX = Path(__file__).resolve().parent / "fixtures"


def gray(name):
    return cv2.imread(str(FIX / name), cv2.IMREAD_GRAYSCALE)


def stack(parts, vertical, gap=30):
    size = max(p.shape[1 if vertical else 0] for p in parts)
    out = []
    for p in parts:
        pad = size - p.shape[1 if vertical else 0]
        p = cv2.copyMakeBorder(p, 0, 0 if vertical else pad, 0, pad if vertical else 0, cv2.BORDER_CONSTANT, value=255)
        out += [p, np.full((gap, size) if vertical else (size, gap), 255, np.uint8)]
    return (np.vstack if vertical else np.hstack)(out[:-1])


cases = json.loads((FIX / "cases.json").read_text())
truth = {c["file"]: c["truth"] for c in cases}
url = "https://example.com/latexify?q=e%5E%7Bi%5Cpi%7D"
mixed = [
    ("mixed/paragraph_then_qr.png", stack([gray("paragraph/tex0.png"), gray("codes/qr_large.png")], True),
     truth["paragraph/tex0.png"] + r" \url{" + url + "}", [url]),
    # The code shares the equation's row band but is a block of its own, after it.
    ("mixed/equation_beside_qr.png", stack([gray("rendered/eq00.png"), gray("codes/qr_small.png")], False),
     r"\[ " + truth["rendered/eq00.png"] + r" \] WIFI:S:Lab;T:WPA;P:correct-horse;;", ["WIFI:S:Lab;T:WPA;P:correct-horse;;"]),
    ("mixed/qr_between_text.png", stack([gray("paragraph/web1.png"), gray("codes/code128.png"), gray("paragraph/tex2.png")], True),
     truth["paragraph/web1.png"] + " LTX-2026-0042 " + truth["paragraph/tex2.png"], ["LTX-2026-0042"]),
]
(FIX / "mixed").mkdir(exist_ok=True)
out = []
for name, img, t, codes in mixed:
    cv2.imwrite(str(FIX / name), img)
    out.append({"file": name, "kind": "mixed", "truth": t, "codes": codes})
(FIX / "mixed" / "mixed.json").write_text(json.dumps(out, indent=1))
print(f"{len(out)} mixed cases")
