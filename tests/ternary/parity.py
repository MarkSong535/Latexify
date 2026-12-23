"""Check Sources/ternary.c against the PyTorch ternary model on real inputs.
Usage (cwd: Muly's experiments/local_ocr): python3 parity.py <moe-ternary-dir> <trunk.f32> <n>
Needs build/parity (clang -O2 -I Sources tests/ternary/parity.c Sources/ternary.c -o build/parity).
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ternary import MixtureReader, features, ternarize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    d, dump, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    r = MixtureReader()
    nets = [ternarize(m.float().eval()) for m in (r.trunk, r.word, r.equation)]
    state = torch.load(d / "ternary.pt", weights_only=True)
    for net, key in zip(nets, ("trunk", "word", "equation")):
        net.load_state_dict(state[key])
        net.eval()
    x = np.fromfile(dump, dtype=np.float32)[: n * 24 * 160].reshape(n, 1, 24, 160)
    with tempfile.NamedTemporaryFile(suffix=".f32") as out:
        subprocess.run([str(ROOT / "build" / "parity"), str(d / "ternary.bin"), dump, str(n), out.name], check=True)
        c = np.fromfile(out.name, dtype=np.float32).reshape(n, -1)
    with torch.no_grad():
        f = features(nets[0], torch.from_numpy(x))
        w, e = nets[1](f), nets[2](f)
    ref = torch.cat([f.flatten(1), w.flatten(1), e.flatten(1)], 1).numpy()
    for name, a, b in (("features", 0, 9600), ("word logits", 9600, 9600 + 1520), ("equation logits", 11120, 11880)):
        diff = np.abs(c[:, a:b] - ref[:, a:b])
        scale = np.abs(ref[:, a:b]).max()
        print(f"{name:16} max |C - torch| {diff.max():.2e}  (values up to {scale:.1f})")
    same = (c[:, 9600:11120].reshape(n, 38, 40).argmax(1) == w.numpy().argmax(1)).mean()
    same_e = (c[:, 11120:].reshape(n, 19, 40).argmax(1) == e.numpy().argmax(1)).mean()
    print(f"argmax agreement: word {same:.4f}, equation {same_e:.4f}")


if __name__ == "__main__":
    main()
