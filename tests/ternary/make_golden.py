"""Reference logits for tests/ci: the PyTorch ternary model (build/ternary.pt) on
tests/ci/golden/ternary_inputs.f32 (8 trunk inputs, 1×24×160 float32 each, dumped with
LX_DUMP_MOE from tests/ci/fixtures/hand/syn200–207.png).
Writes tests/ci/golden/ternary_logits.f32: per input, word logits (38×40) then equation logits (19×40).
Run with cwd = Muly's experiments/local_ocr: python3 <repo>/tests/ternary/make_golden.py <repo>"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ternary import MixtureReader, features, ternarize  # noqa: E402


def main():
    repo = Path(sys.argv[1])
    r = MixtureReader()
    nets = [ternarize(m.float().eval()) for m in (r.trunk, r.word, r.equation)]
    state = torch.load(repo / "build" / "ternary.pt", weights_only=True)
    for net, key in zip(nets, ("trunk", "word", "equation")):
        net.load_state_dict(state[key])
        net.eval()
    x = np.fromfile(repo / "tests/ci/golden/ternary_inputs.f32", dtype=np.float32).reshape(-1, 1, 24, 160)
    with torch.no_grad():
        f = features(nets[0], torch.from_numpy(x))
        out = torch.cat([nets[1](f).flatten(1), nets[2](f).flatten(1)], 1).numpy().astype("<f4")
    out.tofile(repo / "tests/ci/golden/ternary_logits.f32")
    print(out.shape)


if __name__ == "__main__":
    main()
