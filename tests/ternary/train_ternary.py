"""Ternary-aware fine-tuning of Muly's MoE (trunk + word head + equation head), BitNet b1.58 style.

Every convolution's weights are used as {-1, 0, +1} · a_c in the forward pass (a_c = mean |w| of
output channel c, "absmean"); the full-precision latent weights get gradients through the
straight-through estimator. Activations stay float (add/subtract-only on the CPU, see ternary.c).
Starts from the shipped fp weights (BatchNorm already folded) and trains all three nets jointly:
  - CTC on Muly's handwritten word crops (word head) and generated equations (equation head),
  - plus MSE between the ternary trunk's features and the original trunk's, so the router, which
    reads pooled trunk features, keeps working unchanged.
Writes <out>/ternary.bin (2 bits per weight; layout in Sources/ternary.c), <out>/ternary.pt and <out>/report.json.

Needs Muly's experiments/local_ocr (set MULY; default ../../muly next to this repo) and PyTorch.
Usage: python3 tests/ternary/train_ternary.py <out-dir> [epochs]
"""

import json
import os
import struct
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
MULY = Path(os.environ.get("MULY", HERE.parent.parent.parent / "muly"))
sys.path.insert(0, str(MULY / "experiments" / "local_ocr"))

import cv2  # noqa: E402
from corpus import ROOT  # noqa: E402
from handwriting_external import distance  # noqa: E402
from ink_math import SYMBOLS  # noqa: E402
from ink_reader import decode_path  # noqa: E402
from moe_gate import pooled  # noqa: E402
from moe_reader import MixtureReader  # noqa: E402
from sequence import ABC, line_tensor  # noqa: E402
from train_ink import elastic  # noqa: E402
from train_ink_math import equations  # noqa: E402


class Ternary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        dims = tuple(range(1, w.dim()))
        a = w.abs().mean(dims, keepdim=True).clamp_min(1e-8)
        return (w / a).round().clamp(-1, 1) * a

    @staticmethod
    def backward(ctx, g):
        return g  # straight-through


class TConv(nn.Module):
    """A conv whose forward uses ternary weights; wraps an existing Conv1d/Conv2d."""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x):
        w = Ternary.apply(self.conv.weight)
        if isinstance(self.conv, nn.Conv2d):
            return F.conv2d(x, w, self.conv.bias, self.conv.stride, self.conv.padding)
        return F.conv1d(x, w, self.conv.bias, self.conv.stride, self.conv.padding)


def ternarize(net):
    net = deepcopy(net)
    for i, m in enumerate(net):
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            net[i] = TConv(m)
    return net


def features(trunk, x):
    return trunk(x).flatten(1, 2)


def equation_crops(split, n):
    rng = np.random.default_rng(112 + split)
    x, labels = [], []
    for ink, s in equations(split, n):
        crop = np.rint(line_tensor(ink) * 255).astype(np.uint8)
        x.append(crop)
        labels.append(s)
    return np.stack(x), labels


def targets(labels, alphabet):
    t = torch.zeros((len(labels), max(map(len, labels))), dtype=torch.long)
    for i, s in enumerate(labels):
        t[i, : len(s)] = torch.tensor([alphabet.index(c) + 1 for c in s])
    return t


@torch.no_grad()
def evaluate(trunk, head, x, refs, alphabet):
    texts = []
    for b in torch.from_numpy(x).split(256):
        logits = head(features(trunk, b[:, None].float() / 255))
        texts += [decode_path(r, alphabet) for r in logits.argmax(1).tolist()]
    exact = sum(a == b for a, b in zip(texts, refs))
    cer = sum(distance(a, b) for a, b in zip(texts, refs)) / sum(map(len, refs))
    return {"exact": exact, "n": len(refs), "cer": round(cer, 4)}


@torch.no_grad()
def route_agreement(fp_trunk, t_trunk, gate, avg, scale, x):
    agree = 0
    for b in torch.from_numpy(x).split(256):
        b = b[:, None].float() / 255
        a = gate((pooled(features(fp_trunk, b)) - avg) / scale) > 0
        c = gate((pooled(features(t_trunk, b)) - avg) / scale) > 0
        agree += (a == c).sum().item()
    return agree / len(x)


def export(path, nets):
    """ternary.bin version 1 (pack.py turns it into version 2): 'TERN' u32 version=1, u32 layers; per layer: u32 kind (2=conv2d, 1=conv1d),
    u32 out, in, kh, kw, pad; f32 alpha[out]; f32 bias[out]; i8 w[out*in*kh*kw] in {-1,0,1}."""
    layers = []
    for net in nets:
        for m in net:
            if isinstance(m, TConv):
                c = m.conv
                w = c.weight.detach().float()
                dims = tuple(range(1, w.dim()))
                a = w.abs().mean(dims, keepdim=True).clamp_min(1e-8)
                q = (w / a).round().clamp(-1, 1).to(torch.int8)
                kind = 2 if isinstance(c, nn.Conv2d) else 1
                kh, kw = (c.kernel_size if kind == 2 else (1, c.kernel_size[0]))
                pad = c.padding[0]
                layers.append((kind, c.out_channels, c.in_channels, kh, kw, pad, a.flatten().numpy(), c.bias.detach().float().numpy(), q.numpy()))
    with open(path, "wb") as f:
        f.write(b"TERN" + struct.pack("<II", 1, len(layers)))
        for kind, o, i, kh, kw, pad, a, b, q in layers:
            f.write(struct.pack("<6I", kind, o, i, kh, kw, pad))
            f.write(a.astype("<f4").tobytes() + b.astype("<f4").tobytes() + q.astype(np.int8).tobytes())
    return [dict(kind=l[0], out=l[1], inp=l[2], k=(l[3], l[4]), zeros=float((l[8] == 0).mean())) for l in layers]


def main():
    out = Path(sys.argv[1])
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(os.cpu_count())
    cv2.setNumThreads(1)

    r = MixtureReader()
    fp_trunk, fp_word, fp_eq = r.trunk.float().eval(), r.word.float().eval(), r.equation.float().eval()
    for m in (fp_trunk, fp_word, fp_eq):
        for p in m.parameters():
            p.requires_grad_(False)
    gate, avg, scale = r.gate.float().eval(), r.avg.float(), r.scale.float()

    shards = [np.load(ROOT / f"words-{i}.npz") for i in (0, 1)]
    wx, words, val = [np.concatenate([s[k] for s in shards]) for k in ("x", "words", "valid")]
    wtrain, wvalid, wtl, wvl = wx[~val], wx[val], list(words[~val]), list(words[val])
    etrain, etl = equation_crops(0, 7500)
    evalid, evl = equation_crops(1, 600)
    print(f"words {len(wtrain)}/{len(wvalid)}  equations {len(etrain)}/{len(evalid)}", flush=True)

    report = {"fp": {"word": evaluate(fp_trunk, fp_word, wvalid, wvl, ABC), "equation": evaluate(fp_trunk, fp_eq, evalid, evl, SYMBOLS)}}
    trunk, word, eq = ternarize(fp_trunk), ternarize(fp_word), ternarize(fp_eq)
    report["post-training ternary"] = {"word": evaluate(trunk, word, wvalid, wvl, ABC), "equation": evaluate(trunk, eq, evalid, evl, SYMBOLS),
                                       "route": route_agreement(fp_trunk, trunk, gate, avg, scale, np.concatenate([wvalid, evalid]))}
    print(json.dumps(report), flush=True)

    params = [p for m in (trunk, word, eq) for p in m.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0)
    steps = epochs * ((len(wtrain) + len(etrain)) // 128 + 2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    wt, et = targets(wtl, ABC), targets(etl, SYMBOLS)
    rng = np.random.default_rng(148)
    best = None
    for epoch in range(epochs):
        for m in (trunk, word, eq):
            m.train()
        order = [("w", i) for i in torch.randperm(len(wtrain)).split(128)] + [("e", i) for i in torch.randperm(len(etrain)).split(128)]
        rng.shuffle(order)
        for kind, ids in order:
            src = wtrain if kind == "w" else etrain
            imgs = src[ids.numpy()]
            if rng.random() < 0.5:
                imgs = np.stack([elastic(im, rng) for im in imgs])
            x = torch.from_numpy(imgs)[:, None].float() / 255
            f = features(trunk, x)
            with torch.no_grad():
                ref = features(fp_trunk, x)
            head, y = (word, wt[ids]) if kind == "w" else (eq, et[ids])
            p = head(f).permute(2, 0, 1).log_softmax(-1)
            ctc = F.ctc_loss(p, y, torch.full((len(y),), len(p)), (y > 0).sum(1), zero_infinity=True)
            distill = F.mse_loss(f, ref) / ref.pow(2).mean().clamp_min(1e-6)
            loss = ctc + 2.0 * distill
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        for m in (trunk, word, eq):
            m.eval()
        metric = {"word": evaluate(trunk, word, wvalid, wvl, ABC), "equation": evaluate(trunk, eq, evalid, evl, SYMBOLS),
                  "route": route_agreement(fp_trunk, trunk, gate, avg, scale, np.concatenate([wvalid, evalid]))}
        print(epoch + 1, json.dumps(metric), flush=True)
        key = metric["word"]["cer"] + metric["equation"]["cer"] + (1 - metric["route"])
        if best is None or key < best[0]:
            best = (key, metric, deepcopy((trunk, word, eq)))
    report["ternary QAT"] = best[1]
    report["layers"] = export(out / "ternary-v1.bin", best[2])
    # Ship 2 bits per weight (ternary.bin version 2, see pack.py and Sources/ternary.c).
    import subprocess
    subprocess.run([sys.executable, str(HERE / "pack.py"), str(out / "ternary-v1.bin"), str(out / "ternary.bin")], check=True)
    (out / "ternary-v1.bin").unlink()
    torch.save({"trunk": best[2][0].state_dict(), "word": best[2][1].state_dict(), "equation": best[2][2].state_dict()}, out / "ternary.pt")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
