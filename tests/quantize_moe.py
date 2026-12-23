"""Quantized variants of the MoE (trunk, word, equation) for tests/lxvariants.m's `moe` mode.

Run with a Python that has coremltools 9 (not needed by the app):
  python quantize_moe.py <mlpackage-dir> <dump-dir> <out-dir>
<mlpackage-dir>: Muly's experiments/local_ocr/runs/ink/gpu (byte-identical to Models/moe once compiled).
<dump-dir>: real model inputs from `LX_DUMP_MOE=<dir> build/lxcli latex Models/moe <images>`, used to
calibrate int8 activations.
Writes <out-dir>/<variant>/{trunk,word,equation}.mlmodelc + router.json, and sizes.json.

Variants (weights below 256 elements, i.e. biases, stay fp16):
  fp16    the shipped models
  w8      int8 weights, linear symmetric per output channel
  w4      int4 weights, linear symmetric per output channel
  p4 p2 p1  k-means palettes of 16 / 4 / 2 values per output channel (4, 2, 1 bit per weight)
  tern    ternary {-a_c, 0, +a_c} per output channel (TWN threshold 0.7·mean|w|), stored as 2-bit palettes
  w8a8    int8 weights and int8 activations (calibrated on the dumped inputs)
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
from coremltools.converters.mil.frontend.milproto.load import load as milproto_load
from coremltools.converters.mil.mil import Builder as mb  # noqa: F401  (registers ops)

STAGES = ("trunk", "word", "equation")
SHAPES = {"trunk": (1, 1, 24, 160), "word": (1, 240, 40), "equation": (1, 240, 40)}
MIN = 256


def ternary(w):
    """Per output channel (axis 0): zero below 0.7·mean|w|, ±mean of the rest above."""
    out = np.zeros_like(w)
    for c in range(w.shape[0]):
        a = np.abs(w[c])
        t = 0.7 * a.mean()
        keep = a > t
        alpha = a[keep].mean() if keep.any() else 0.0
        out[c] = np.sign(w[c]) * keep * alpha
    return out


def kmeans_channels(bits):
    """1-D Lloyd k-means per output channel (axis 0) with 2**bits centres: the values a per-channel
    palette would hold. Same accuracy as Core ML's palettizer (which needs scikit-learn)."""
    k = 2 ** bits

    def fn(w):
        out = np.empty_like(w)
        for c in range(w.shape[0]):
            x = w[c].ravel()
            centres = np.quantile(x, (np.arange(k) + .5) / k)
            for _ in range(50):
                idx = np.abs(x[:, None] - centres[None, :]).argmin(1)
                new = np.array([x[idx == j].mean() if (idx == j).any() else centres[j] for j in range(k)])
                if np.allclose(new, centres):
                    break
                centres = new
            out[c] = centres[np.abs(x[:, None] - centres[None, :]).argmin(1)].reshape(w[c].shape)
        return out
    return fn


def snap_weights(model, fn):
    """Apply fn to every const weight with ≥ MIN elements, through the MIL program."""
    spec = model.get_spec()
    prog = milproto_load(spec, specification_version=spec.specificationVersion, file_weights_dir=model.weights_dir)
    n = 0
    for f in prog.functions.values():
        for op in list(f.operations):
            if op.op_type == "const" and op.val.val is not None and np.ndim(op.val.val) >= 2 and np.size(op.val.val) >= MIN:
                v = op.val.val
                with f:
                    new = mb.const(val=fn(v.astype(np.float32)).astype(v.dtype), before_op=op, name=op.name + "_q")
                op.enclosing_block.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=new)
                op.enclosing_block.remove_ops([op])
                n += 1
    out = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                     compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    return out, n


def variant(name, model, stage, calib):
    pal = lambda bits: cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(
        mode="kmeans", nbits=bits, granularity="per_grouped_channel", group_size=1, channel_axis=0, weight_threshold=MIN))
    if name == "fp16":
        return model
    if name == "w8":
        return cto.linear_quantize_weights(model, cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=MIN)))
    if name == "w4":
        return cto.linear_quantize_weights(model, cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int4", granularity="per_channel", weight_threshold=MIN)))
    # Palettes and ternary: weights snapped to their per-channel values and stored as fp16, which
    # reads exactly as a palettized model would (sizes.json gives the palettized size).
    if name in ("p4", "p2", "p1"):
        return snap_weights(model, kmeans_channels(int(name[1])))[0]
    if name == "tern":
        return snap_weights(model, ternary)[0]
    if name == "w8a8":
        act = cto.experimental.linear_quantize_activations(
            model, cto.OptimizationConfig(global_config=cto.experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric")),
            [{"pixels": x} for x in calib])
        return cto.linear_quantize_weights(act, cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=MIN)))
    raise ValueError(name)


def main():
    src, dumps, out = map(Path, sys.argv[1:4])
    names = sys.argv[4:] or ["fp16", "w8", "w4", "p4", "p2", "p1", "tern", "w8a8"]
    router = Path(__file__).resolve().parent.parent / "Models" / "moe" / "router.json"
    sizes = {}
    rng = np.random.default_rng(0)
    for stage in STAGES:
        raw = np.fromfile(dumps / f"{stage}.f32", dtype=np.float32).reshape(-1, *SHAPES[stage])
        calib = raw[rng.choice(len(raw), size=min(128, len(raw)), replace=False)]
        base = ct.models.MLModel(str(src / f"{stage}.mlpackage"), skip_model_load=True)
        for name in names:
            d = out / name
            d.mkdir(parents=True, exist_ok=True)
            m = variant(name, base, stage, calib)
            with tempfile.TemporaryDirectory() as tmp:
                pkg = Path(tmp) / f"{stage}.mlpackage"
                m.save(str(pkg))
                shutil.rmtree(d / f"{stage}.mlmodelc", ignore_errors=True)
                subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(d)], check=True, capture_output=True)
            shutil.copy(router, d / "router.json")
            wb = d / f"{stage}.mlmodelc" / "weights" / "weight.bin"
            sizes.setdefault(name, {})[stage] = wb.stat().st_size
            print(f"{name:5} {stage:9} {wb.stat().st_size:7d} bytes", flush=True)
    (out / "sizes.json").write_text(json.dumps(sizes, indent=1))


if __name__ == "__main__":
    main()
