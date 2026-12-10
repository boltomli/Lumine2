"""Load the branch's int4 artifact into mlx-vlm's Qwen3.5 implementation.

Why this file exists
--------------------
mlx-vlm's loader calls ``nn.quantize(model, ...)``, which converts every
``Linear``/``Embedding`` by *quantizing that module's dense weight*.  On a
checkpoint that is already int4 that is pure waste: it materialises a full
dense copy of the 9.65 B-parameter model (19.3 GiB in bfloat16, 38.6 GiB in
float32) on the way to throwing it away and loading the packed tensors the
checkpoint already had.  On a 16 GB Mac that peak is fatal.

This loader inverts the order.  The packed ``weight``/``scales``/``biases``
triples are read from the checkpoint and placed directly into freshly built
``QuantizedLinear``/``QuantizedEmbedding`` modules, so the dense copy is never
allocated -- MLX keeps the freshly constructed model's weights as lazy arrays
and they are simply dropped when the quantized modules replace them.

Everything else -- config handling, key sanitising, the dense (non-quantizable)
tensors, strict weight checking -- is mlx-vlm's own code.

The artifact this consumes is the one ``sash.quant_int4 convert`` produces:
affine group-64 int4, LSB-first packed uint32, bfloat16 scales/biases, which is
bit-compatible with ``mlx.core.quantize(..., group_size=64, bits=4)``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map_with_path

from mlx_vlm.utils import (
    get_model_and_args,
    load_config,
    sanitize_weights,
)


def _quant_linear(packed, scales, biases, src, group_size, bits, mode):
    """A QuantizedLinear holding the checkpoint's packed tensors verbatim.

    Built with a 64x64 placeholder so MLX's own constructor runs, then the
    parameters are replaced: ``__init__`` would otherwise allocate and quantize
    a dense copy of the real matrix.
    """
    out_dims, packed_cols = packed.shape
    q = nn.QuantizedLinear(64, 64, False, group_size, bits, mode)
    q.weight = packed
    q.scales = scales
    q.biases = biases
    if src is not None and "bias" in src:
        q.bias = src.bias
    q.freeze()
    return q


def _quant_embedding(packed, scales, biases, src, group_size, bits, mode):
    """A QuantizedEmbedding holding the checkpoint's packed tensors verbatim.

    This is what keeps ``embed_tokens`` at 546 MiB instead of 1940 MiB: the
    checkpoint stores it int4, and mlx-vlm's qwen3_5 would otherwise expect a
    dense ``nn.Embedding`` and fail on the shape.
    """
    out_dims, packed_cols = packed.shape
    in_dims = packed_cols * (32 // bits)
    e = nn.QuantizedEmbedding(64, 64, group_size, bits, mode)
    e.weight = packed
    e.scales = scales
    e.biases = biases
    e.num_embeddings = out_dims
    e.dims = in_dims
    e.freeze()
    return e


def quantize_from_checkpoint(model, weights, group_size=64, bits=4, mode="affine"):
    """Replace the model's quantized-able modules with versions built from
    the checkpoint's packed tensors, without ever materialising dense weights.
    """
    replaced = {"linear": 0, "embedding": 0, "skipped": 0}

    def _maybe(path, m):
        if f"{path}.scales" not in weights:
            if hasattr(m, "to_quantized"):
                replaced["skipped"] += 1
            return m
        if not hasattr(m, "to_quantized"):
            return m
        packed = weights[f"{path}.weight"]
        scales = weights[f"{path}.scales"]
        biases = weights.get(f"{path}.biases")
        if isinstance(m, nn.Embedding):
            replaced["embedding"] += 1
            return _quant_embedding(packed, scales, biases, m, group_size, bits, mode)
        replaced["linear"] += 1
        return _quant_linear(packed, scales, biases, m, group_size, bits, mode)

    leaves = model.leaf_modules()
    leaves = tree_map_with_path(_maybe, leaves, is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return replaced


def load_int4_model(model_path, verbose=True):
    """Load an int4 artifact into mlx-vlm's model class. Returns (model, config)."""
    model_path = Path(model_path)
    t0 = time.perf_counter()

    config = load_config(model_path)
    model_class, _ = get_model_and_args(config=config, model_path=model_path)

    # Same config massaging mlx-vlm's load_model does.
    config.setdefault("text_config", config.pop("llm_config", {}))
    config.setdefault("vision_config", {})
    config.setdefault("audio_config", {})

    quantization = config.get("quantization") or config.get("quantization_config")
    if quantization is None:
        raise ValueError(f"{model_path} has no quantization config: not an int4 artifact")
    group_size = quantization.get("group_size", 64)
    bits = quantization.get("bits", 4)
    mode = quantization.get("mode", "affine")

    model_config = model_class.ModelConfig.from_dict(config)
    model = model_class.Model(model_config)
    if verbose:
        print(f"[{time.perf_counter()-t0:6.1f}s] model built (dense weights still lazy)", flush=True)

    index_file = model_path / "model.safetensors.index.json"
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text())["weight_map"]
        weight_files = sorted({str(model_path / s) for s in weight_map.values()})
    else:
        weight_files = sorted(str(p) for p in model_path.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No safetensors in {model_path}")

    weights = {}
    for f in weight_files:
        weights.update(mx.load(f))
    if verbose:
        print(f"[{time.perf_counter()-t0:6.1f}s] {len(weight_files)} shards read, "
              f"{len(weights)} tensors", flush=True)

    weights = sanitize_weights(model, weights)
    for attr, sub in (("VisionModel", "vision_config"), ("LanguageModel", "text_config")):
        cls = getattr(model_class, attr, None)
        if cls is not None and hasattr(cls, "sanitize"):
            weights = sanitize_weights(cls, weights, getattr(model_config, sub, None))
    if verbose:
        print(f"[{time.perf_counter()-t0:6.1f}s] weights sanitized: {len(weights)} tensors", flush=True)

    replaced = quantize_from_checkpoint(model, weights, group_size, bits, mode)
    if verbose:
        print(f"[{time.perf_counter()-t0:6.1f}s] quantized modules built from checkpoint: "
              f"{replaced['linear']} linear, {replaced['embedding']} embedding "
              f"({replaced['skipped']} left dense)", flush=True)

    model.load_weights(list(weights.items()), strict=True)
    if verbose:
        print(f"[{time.perf_counter()-t0:6.1f}s] weights installed", flush=True)

    mx.eval(model.parameters())
    if verbose:
        print(f"[{time.perf_counter()-t0:6.1f}s] model evaluated "
              f"(active {mx.get_active_memory()/2**30:.2f} GiB, "
              f"peak {mx.get_peak_memory()/2**30:.2f} GiB, "
              f"cache {mx.get_cache_memory()/2**30:.2f} GiB)", flush=True)
    return model, config


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    path = argv[0] if argv else "../models/Lumine2-int4"
    model, _ = load_int4_model(path)
    from mlx.utils import tree_flatten
    n = len(tree_flatten(model.parameters()))
    print(f"loaded {path}: {n} parameter tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
