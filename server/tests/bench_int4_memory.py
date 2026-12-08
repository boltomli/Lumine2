"""Does the int4 trunk actually fit, and how fast is it? Measure on the real shapes.

Run this on the target GPU. It allocates the exact tensors the shipped checkpoint
would occupy (trunk, lm_head, vision tower, FP8 KV cache for the eight
full-attention layers), reports peak VRAM, then times a decode token and a
full-frame prefill over the trunk's real GEMM list.

    python tests/bench_int4_memory.py --max-len 8192 --prefill-tokens 880 --with-lm-head --with-vision

No checkpoint download is needed: every matrix is a zero-filled allocation of the
published shape, and the timings are weight-read bound, which a zero fill does not
change. Matrices whose K is not a multiple of the int4 group (the vision tower's
`linear_fc2`, K=4304) stay BF16, exactly as `sash.quant_int4` writes them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash.kernels import int4_gemm

MIB = 2 ** 20

# ── published geometry (LumineResearch/Lumine2, revision 64536d0) ─────────────
HIDDEN, INTER, VOCAB = 4096, 12288, 248320
KV_HEADS, HEAD_DIM, ATTENTION_LAYERS, TOTAL_LAYERS = 4, 256, 8, 32
GROUP, PACK = 64, 8

# Fused matrices exactly as `engine.load_weights()` concatenates them.
GDN_LAYER = (("in_proj", 8192 + 4096 + 32 + 32, HIDDEN),
             ("out_proj", HIDDEN, HIDDEN),
             ("gateup", 2 * INTER, HIDDEN),
             ("down", HIDDEN, INTER))
ATTENTION_LAYER = (("qkv", 8192 + 1024 + 1024, HIDDEN),
                   ("o_proj", HIDDEN, HIDDEN),
                   ("gateup", 2 * INTER, HIDDEN),
                   ("down", HIDDEN, INTER))
ATTENTION_INDICES = frozenset(range(3, TOTAL_LAYERS, 4))
VISION_BLOCKS = 27
VISION_LAYER = (("qkv", 3456, 1152), ("proj", 1152, 1152), ("fc1", 4304, 1152), ("fc2", 1152, 4304))


def _weights(rows: int, cols: int, device) -> dict:
    """int4 triple when the column count divides into groups, else a BF16 matrix."""
    if cols % GROUP:
        return {"kind": "bf16", "dense": torch.zeros((rows, cols), dtype=torch.bfloat16, device=device)}
    return {"kind": "int4",
            "packed": torch.zeros((rows, cols // PACK), dtype=torch.uint32, device=device),
            "scales": torch.zeros((rows, cols // GROUP), dtype=torch.bfloat16, device=device),
            "biases": torch.zeros((rows, cols // GROUP), dtype=torch.bfloat16, device=device)}


def _nbytes(entries) -> int:
    total = 0
    for entry in entries:
        for key, value in entry["w"].items():
            if key != "kind" and isinstance(value, torch.Tensor):
                total += value.numel() * value.element_size()
    return total


def _linear(x, weight: dict):
    if weight["kind"] == "int4":
        return int4_gemm.int4w_bf16a_gemm(x, weight["packed"], weight["scales"], weight["biases"])
    return torch.matmul(x, weight["dense"].t())


def _build(layer_specs, device, copies: int = 1):
    return [[{"name": name, "k": cols, "w": _weights(rows, cols, device)}
             for name, rows, cols in layer_specs] for _ in range(copies)]


def _time(fn, iterations: int) -> float:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iterations


def _step(layers, activations):
    for layer in layers:
        for entry in layer:
            _linear(activations[entry["k"]], entry["w"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-len", type=int, default=8192, help="KV cache capacity in tokens")
    parser.add_argument("--prefill-tokens", type=int, default=880, help="visual tokens in one frame")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--with-lm-head", action="store_true", help="allocate the 248,320-row output head")
    parser.add_argument("--with-vision", action="store_true", help="allocate the 27-layer vision tower")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    free_before, total = torch.cuda.mem_get_info()
    device = "cuda"

    layers = []
    for index in range(TOTAL_LAYERS):
        spec = ATTENTION_LAYER if index in ATTENTION_INDICES else GDN_LAYER
        layers.extend(_build(spec, device))
    kv = torch.zeros(ATTENTION_LAYERS * 2 * KV_HEADS * HEAD_DIM * args.max_len,
                     dtype=torch.uint8, device=device)
    vision = _build(VISION_LAYER, device, copies=VISION_BLOCKS) if args.with_vision else []
    head = {"name": "lm_head", "k": HIDDEN, "w": _weights(VOCAB, HIDDEN, device)} if args.with_lm_head else None
    shortlist = None
    if head is not None:
        ids = torch.arange(475, device=device)
        shortlist = {"kind": "int4", **dict(zip(("packed", "scales", "biases"),
                                                int4_gemm.gather_int4_rows(
                                                    head["w"]["packed"], head["w"]["scales"],
                                                    head["w"]["biases"], ids), strict=True))}

    trunk_bytes = _nbytes([entry for layer in layers for entry in layer])
    vision_bytes = _nbytes([entry for layer in vision for entry in layer])
    head_bytes = _nbytes([head]) if head else 0
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    free_after, _ = torch.cuda.mem_get_info()

    decode_x = {HIDDEN: torch.zeros((1, HIDDEN), dtype=torch.bfloat16, device=device),
                INTER: torch.zeros((1, INTER), dtype=torch.bfloat16, device=device)}
    prefill_x = {width: torch.zeros((args.prefill_tokens, width), dtype=torch.bfloat16, device=device)
                 for width in decode_x}

    decode_ms = _time(lambda: _step(layers, decode_x), args.iterations)
    prefill_ms = _time(lambda: _step(layers, prefill_x), 1)
    head_ms = _time(lambda: _linear(decode_x[HIDDEN], head["w"]), args.iterations) if head else None
    shortlist_ms = _time(lambda: _linear(decode_x[HIDDEN], shortlist), 20) if shortlist else None
    vision_ms = None
    if vision:
        vision_x = {1152: torch.zeros((220, 1152), dtype=torch.bfloat16, device=device),
                    4304: torch.zeros((220, 4304), dtype=torch.bfloat16, device=device)}
        vision_ms = _time(lambda: _step(vision, vision_x), 1)

    report = {
        "gpu": torch.cuda.get_device_name(),
        "total_vram_mib": round(total / MIB, 1),
        "free_mib_before": round(free_before / MIB, 1),
        "free_mib_after": round(free_after / MIB, 1),
        "peak_allocated_mib": round(peak / MIB, 1),
        "resident_mib": {
            "trunk": round(trunk_bytes / MIB, 1),
            "vision": round(vision_bytes / MIB, 1),
            "lm_head": round(head_bytes / MIB, 1),
            "kv_fp8": round(kv.numel() / MIB, 1),
        },
        "fits_in_total_vram": peak < total,
        "decode_ms_per_token": round(decode_ms, 2),
        "decode_weight_gbps": round(trunk_bytes / (decode_ms / 1e3) / 1e9, 1),
        "prefill_ms": round(prefill_ms, 1),
        "prefill_weight_gbps": round(trunk_bytes / (prefill_ms / 1e3) / 1e9, 1),
        "lm_head_ms": None if head_ms is None else round(head_ms, 2),
        "shortlist_head_ms": None if shortlist_ms is None else round(shortlist_ms, 2),
        "vision_tower_ms": None if vision_ms is None else round(vision_ms, 1),
        "estimated_action_s": round((decode_ms * 24 + prefill_ms + (head_ms or 0) * 24) / 1e3, 2),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
