"""Profile a real engine prefill at 360p- and 720p-sized token counts.

Companion to bench_prefill_shapes.py: that one times the kernels in isolation, this
one drives the real int4 engine and times every stage of a composed prefill, to
separate "a kernel is slow at this shape" from "the composed prefill runs out of
memory at this shape". On a 6 GB card the answer was the latter - the prefill's
transient activations spill to host memory once the card is full - so this script
also accepts a ballast to squeeze the free VRAM (see
docs/INT4_LOW_VRAM.zh-CN.md section 4.3).

This drives the real int4 engine and times every stage, then repeats the same
prefill so a first-call Triton JIT shows up as a one-off cost.

Run: python tests/profile_prefill.py [--ballast-mib N] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL = os.environ.get("MODEL_PATH", r"C:\Users\lisong\models\Lumine2-int4")

# The 4050 720p profile from docs/INT4_LOW_VRAM.zh-CN.md.
os.environ.setdefault("MODEL_PATH", MODEL)
os.environ.setdefault("WEIGHT_QUANT", "int4")
os.environ.setdefault("PINNED_EMBED_OFFLOAD", "1")
os.environ.setdefault("EMBED_HOST_DTYPE", "int4")
os.environ.setdefault("KV_CACHE_DTYPE", "fp8")
os.environ.setdefault("GRAMMAR_SPARSE_HEAD", "0")
os.environ.setdefault("PHASE_ADAPTIVE_DRAFT", "0")
os.environ.setdefault("MTP_ACTION_GRAMMAR", "0")
os.environ.setdefault("VIT_GRAPH_MAX_SHAPES", "0")
os.environ.setdefault("VISION_FEATURE_CACHE", "0")
os.environ.setdefault("MTP_KV_LEN", "128")
os.environ.setdefault("MTP_LOCAL_MAX_CHUNK", "1024")
os.environ.setdefault("MAX_LEN", "8192")
os.environ.setdefault("ATTENTION_BACKEND", "portable")
os.environ.setdefault("SKIP_ENGINE_WARMUP", "1")

import torch

from sash import config, engine
from sash.engine import GraphExecutor, Req

TIMINGS: dict[str, list[float]] = {}


def _timed(name, fn, *args, **kwargs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    torch.cuda.synchronize()
    TIMINGS.setdefault(name, []).append((time.perf_counter() - t0) * 1000.0)
    return out


def instrument():
    """Wrap the engine's prefill stages with timers (idempotent)."""
    if getattr(engine, "_profiled", False):
        return
    for name in ("_embed", "vit_forward", "compute_prefill_position_ids",
                 "_prefill_layers", "_populate_mtp_prefill_chunk",
                 "insert_vision", "gemma_norm", "build_rope_mrope", "build_rope"):
        fn = getattr(engine, name, None)
        if fn is None:
            continue
        setattr(engine, name, (lambda n, f: lambda *a, **kw: _timed(n, f, *a, **kw))(name, fn))
    step = engine._layer_prefill_step_int4
    engine._layer_prefill_step_int4 = (lambda *a, **kw: _timed("layer_int4", step, *a, **kw))
    attn = engine.attn_prefill
    engine.attn_prefill = (lambda *a, **kw: _timed("attn_prefill", attn, *a, **kw))
    dn = engine.dn_prefill
    engine.dn_prefill = (lambda *a, **kw: _timed("dn_prefill", dn, *a, **kw))
    engine._profiled = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ballast-mib", type=int, default=0,
                    help="hold this many MiB of VRAM to mimic a busy card")
    ap.add_argument("--json", default="")
    ap.add_argument("--lengths", default="1141,1801")
    args = ap.parse_args()

    config.apply_defaults()
    print(f"model   {MODEL}")
    print(f"gpu     {torch.cuda.get_device_name(0)}")

    t0 = time.perf_counter()
    w = engine.load_weights(MODEL)
    print(f"weights loaded in {time.perf_counter() - t0:.1f}s")

    ballast = None
    if args.ballast_mib:
        ballast = torch.empty(args.ballast_mib * 2**20 // 2, dtype=torch.float16, device="cuda")
        ballast.fill_(0)
        print(f"ballast {args.ballast_mib} MiB held")

    ex = GraphExecutor(w, max_len=config.get_int("MAX_LEN"), run_setup_graph=False)
    instrument()

    lengths = [int(x) for x in args.lengths.split(",")]
    results = []
    for T in lengths:
        for rep in range(2):
            TIMINGS.clear()
            req = Req()
            ids = torch.randint(100, 2000, (1, T), dtype=torch.long, device="cuda")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            if hasattr(torch.cuda, "reset_accumulated_memory_stats"):
                torch.cuda.reset_accumulated_memory_stats()
            t0 = time.perf_counter()
            ex.prefill(req, ids)
            torch.cuda.synchronize()
            total = (time.perf_counter() - t0) * 1000.0
            free, totalmem = torch.cuda.mem_get_info()
            peak = torch.cuda.max_memory_allocated() / 2**20
            stats = torch.cuda.memory_stats()
            print(f"\n=== T={T} rep={rep}  total={total:.1f} ms  "
                  f"free={free/2**20:.0f} MiB  peak_alloc={peak:.0f} MiB")
            # The allocator counters separate "the card had no room left" from
            # "the kernels are slow at this shape": a retry means the caching
            # allocator had to free cached blocks and re-ask the driver.
            print(f"    allocator: peak_reserved={stats['reserved_bytes.all.peak']/2**20:.0f} MiB  "
                  f"alloc_retries={stats['num_alloc_retries']}  ooms={stats['num_ooms']}  "
                  f"segments={stats['segment.all.allocated']}")
            for name, vals in sorted(TIMINGS.items(), key=lambda kv: -sum(kv[1])):
                print(f"    {name:<28} {sum(vals):9.1f} ms  (n={len(vals)})")
            results.append({"T": T, "rep": rep, "total_ms": total,
                            "free_mib": free / 2**20, "peak_alloc_mib": peak,
                            "alloc_retries": stats["num_alloc_retries"],
                            "ooms": stats["num_ooms"],
                            "peak_reserved_mib": stats["reserved_bytes.all.peak"] / 2**20,
                            "stages": {k: sum(v) for k, v in TIMINGS.items()}})

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
