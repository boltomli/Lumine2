"""Microbenchmarks for the kernels the 720p prefill runs through.

The 720p frame turns 220 image tokens into 880, so the language prefill grows from
~1141 to ~1801 tokens. On a 6 GB card that jump cost 1.9 s -> 60 s while the
decode rate stayed flat. These numbers show that no prefill kernel has a cliff of
its own: int4 GEMM, paged FP8 attention and the GDN chunk kernel all scale
linearly in the token count. The cliff is the card running out of VRAM, not the
arithmetic - the paired A/B that isolates it is in
docs/INT4_LOW_VRAM.zh-CN.md section 4.3.

Run: python tests/bench_prefill_shapes.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

DEV = "cuda"
DT = torch.bfloat16

# 360p (220 image tokens) and 720p (880 image tokens) prompt lengths.
SHAPES = (256, 512, 896, 1141, 1536, 1801, 2048, 4096)


def timeit(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def bench_int4_gemm():
    from sash.kernels.int4_gemm import int4w_bf16a_gemm

    # gate_proj + up_proj fused: [24576, 4096]
    N, K = 24576, 4096
    packed = torch.randint(-(2**31), 2**31 - 1, (N, K // 8), dtype=torch.int32, device=DEV)
    scales = (torch.randn(N, K // 64, device=DEV) * 0.01).to(DT)
    biases = (torch.randn(N, K // 64, device=DEV) * 0.01).to(DT)
    print(f"\n[int4 GEMM] gate/up  N={N} K={K}")
    print(f"  {'M':>6} {'ms':>9} {'GB/s(weights)':>14}")
    for M in SHAPES:
        x = torch.randn(M, K, dtype=DT, device=DEV)
        ms = timeit(lambda: int4w_bf16a_gemm(x, packed, scales, biases))
        wbytes = N * K // 2
        print(f"  {M:>6} {ms:>9.2f} {wbytes / ms / 1e6:>14.1f}")
        del x
        torch.cuda.empty_cache()


def bench_paged_attn():
    from sash.kernels.paged_kv import fused_prefill_attn_fp8_paged

    H, KH, D, PAGE = 16, 4, 256, 128
    pages = 64
    pool_k = torch.randn(pages, KH, PAGE, D, device=DEV).to(torch.float8_e4m3fn)
    pool_v = torch.randn(pages, KH, PAGE, D, device=DEV).to(torch.float8_e4m3fn)
    scale = D ** -0.5
    print(f"\n[paged FP8 prefill attention] H={H} KH={KH} D={D}")
    print(f"  {'Lq':>6} {'ms':>9}")
    for Lq in SHAPES:
        q = torch.randn(1, Lq, H, D, dtype=DT, device=DEV)
        ms = timeit(lambda: fused_prefill_attn_fp8_paged(q, pool_k, pool_v, Lq, scale,
                                                         use_fp8_dot=True))
        print(f"  {Lq:>6} {ms:>9.2f}")
        del q
        torch.cuda.empty_cache()


def bench_gdn():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    KH, VH, D = 16, 32, 128
    print(f"\n[GDN chunk_gated_delta_rule] KH={KH} VH={VH} D={D}")
    print(f"  {'T':>6} {'ms':>9}")
    for T in SHAPES:
        q = torch.randn(1, T, KH, D, dtype=DT, device=DEV)
        k = torch.randn(1, T, KH, D, dtype=DT, device=DEV)
        v = torch.randn(1, T, VH, D, dtype=DT, device=DEV)
        g = torch.rand(1, T, VH, D, dtype=DT, device=DEV)
        beta = torch.rand(1, T, VH, dtype=DT, device=DEV)
        state = torch.zeros(1, VH, D, D, dtype=torch.float32, device=DEV)
        ms = timeit(lambda: chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=False,
            output_final_state=True, initial_state=state))
        print(f"  {T:>6} {ms:>9.2f}")
        del q, k, v, g, beta, state
        torch.cuda.empty_cache()


def bench_gdn_gva():
    try:
        from sash.kernels.gdn_prefill_gva import gdn_prefill_preprocess_gva
    except Exception as exc:
        print(f"\n[GDN GVA preprocess] unavailable: {exc}")
        return
    KH, VH, D = 16, 32, 128
    print(f"\n[GDN GVA preprocess] KH={KH} VH={VH} D={D}")
    print(f"  {'T':>6} {'ms':>9}")
    for T in SHAPES:
        q = torch.randn(1, T, KH, D, dtype=DT, device=DEV)
        k = torch.randn(1, T, KH, D, dtype=DT, device=DEV)
        b = torch.rand(1, T, VH, dtype=DT, device=DEV)
        a = torch.rand(1, T, VH, dtype=DT, device=DEV)
        A_log = torch.randn(VH, device=DEV)
        dt = torch.randn(VH, device=DEV)
        ms = timeit(lambda: gdn_prefill_preprocess_gva(
            q, k, b, a, A_log, dt, ratio=VH // KH))
        print(f"  {T:>6} {ms:>9.2f}")
        del q, k, b, a
        torch.cuda.empty_cache()


def main():
    if not torch.cuda.is_available():
        print("CUDA required")
        return
    print(torch.cuda.get_device_name(0))
    bench_int4_gemm()
    bench_paged_attn()
    bench_gdn()
    bench_gdn_gva()


if __name__ == "__main__":
    main()
