"""int4-weight × BF16-activation GEMM for the low-VRAM serving path.

`sash.quant_int4` stores every dense 2-D weight as affine int4 (group 64) in the
MLX bit layout: eight codes per U32 word, LSB-first, plus BF16 `scales`/`biases`
per row and group. This module multiplies those weights with BF16 activations
without ever materializing a BF16 copy of the matrix — a 3.7 GiB trunk stays
3.7 GiB while it runs.

Why W4A16 rather than W4A8/W4A4: the SASH activation pipeline already produces
BF16 straight out of the fused norm/rope/silu epilogues, so no new quantizer is
needed and accuracy is the best of the low-bit options. The trade-off is that
decode is weight-bandwidth bound, which is exactly the regime a 6 GB card is in.

Tiling is chosen by what the memory system can actually sustain. Measured on an
RTX 4050 Laptop with a 256 MiB packed-int4 buffer (20x its L2), a read-only kernel
that streams the same layout gets 59 GB/s when each row contributes 32 B per
iteration and 185 GB/s once it contributes 128 B — the 32 B fetches are partial
cache lines, and the request rate, not the DRAM bus, is the limit. So BLOCK_K is
128 (128 B per row per load, two quantization groups per tile) even though it
costs a `broadcast` of the scale/bias pair, and the affine itself is nearly free
(103 GB/s with the dequantize-and-dot versus 97 GB/s with the affines removed).

Two regimes, both fixed configurations rather than runtime autotuning, because a
wrong autotune pick on a memory-bound shape is a 2x regression:

* decode (M <= 16): one 16-row tile, BLOCK_N=128 — the whole token is a single
  pass over weights, so wider N blocks mean fewer, larger streaming reads.
* prefill (M > 16): 32-row tiles, BLOCK_N=64 — measured best at 880 rows
  (11.3 TFLOPS versus 7.0 at BLOCK_N=64/BLOCK_K=64).

`tests/test_int4_gemm.py` checks every shape against a dequantize-then-matmul
reference; `tests/bench_int4_memory.py` measures the published model's real
matrices and `server/docs/INT4.md` records the numbers.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

PACK = 8          # codes per U32 word
GROUP = 64        # columns sharing one (scale, bias) pair
BLOCK_K = 128     # 16 words / 128 B per row per load: the bandwidth sweet spot
NARROW_K = 64     # fallback when K is a multiple of 64 but not of 128


@triton.jit
def _dequant_tile(words, scales, biases, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                  GROUP: tl.constexpr):
    """One [BLOCK_N, BLOCK_K] int4 tile → BF16 weights."""
    shifts = (tl.arange(0, 8) * 4).to(tl.int32)          # 8 codes per U32 word
    nibbles = (words[:, :, None] >> shifts[None, None, :]) & 0xF
    codes = tl.reshape(nibbles, (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
    groups: tl.constexpr = BLOCK_K // GROUP
    scale = tl.reshape(scales, (BLOCK_N, groups, 1))
    bias = tl.reshape(biases, (BLOCK_N, groups, 1))
    wide_scale = tl.reshape(tl.broadcast_to(scale, (BLOCK_N, groups, GROUP)), (BLOCK_N, BLOCK_K))
    wide_bias = tl.reshape(tl.broadcast_to(bias, (BLOCK_N, groups, GROUP)), (BLOCK_N, BLOCK_K))
    return codes * wide_scale + wide_bias


@triton.jit
def _int4w_bf16a_kernel(
    X_ptr,    # [M, K]     bfloat16 activations
    P_ptr,    # [N, K//8]  U32 packed int4 weights (row-major)
    S_ptr,    # [N, K//64] bfloat16 scales
    B_ptr,    # [N, K//64] bfloat16 biases
    Out_ptr,  # [M, N]     bfloat16
    M, N, K,
    stride_xm, stride_xk,
    stride_pn,
    stride_sn, stride_bn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_w = tl.arange(0, BLOCK_K // 8)
    offs_g = tl.arange(0, BLOCK_K // GROUP)

    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_base = X_ptr + offs_m[:, None] * stride_xm
    p_base = P_ptr + offs_n[:, None] * stride_pn
    s_base = S_ptr + offs_n[:, None] * stride_sn
    b_base = B_ptr + offs_n[:, None] * stride_bn

    for k_off in tl.range(0, K, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_base + offs_k[None, :] * stride_xk,
            mask=m_mask[:, None] & (offs_k[None, :] < K),
            other=0.0,
        )  # bfloat16
        words = tl.load(p_base + (k_off // 8 + offs_w)[None, :], mask=n_mask[:, None], other=0)
        scales = tl.load(s_base + (k_off // GROUP + offs_g)[None, :], mask=n_mask[:, None], other=1.0)
        biases = tl.load(b_base + (k_off // GROUP + offs_g)[None, :], mask=n_mask[:, None], other=0.0)
        w = _dequant_tile(words, scales, biases, BLOCK_N, BLOCK_K, GROUP)
        acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

    tl.store(
        Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def _check(packed, scales, biases, K: int) -> int:
    if packed.dtype not in (torch.uint32, torch.int32):
        raise ValueError(f"packed weights must be U32/I32, got {packed.dtype}")
    if packed.dim() != 2 or scales.shape != biases.shape:
        raise ValueError("packed/scales/biases shapes disagree")
    if packed.shape[1] * PACK != K or scales.shape[1] * GROUP != K:
        raise ValueError(f"weight shapes do not cover K={K}: "
                         f"packed {tuple(packed.shape)}, scales {tuple(scales.shape)}")
    return packed.shape[0]


def tuned_config(M: int) -> dict:
    """Tile shape and launch parameters for `M` activation rows (measured, see module doc)."""
    if M <= 16:
        # Decode: a single streaming pass over the weights. BLOCK_N=64/stages=3
        # measured 123 GB/s against 114 for BLOCK_N=128/stages=2 on a 144 MiB matrix.
        return dict(block_m=16, block_n=64, num_warps=4, num_stages=3)
    return dict(block_m=32, block_n=64, num_warps=4, num_stages=3)


def int4w_bf16a_gemm(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
                     biases: torch.Tensor, *, block_n: int | None = None,
                     num_warps: int | None = None, num_stages: int | None = None) -> torch.Tensor:
    """int4 weights × BF16 activations.

    Args:
        x:       [..., K] bfloat16
        packed:  [N, K // 8] U32 packed codes
        scales:  [N, K // 64] bfloat16
        biases:  [N, K // 64] bfloat16
        block_n, num_warps, num_stages: override the tuned launch (for A/B measurement)

    Returns:
        [..., N] bfloat16
    """
    orig = x.shape
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    M, K = x2d.shape
    N = _check(packed, scales, biases, K)
    # K is always a multiple of the 64-wide quantization group; the wide tile needs 128.
    block_k = BLOCK_K if K % BLOCK_K == 0 else NARROW_K
    if not packed.is_contiguous():
        packed = packed.contiguous()
    if not scales.is_contiguous():
        scales = scales.contiguous()
    if not biases.is_contiguous():
        biases = biases.contiguous()

    cfg = tuned_config(M)
    block_m = cfg["block_m"]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(N, block_n or cfg["block_n"]), triton.cdiv(M, block_m))
    _int4w_bf16a_kernel[grid](
        x2d, packed, scales, biases, out,
        M, N, K,
        x2d.stride(0), x2d.stride(1),
        packed.stride(0), scales.stride(0), biases.stride(0),
        out.stride(0), out.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n or cfg["block_n"], BLOCK_K=block_k, GROUP=GROUP,
        num_warps=num_warps or cfg["num_warps"], num_stages=num_stages or cfg["num_stages"],
    )
    return out.reshape(*orig[:-1], N)


def gather_int4_rows(packed: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor,
                     ids: torch.Tensor):
    """Row subset of an int4 matrix — the same "shortlist" trick `DRAFT_VOCAB` uses.

    Rows are 8x smaller than BF16, so gathering the ~475 grammar-legal output rows
    out of a 248,320-row head costs about 1 MiB per step. `ids` may live on any
    device: the gather runs on the weights' device and returns there.
    """
    target = packed.device
    index = ids.to(target)
    return (packed.index_select(0, index).contiguous(),
            scales.index_select(0, index).contiguous(),
            biases.index_select(0, index).contiguous())
