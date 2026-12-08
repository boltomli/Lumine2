"""Host-resident matrices read over PCIe: embed_tokens and the lm_head shortlist.

A 6 GB card cannot hold the int4 trunk, the vision tower, the output head *and*
the embedding table at the same time — the two 248,320-row matrices alone are
1.07 GiB of int4 payload. Both are read-only gathers, though:

* `embed_tokens` is touched once per prompt/image prefill and once per decoded
  token, and only for the rows of the ids in hand.
* `lm_head` is only needed on the ~475 grammar-legal output rows when
  `GRAMMAR_SPARSE_HEAD=1`.

So they can stay in page-locked host RAM and be read straight over PCIe by the
GPU (`cudaHostGetDevicePointer`, the same zero-copy path
`kernels/pinned_embed.py` already uses for BF16 embed_tokens, which keeps the
CUDA graph capture valid because the device pointer never changes).

Two access patterns, because they have different costs:

* `PinnedEmbedding.lookup(ids)` runs a Triton gather on the *host* pointer, so a
  decode token pays one PCIe read of `hidden` BF16 values with no staging copy.
* `PinnedHead.shortlist(ids)` copies only the requested rows to the device
  (475 rows ≈ 1.0 MiB of int4 per step) and lets `int4w_bf16a_gemm` run on GPU.

Both work with int4 (group 64) or BF16 weights.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from sash.kernels.pinned_embed import get_cuda_host_dev_ptr

GROUP = 64
PACK = 8


class PinnedHostMatrix:
    """A page-locked host matrix plus its GPU-visible zero-copy pointer."""

    def __init__(self, tensor: torch.Tensor, *, name: str = "matrix") -> None:
        if tensor.ndim != 2:
            raise ValueError(f"{name}: expected a 2-D matrix, got {tuple(tensor.shape)}")
        if tensor.device.type != "cpu":
            tensor = tensor.detach().to("cpu")
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        self.name = name
        self.host = tensor.pin_memory()
        self.dev_ptr = get_cuda_host_dev_ptr(self.host)
        if self.dev_ptr is None:
            raise RuntimeError(f"{name}: cudaHostGetDevicePointer is unavailable, cannot zero-copy "
                               f"pinned host memory (Windows/ROCm builds without it must keep the "
                               f"matrix on the device)")
        self.rows, self.cols = self.host.shape

    @property
    def nbytes(self) -> int:
        return self.host.numel() * self.host.element_size()


def _require_int4(packed: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor) -> None:
    if packed.dtype not in (torch.uint32, torch.int32):
        raise ValueError(f"packed int4 weights must be U32/I32, got {packed.dtype}")
    if scales.shape != biases.shape or packed.shape[0] != scales.shape[0]:
        raise ValueError("packed/scales/biases shapes disagree")
    if packed.shape[1] * PACK != scales.shape[1] * GROUP:
        raise ValueError("packed and scales disagree about the column count")


@triton.jit
def _embed_lookup_int4_pinned_kernel(
    Ids_ptr,
    P_ptr,
    S_ptr,
    B_ptr,
    Out_ptr,
    D: tl.constexpr,
    WORDS: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tok = tl.program_id(0)
    blk = tl.program_id(1)
    idx = tl.load(Ids_ptr + tok).to(tl.int64)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < D
    # The host matrices arrive as raw CUDA device pointers into pinned memory.
    packed_ptr = tl.cast(P_ptr, tl.pointer_type(tl.uint32))
    scales_ptr = tl.cast(S_ptr, tl.pointer_type(tl.bfloat16))
    biases_ptr = tl.cast(B_ptr, tl.pointer_type(tl.bfloat16))
    bases = idx * WORDS
    word = tl.load(packed_ptr + bases + (cols // 8), mask=mask, other=0).to(tl.int32)
    codes = (word >> ((cols % 8) * 4).to(tl.int32)) & 0xF
    scale = tl.load(scales_ptr + idx * GROUPS + (cols // 64), mask=mask, other=1.0).to(tl.float32)
    bias = tl.load(biases_ptr + idx * GROUPS + (cols // 64), mask=mask, other=0.0).to(tl.float32)
    values = codes.to(tl.float32) * scale + bias
    tl.store(Out_ptr + tok * D + cols, values.to(tl.bfloat16), mask=mask)


class PinnedEmbedding:
    """Zero-copy embed_tokens lookup from host RAM, in int4 or BF16."""

    def __init__(self, weight: torch.Tensor | None = None, *,
                 packed: torch.Tensor | None = None, scales: torch.Tensor | None = None,
                 biases: torch.Tensor | None = None) -> None:
        if weight is not None:
            if packed is not None or scales is not None or biases is not None:
                raise ValueError("pass either a BF16 weight or the int4 triple, not both")
            from sash.kernels.pinned_embed import PinnedBF16Embedding
            self.kind = "bf16"
            self.weight = PinnedBF16Embedding(weight.to(torch.bfloat16))
            self.vocab, self.hidden = self.weight.vocab_size, self.weight.hidden_size
            self.state = (self.weight,)
        else:
            if packed is None or scales is None or biases is None:
                raise ValueError("int4 embeddings need packed, scales and biases")
            _require_int4(packed, scales, biases)
            self.kind = "int4"
            self.weight = PinnedHostMatrix(packed, name="embed_tokens.packed")
            self.scales = PinnedHostMatrix(scales.to(torch.bfloat16), name="embed_tokens.scales")
            self.biases = PinnedHostMatrix(biases.to(torch.bfloat16), name="embed_tokens.biases")
            self.vocab, self.hidden = self.weight.rows, self.scales.cols * GROUP
            self.state = (self.weight, self.scales, self.biases)

    @property
    def nbytes(self) -> int:
        return sum(matrix.nbytes for matrix in self.state)

    def lookup(self, input_ids: torch.Tensor) -> torch.Tensor:
        """CUDA-graph-safe gather from pinned host RAM."""
        orig_shape = input_ids.shape
        flat = input_ids.reshape(-1).contiguous()
        tokens = flat.numel()
        out = torch.empty((tokens, self.hidden), dtype=torch.bfloat16, device=input_ids.device)
        if tokens == 0:
            return out.reshape(*orig_shape, self.hidden)
        if self.kind == "bf16":
            from sash.kernels.pinned_embed import embed_lookup_pinned_bf16
            return embed_lookup_pinned_bf16(input_ids, self.weight)
        block = 256
        _embed_lookup_int4_pinned_kernel[(tokens, triton.cdiv(self.hidden, block))](
            flat,
            self.weight.dev_ptr,
            self.scales.dev_ptr,
            self.biases.dev_ptr,
            out,
            D=self.hidden,
            WORDS=self.hidden // PACK,
            GROUPS=self.hidden // GROUP,
            BLOCK=block,
            num_warps=4,
        )
        return out.reshape(*orig_shape, self.hidden)


class PinnedHead:
    """Output head kept in host RAM; only the requested rows (the grammar shortlist) go to the GPU."""

    def __init__(self, packed: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor) -> None:
        _require_int4(packed, scales, biases)
        self.packed = PinnedHostMatrix(packed, name="lm_head.packed")
        self.scales = PinnedHostMatrix(scales.to(torch.bfloat16), name="lm_head.scales")
        self.biases = PinnedHostMatrix(biases.to(torch.bfloat16), name="lm_head.biases")
        self.rows, self.cols = self.packed.rows, self.scales.cols * GROUP

    @property
    def nbytes(self) -> int:
        return self.packed.nbytes + self.scales.nbytes + self.biases.nbytes

    def shortlist(self, ids: torch.Tensor, device="cuda") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rows `ids` as device tensors, ready for `int4w_bf16a_gemm`.

        475 rows is about 1.0 MiB of int4 payload, so a per-step gather is cheaper
        than keeping the 512 MiB head resident. Pinned memory makes the copy
        asynchronous, and the caller may cache the result while the id set is
        unchanged.
        """
        index = ids.to("cpu", torch.long)
        return (self.packed.host.index_select(0, index).to(device, non_blocking=True).contiguous(),
                self.scales.host.index_select(0, index).to(device, non_blocking=True).contiguous(),
                self.biases.host.index_select(0, index).to(device, non_blocking=True).contiguous())
