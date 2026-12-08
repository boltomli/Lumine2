# Serving Lumine 2 on a small GPU: the int4 path

The shipped engine keeps the 9.653 B-parameter checkpoint in FP8 on the GPU: about
**9.9 GiB** of weights plus a KV cache. That needs a 16 GB card. This directory adds
the pieces of a **server-only** int4 path that fits a 6–8 GB card, plus a ledger that
answers "does this checkpoint fit?" before anything is loaded.

All of it lives under `server/` and is independent of the game client. 中文摘要见文末。

## What is implemented and tested

| Piece | File | Tests |
|---|---|---|
| Affine int4 (group 64) quantization, streaming checkpoint conversion, VRAM planner | `sash/quant_int4.py` | `tests/test_quant_int4.py` (16) |
| int4-weight × BF16-activation GEMM (decode and prefill tiles), row gather | `sash/kernels/int4_gemm.py` | `tests/test_int4_gemm.py` (8) |
| Zero-copy host-resident `embed_tokens` (int4 or BF16) and output-head shortlist | `sash/kernels/pinned_host.py` | `tests/test_pinned_host.py` (7) |
| **Weight loading, GEMM dispatch, prefill and MTP wiring in the serving engine** | `sash/engine.py` | `tests/test_int4_engine.py` (4) |
| Settings, forced-off companions and startup guards | `sash/config.py` | `tests/test_config.py` (12) |
| `--int4-smoke` in the installer check | `sash/check_install.py` | — |
| VRAM + latency measurement on the real shapes | `tests/bench_int4_memory.py` | — |

Everything above runs on a plain CUDA GPU; the tests build their own two-layer int4
artifact and the benchmark allocates the published shapes, so no 19 GB download is
needed for either.

## Artifact format

`python -m sash.quant_int4 convert <bf16-checkpoint> <out>` writes the MLX affine
layout, so one artifact serves both this repository's CUDA path and `mlx-vlm` on
Apple Silicon:

* `w = q * scale + bias`, `q ∈ [0, 15]`, computed in FP32;
* one BF16 `(scale, bias)` per row and per group of **64** columns, stored as
  `<module>.scales` / `<module>.biases`;
* eight codes packed **LSB-first** into one `U32` word (`<module>.weight`, shape
  `[rows, cols // 8]`);
* every other tensor — norms, `conv1d`, biases — copied verbatim in BF16, so only
  dense 2-D `.weight` matrices change precision;
* `config.json` gains `quantization` / `quantization_config` (for `mlx-vlm`) plus
  `sash_quantization` (group, bits, packing order, whether the draft head was dropped).

Conversion streams one ~8 MiB row block at a time, so converting the 19.3 GB
checkpoint needs no more than a few hundred MiB of RAM, and publishes atomically.

Measured payload: **0.5625 byte/weight** (0.5 for the codes, 12.5 % for the BF16
scale/bias pair). Trunk = 3711 MiB, output head = 546 MiB, `embed_tokens` = 546 MiB,
vision tower = 404 MiB (its `linear_fc2` has K=4304, so it stays BF16).

## Workflow

```bash
cd server

# 1. Will the checkpoint fit? Reads headers only.
python -m sash.quant_int4 plan --model-path /models/Lumine2 --ctx 8192 --vram-mib 6141

# 2. Build the int4 artifact (~4.9 GiB of weights).
python -m sash.quant_int4 convert /models/Lumine2 /models/Lumine2-int4 --drop-mtp

# 3. Kernel + host-resident embedding check on the real GPU.
python -m sash.check_install --int4-smoke

# 4. Measure the trunk's resident bytes and per-token latency on the real shapes.
python tests/bench_int4_memory.py --max-len 8192 --with-lm-head --with-vision
```

`plan` prints a per-bucket table (embed / lm_head / trunk / mtp / vision) for BF16,
FP8 and int4, then a verdict against the budget. The FP8 column is what
`engine.load_weights()` actually keeps resident (embed stays BF16, every dense 2-D
matrix becomes FP8); the int4 column is the artifact this module writes:

```
bucket           BF16        FP8       int4
embed          1940.0     1940.0      545.6
lm_head        1940.0      970.0      545.6
trunk         13198.0     6600.0     3713.4
mtp             464.0      232.0      130.5
vision          869.8      437.0      431.1
weights       18411.8    10179.0     5366.3

KV cache: 16384 B/token, 8192 tokens (fp8) -> 128.0 MiB
recurrent state (GDN): 24.0 MiB
activations/graphs/context overhead assumed: 600 MiB

FP8 weights (current engine)   ~  10931.0 MiB  DOES NOT FIT 6141 MiB
int4 weights (this artifact)   ~   6118.3 MiB  FITS 6141 MiB
```

Default settings just barely fit; adding `--drop-mtp --embed-host --lm-head-host`
brings the int4 total to 5280.5 MiB, which also fits 32 K of context.

## Measured on an RTX 4050 Laptop (6141 MiB, 192 GB/s)

`tests/bench_int4_memory.py --max-len 8192 --with-lm-head --with-vision`, desktop
using ~1.06 GiB of the card:

| Item | MiB |
|---|---:|
| trunk, 32 layers | 3711.4 |
| vision tower, 27 blocks | 404.0 |
| output head | 545.6 |
| KV cache, 8192 tokens, FP8 | 128.0 |
| **peak allocated** | **4805.6** |

| Timing | Value |
|---|---|
| decode, one token through the trunk | **35.3 ms** (110 GB/s) |
| decode, + full output head | +5.5 ms |
| decode, + grammar shortlist (475 rows) | +0.06 ms |
| prefill, 880 visual tokens | 1.0-1.4 s (compute bound: 11.3 TFLOPS) |
| vision tower, 220 merged tokens | 12.3 ms |
| **one action, 24 tokens** | **≈ 2.4 s** |

Two conclusions:

1. **Memory is solved, latency is not.** With `MTP_ENABLED=0` (113 MiB) and
   `embed_tokens` on the host (`EMBED_HOST_DTYPE=int4`), the resident set is 4.24 GiB,
   which leaves room for activations on a 6 GB card. At 32 K context the FP8 KV cache
   grows to 512 MiB and the recipe stops fitting an 8K-tuned 6 GB card.
2. **Do not expect real-time play.** The published target is one observation every
   200 ms on a 24 GB card. 2.4 s per turn is fine for offline datasets, regression
   runs and prompt work, and it is 30x better than streaming FP8 weights from host
   memory every step.

### What the tiling change bought (keep this record before re-tuning)

The first version read 32 B per weight row per K iteration and reached 42-50 GB/s.
A read-only kernel over the same layout settles the question of what was possible:

| bytes per row per iteration | read-only bandwidth (256 MiB buffer, 20x L2) |
|---:|---:|
| 32 B | 59 GB/s |
| 64 B | 59 GB/s |
| 128 B | **185 GB/s** |
| 256 B / 512 B | 183-185 GB/s |
| 1024 B | 126-184 GB/s |

So the limit was the *request rate* of partial-cache-line fetches, not the DRAM bus,
and widening `BLOCK_K` from 64 to 128 (two quantization groups per tile) was the
fix. Full-GEMM A/B on a 144 MiB matrix, M=1:

| variant | ms | GB/s |
|---|---:|---:|
| factored affine, BLOCK_K=64 (v1) | 2.83 | 53 |
| dequantize + dot, BLOCK_K=64 | 3.40 | 44 |
| dequantize + dot, BLOCK_K=128, BLOCK_N=64 | 1.46 | 103 |
| dequantize + dot, BLOCK_K=128, BLOCK_N=128 | 1.28 | 118 |
| same, affines removed (diagnostic) | 1.55 | 97 |

The affine transform costs ~0 (it is one FMA per output tile per K tile, not one per
weight), and factoring it out of the K reduction — what v1 did — only pays when
`BLOCK_K` must stay at 64, which is exactly what made v1 slow. Prefill is a different
regime: 880 rows at 32-row tiles, `BLOCK_N=64`, `BLOCK_K=128`, 3 stages measured
11.3 TFLOPS (versus 7.0 before), which is why the frame stays at ~1.2 s.

Where the remaining gap to 185 GB/s sits was measured rather than guessed
(144 MiB matrix, M=1, BLOCK_N=64, 3 stages):

| variant | GB/s |
|---|---:|
| read-only streaming (no dot, no unpack) | 185 |
| dot with no unpack at all (fake codes) | 129 |
| dot, interleave-based unpack | 123-127 |
| dot, reshape-based unpack (shipped) | 123 |

So the nibble unpack costs ~5% and the tensor-core dot with a transposed B operand
costs ~30%. Further decode wins therefore have to come from the dot side — a
GEMV-shaped decode (sum over K, no MMA), split-K over N, or a wider accumulator —
not from a faster unpacker. Prefill is compute bound at 11.3 TFLOPS of roughly 60,
which would need the usual GEMM work (deeper smem pipelining, larger tiles).

## Settings

Declared in `docs/CONFIGURATION.md`:

| Setting | Default | Meaning |
|---|---|---|
| `WEIGHT_QUANT` | `fp8` | `int4` serves the converted artifact instead of building FP8 weights at load |
| `EMBED_HOST_DTYPE` | `auto` | precision of the host-resident `embed_tokens` when `PINNED_EMBED_OFFLOAD=1`: `auto` (int4 under `WEIGHT_QUANT=int4`, else BF16), `bf16`, `int4` |
| `MTP_ENABLED` | `1` | **not wired yet**: `0` raises at startup. Shrink `MTP_KV_LEN` instead (16 384 entries ≈ 470 MiB) |
| `LM_HEAD_HOST_OFFLOAD` | `0` | **not wired yet**: needs the grammar shortlist, which the int4 path cannot express |

`WEIGHT_QUANT=int4` forces three settings off, because they project through FP8
output rows and have no BF16-activation form (`config.apply_defaults` raises if you
ask for them explicitly):

* `GRAMMAR_SPARSE_HEAD=0` — the target head runs the full 248 320-row int4 GEMM each
  step instead of the 475-row shortlist. Measured cost: 5.5 ms/token (the shortlist
  would be 0.06 ms), so this is the price of dropping the FP8 projection kernel.
* `PHASE_ADAPTIVE_DRAFT=0` — the draft head uses the fixed `draft_vocab.json`
  shortlist (4 096 rows), which the int4 GEMM serves directly.
* `MTP_ACTION_GRAMMAR=0` — depends on the adaptive draft.

## How the wiring works

`WEIGHT_QUANT=int4` (`sash/engine.py`):

* `load_weights()` dispatches to `_load_weights_int4`, which reads each `<module>.weight`
  as packed U32 codes with its `.scales`/`.biases` into a `_W4` handle. The matrices
  the FP8 loader fuses are fused here too, on the codes (`quant_int4.cat_int4_rows`:
  q/k/v, gate/up, in_proj_qkv/z/b/a), so `in_split` and every `.chunk(2)` site line up
  unchanged. The vision tower's `linear_fc2` (K=4304, not a multiple of 64) stays dense
  BF16 and is handled by the same dispatch.
* `engine.fp8w_bf16a_gemm` shadows the FP8 kernel with a three-way shim — int4 `_W4`,
  plain BF16 matrix, or FP8 tensor + scale — so the entire eager decode path
  (`attn_decode`, `dn_decode_spec_t4`, `layer_decode`, `_mtp_*`, `_target_head`) is
  one piece of code for both precisions. Instances live in the historical `*_fp8`
  weight slots with `*_s = None`, which is what keeps the call sites untouched.
* Prefill takes Eager BF16 activations: `_layer_prefill_step_int4` replaces the FP8
  deferred-scale machinery (`_fp8_mm_raw`, `prev_sa/prev_sb`, `fused_add_rms_norm_fp8_scaled`)
  with `gemma_rms_norm` / `fused_add_gemma_rms_norm` / `fused_silu_mul_bf16` /
  `fused_sigmoid_mul_bf16` and one residual add per layer. `_act_linear` lets
  `attn_prefill` and `dn_prefill` serve both precisions: FP8 activations with a scale,
  or BF16 with `scale_a=None`. `dn_prefill`'s gated norm becomes
  `gemma_rms_norm(...) * silu(z)`, the BF16 twin of `fused_rms_norm_gated_fp8`.
* `_embed` accepts a pinned int4 table (`PinnedEmbedding`), a pinned BF16 table, or a
  device-resident `_W4` whose gathered rows are dequantized on the fly.
* Skipped on purpose: the fused FP8 decode trunk (`is_fused_fp8_decode_enabled`) and
  the FP8-optimised ViT block kernel both assume FP8 activations, so int4 always takes
  the BF16 eager path.

`tests/test_int4_engine.py` builds a two-layer checkpoint with the real tensor names,
converts it, and then asserts in a subprocess (the module resolves MODEL_PATH at import)
that every handle arrives with the fused row layout, that the pinned int4 embedding is
bit-exact against a dequantized reference, and that one GEMM through
`engine.fp8w_bf16a_gemm` matches a dequantize-then-matmul reference.

### Not done

* `MTP_ENABLED=0`: a non-speculative T=1 decode loop does not exist, so the artifact
  must keep the draft head (do not convert with `--drop-mtp`). Use `MTP_KV_LEN=2048`
  to bound its cache instead (470 MiB → 59 MiB).
* `LM_HEAD_HOST_OFFLOAD`: with the sparse head unavailable it would move 140 MiB of
  weights per token. The head stays on the device (546 MiB).
* `TP_SIZE=2`: int4 sharding is not implemented (guarded at import).
* Numeric A/B against the FP8 path on real frames — needs the 19.3 GB checkpoint; the
  artifact's sampled relative L2 per matrix is ≈0.09, and the published Apple 4-bit
  runs produce valid six-slice actions, so the quality bound is empirical.

## Limits worth stating

* **No co-running with a game.** 4.2–4.8 GiB of weights leaves ~1 GiB on a 6 GB card;
  a game needs more than that. Run the model headless or on another machine.
* **Windows pinned memory.** `cudaHostGetDevicePointer` works on the native Windows
  build (`kernels/pinned_embed.py` already relies on it), but the OS caps how much
  page-locked memory a process may hold. `PinnedHead` copies 1 MiB per step, so it is
  comfortable; a host-resident 19.3 GB BF16 checkpoint would not be.
* **KV cache is FP8.** Only the eight full-attention layers have a KV cache
  (16 KiB/token); the 24 GatedDeltaNet layers keep ≈25 MiB of recurrent state
  regardless of context length. `KV_CACHE_DTYPE=bf16` doubles KV and is not useful here.
* **Quality.** 4-bit affine at group 64 is the weakest point of this recipe. If the
  action quality regresses on real frames, quantize only the MLP (`--no-vision` plus a
  per-tensor skip list) and keep attention in FP8, at the cost of ~2 GiB.

## 中文摘要

`server/` 内新增了一条**只依赖服务器**的 int4 显存受限路径，与游戏客户端无关：

* `sash/quant_int4.py`：MLX 兼容的仿射 int4（group 64）量化、流式转换整个 checkpoint、
  以及"装不装得下"的显存账本（`plan` 只读文件头，不需要加载权重）。
* `sash/kernels/int4_gemm.py`：int4 权重 × BF16 激活的 GEMM（decode/prefill 分块），
  以及输出头按行 gather。
* `sash/kernels/pinned_host.py`：把 `embed_tokens` 与 `lm_head` 放在锁页主机内存里零拷贝读取，
  显存占用为 0。
* `sash/check_install.py --int4-smoke` 与 `tests/bench_int4_memory.py` 可直接在目标卡上验收。

实测 RTX 4050 Laptop（6141 MiB）：常驻 4805.6 MiB（trunk 3711 / ViT 404 / 输出头 546 /
8K FP8 KV 128），**装得下**；每 token **35.3 ms**、880 token 预填充 1.0–1.4 s、一次动作约 **2.4 s**（调优前 78–92 ms / 3.6 s）。
显存问题解决，但**达不到实时**（官方目标是 200 ms/帧），适合离线数据集、回归与调试。

引擎侧接线已完成：`WEIGHT_QUANT=int4` 会让 `load_weights` 走 `_load_weights_int4`
（`_W4` 句柄 + 与 FP8 相同的 q/k/v、gate/up、in_proj 融合），`engine.fp8w_bf16a_gemm`
变成三分支 shim（int4 / BF16 稠密 / FP8），于是 eager 解码路径（attention、GDN、MLP、
MTP、输出头）一份代码跑两种精度；prefill 换成 BF16 激活版（`_layer_prefill_step_int4`
+ `_act_linear` + BF16 融合 epilogue）。`tests/test_int4_engine.py` 用自建的 2 层小模型
把加载、`_embed` 和一次真实 GEMM 都验过。

尚未落地：`MTP_ENABLED=0`（没有非投机 T=1 解码循环，产物必须保留 MTP 头，可用
`MTP_KV_LEN=2048` 把缓存从 470 MiB 压到 59 MiB）、`LM_HEAD_HOST_OFFLOAD`（依赖已被
强制关闭的语法稀疏头）、`TP_SIZE=2`。这三项仍会在启动时报错，不会静默回退。
