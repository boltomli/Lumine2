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
| Profile selection from free VRAM (the launcher's only decision) | `sash/local_profile.py` | `tests/test_local_profile.py` (15) |
| Launcher and server-only smoke driver | `start-int4-local.py`, `smoke-int4-local.py` | — |
| Settings, forced-off companions and startup guards | `sash/config.py` | `tests/test_config.py` (12) |
| `--int4-smoke` in the installer check | `sash/check_install.py` | — |
| VRAM + latency measurement on the real shapes | `tests/bench_int4_memory.py` | — |
| Single-token decode path (`MTP_ENABLED=0`): one-token GDN kernels, one-token sampler, one-token grammar scan | `sash/kernels/gdn_t1.py`, `sash/engine.py` | `tests/test_mtp_off.py` (16) |
| Dropping the draft head from an existing int4 artifact | `tools/drop_mtp_from_int4.py` | — |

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

# 1. Will the checkpoint fit? Reads the safetensors headers only.
python -m sash.quant_int4 plan --model-path /models/Lumine2 --ctx 2048 --vram-mib 6141

# 2. Build the int4 artifact (streamed; ~50 s on a laptop, 5.24 GiB out).
#    Pass --drop-mtp to leave the 130 MiB draft head out; serve that artifact with
#    MTP_ENABLED=0.  Already have an int4 artifact?  tools/drop_mtp_from_int4.py
#    drops the head from it without re-quantizing.
python -m sash.quant_int4 convert /models/Lumine2 /models/Lumine2-int4

# 3. Kernel + host-resident embedding check on this GPU.
python -m sash.check_install --int4-smoke

# 4. Serve: the launcher picks a profile from free VRAM, prints it, then starts.
python start-int4-local.py --model /models/Lumine2-int4
python start-int4-local.py --list          # profile table, and which ones fit now
python start-int4-local.py --dry-run       # env + exact command, start nothing

# 5. End-to-end smoke without a game client: starts the server, sends frames, reads
#    the actions back plus per-turn prefill/decode and the nvidia-smi peak.
python smoke-int4-local.py --model /models/Lumine2-int4 --frame 640x360 --turns 3
```

`WEIGHT_QUANT=int4` also works through the existing `start.sh` / `start.ps1`; the
environment variables a profile pins are listed in
[`docs/INT4_LOW_VRAM.zh-CN.md`](../../docs/INT4_LOW_VRAM.zh-CN.md#不用脚本时的等价环境变量).

## Measured

Whole-server numbers (device demand per profile, per-turn timings, the 720p cliff on a
20-SM card) live in [`docs/INT4_LOW_VRAM.zh-CN.md`](../../docs/INT4_LOW_VRAM.zh-CN.md),
together with the launcher that picks a profile from free VRAM. What matters for the
kernels is the tiling record below, which is why the shipped configuration is not the
first one that worked.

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
| `MTP_ENABLED` | `1` | `0` selects the single-token decode path: no draft head, no draft cache, one target token per step. Required for a `--drop-mtp` artifact |
| `PREFILL_CHUNK` | `2048` | prompt tokens per prefill chunk, and so the ceiling on the prefill's transient VRAM. Lower it on a nearly full card |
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
* `MTP_ENABLED=0` swaps the speculative step for a single-token one. `setup_graph_t1`
  captures a graph that runs the trunk once, masks the grammar, applies the
  temperature/top-p scaling and samples one token; there is no draft head, no draft
  KV cache and no speculative graph. `gdn_t1.py` holds the one-token GDN recurrence,
  conv1d and gated RMSNorm, with the same state layout as the T=4 kernels, so the
  snapshots, evictions and rollbacks are shared. `sample_t1` draws from the target
  distribution with the same Gumbel-max sampler the speculative bonus slot uses, and
  the grammar gets a one-token scan and commit.

`tests/test_int4_engine.py` builds a two-layer checkpoint with the real tensor names,
converts it, and then asserts in a subprocess (the module resolves MODEL_PATH at import)
that every handle arrives with the fused row layout, that the pinned int4 embedding is
bit-exact against a dequantized reference, and that one GEMM through
`engine.fp8w_bf16a_gemm` matches a dequantize-then-matmul reference.

### Not done

* `MTP_ENABLED=0` and `TP_SIZE=2` together: the single-token decode path is not
  wired for tensor parallelism, so `TP_SIZE=2` with `MTP_ENABLED=0` raises.
* `LM_HEAD_HOST_OFFLOAD`: with the sparse head unavailable it would move 140 MiB of
  weights per token. The head stays on the device (546 MiB).
* `TP_SIZE=2`: int4 sharding is not implemented (guarded at import).
* `MTP_ENABLED=0` on the FP8 weights: the FP8 loader's three branches (on/off, with and
  without a draft head) are covered by a synthetic checkpoint in a subprocess, but the FP8
  weights are ~9.9 GiB and do not fit a 6 GB card, so there is no whole-server FP8 run.
* Numeric A/B against the FP8 path on real frames — needs the 19.3 GB checkpoint; the
  artifact's sampled relative L2 per matrix is ≈0.09, and the published Apple 4-bit
  runs produce valid six-slice actions, so the quality bound is empirical.

## Limits

No co-running with a game (4.7 GiB of weights then ~1.2 GiB left on a 6 GB card), not
realtime (~0.7-2.3 s per action against a 200 ms target), no TP2 sharding, and the
host-resident output head needs the grammar shortlist the int4 path cannot express.
Apple Silicon needs an MLX backend that this branch does not include. Details in
[`docs/INT4_LOW_VRAM.zh-CN.md`](../../docs/INT4_LOW_VRAM.zh-CN.md).
