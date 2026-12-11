"""Every runtime setting of the serving stack, declared in one place.

Settings are environment variables, because the TP2 Rank-1 worker is spawned
with a copy of the parent's environment. ``apply_defaults()`` fills in every
unset setting once at startup, and code reads settings only through the typed
getters below, which reject names that are not declared in ``SETTINGS``.

``python -m sash.config`` prints docs/CONFIGURATION.md; add ``--lang zh-CN`` for
docs/CONFIGURATION.zh-CN.md. The test suite keeps both in sync with the registry.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
import math
import os
from pathlib import Path
import sys
from typing import MutableMapping

ROOT = Path(__file__).resolve().parents[1]   # directory that contains the sash package
ASSETS = Path(__file__).resolve().parent / "assets"

KINDS = ("bool", "int", "float", "str", "path")
_TRUE = frozenset({"1", "true", "on", "yes"})
_FALSE = frozenset({"0", "false", "off", "no", ""})
_DISABLED = frozenset({"", "0", "off", "none", "false"})


@dataclass(frozen=True)
class Setting:
    name: str
    kind: str
    default: str | None   # None: unset by default, or resolved at startup (see help)
    group: str
    help: str
    help_zh: str
    advanced: bool = False  # tuning / debugging switch rather than a user option
    choices: tuple[str, ...] | None = None  # allowed values of a str setting

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: unknown kind {self.kind!r}")
        if self.choices is not None and self.kind != "str":
            raise ValueError(f"{self.name}: choices apply to str settings only")


def _s(name, kind, default, group, help, help_zh, advanced=False, choices=None):
    return Setting(name, kind, default, group, help, help_zh, advanced, choices)


MODEL, CONTEXT, SAMPLING, MTP, ACTION, SERVER, HARDWARE, PARALLEL, DEBUG = (
    "Model", "Context", "Sampling", "Speculative decoding (MTP)", "Action grammar and validation",
    "Server", "Kernels and hardware", "Tensor parallelism (TP2)", "Diagnostics",
)

SETTINGS: tuple[Setting, ...] = (
    # ── model ────────────────────────────────────────────────────────────────
    _s("MODEL_PATH", "path", None, MODEL,
       "Local checkpoint directory (config.json, safetensors, tokenizer). Required to serve.",
       "本地模型检查点目录，包含 config.json、safetensors 权重和分词器。启动服务时必须提供。"),
    _s("MAX_LEN", "int", "131072", MODEL, "KV cache capacity in tokens.",
       "KV 缓存容量，以 token 数计。"),
    _s("PREFILL_CHUNK", "int", "2048", MODEL,
       "Maximum number of prompt tokens processed per prefill chunk. This is the ceiling on the "
       "prefill's transient activation memory: a 1800-token prompt prefilled in one chunk needs "
       "several hundred MiB of scratch, which a nearly full card cannot hold and spills to host "
       "memory (measured: 60 s of prefill instead of 3 s at 1280x720 on a 6 GB card). Lower it to "
       "trade a little throughput for VRAM headroom; 0 disables chunking.",
       "单次预填分块处理的最大 prompt token 数。它决定了预填阶段临时激活显存的上限：1800 token 的 "
       "prompt 一次性预填需要数百 MiB 暂存空间，显存接近满载的显卡放不下时会溢出到内存"
       "（实测在 6 GB 显卡上 1280x720 预填耗时 60 s 而非 3 s）。调小可以牺牲一点吞吐换取显存余量；"
       "设为 0 表示不分块。",
       advanced=True),
    _s("TRAIN_LEN", "int", "131072", MODEL,
       "Context length the checkpoint was fine-tuned at; RoPE is in-distribution up to here.",
       "模型微调时的上下文长度；在此长度以内，RoPE 位置编码处于训练分布范围内。",
       advanced=True),
    # ── context ──────────────────────────────────────────────────────────────
    _s("ACTION_WINDOW_FRAMES", "int", None, CONTEXT,
       "Frames kept in context, including the current one (default of --action-window-frames; "
       "120 with reasoning, 135 with --no-reasoning).",
       "上下文中保留的帧数，包含当前帧。对应 --action-window-frames 的默认值：推理模式为 120，--no-reasoning 模式为 135。"),
    _s("REASONING_HISTORY_ROUNDS", "int", "15", CONTEXT,
       "Thought rounds kept in the reasoning prefix (default of --reasoning-history-rounds).",
       "推理前缀中保留的思考轮数，对应 --reasoning-history-rounds 的默认值。"),
    _s("FORCE_THINKING_STEPS", "int", "120", CONTEXT,
       "Reasoning mode: force a thought on turn N when the preceding N-1 turns had none "
       "(default of --force-thinking-steps; matching ACTION_WINDOW_FRAMES gives pure sawtooth "
       "reset without sliding); <= 0 disables.",
       "推理模式下，若前 N-1 轮均未思考，则在第 N 轮强制思考。对应 --force-thinking-steps 的默认值；与 ACTION_WINDOW_FRAMES 相等时，动作窗口按锯齿式增长并重置，无需滑动。小于等于 0 时禁用。"),
    _s("ASYNC_CONTEXT_COMPACT", "bool", "1", CONTEXT,
       "Reasoning mode: run compaction, action-window sliding and MTP trimming after the "
       "response is sent.",
       "推理模式下，在响应发送后执行上下文压缩、动作窗口滑动和 MTP 缓存裁剪。"),
    _s("REASONING_REFRESH_EVERY", "int", "0", CONTEXT,
       "Reasoning mode: flush all caches and rebuild the reasoning prefix every N thoughts; "
       "0 disables.",
       "推理模式下，每产生 N 次思考就清空所有缓存并重建推理前缀；0 表示禁用。",
       advanced=True),
    _s("VISION_FEATURE_CACHE", "bool", "0", CONTEXT,
       "Cache preprocessed frames and ViT features across turns.",
       "跨轮次缓存预处理后的图像帧和视觉 Transformer（ViT）特征。", advanced=True),
    _s("VISION_CACHE_MAX_ENTRIES", "int", "32", CONTEXT,
       "Frames kept by VISION_FEATURE_CACHE.",
       "VISION_FEATURE_CACHE 最多保留的帧数。", advanced=True),
    # ── sampling ─────────────────────────────────────────────────────────────
    _s("REASONING_TEMPERATURE", "float", "1.0", SAMPLING, "Target temperature inside thoughts.",
       "目标模型生成思考内容时的采样温度。"),
    _s("REASONING_TOP_P", "float", "0.95", SAMPLING, "Target top-p inside thoughts, in (0, 1].",
       "目标模型生成思考内容时的 top-p 采样阈值，取值范围为 (0, 1]。"),
    _s("ACTION_TEMPERATURE", "float", "1.0", SAMPLING, "Target temperature for actions.",
       "目标模型生成动作时的采样温度。"),
    _s("ACTION_TOP_P", "float", "0.99", SAMPLING,
       "Target top-p for actions, in (0, 1]. Uses a register-resident sparse kernel over "
       "grammar-legal tokens when ACTION_GRAMMAR=1; setting both ACTION_TOP_P and "
       "REASONING_TOP_P to 1.0 takes the zero-sort fast path.",
       "目标模型生成动作时的 top-p 阈值，取值范围为 (0, 1]。ACTION_GRAMMAR=1 时，使用驻留寄存器的稀疏内核，仅处理符合语法的 token；此项与 REASONING_TOP_P 均为 1.0 时，走无需排序的快速路径。"),
    _s("PHASE_TOP_P_IMPL", "str", "auto", SAMPLING,
       "Top-p kernel: auto, torch, segmented or bf16_histogram.",
       "Top-p 计算内核，可选 auto、torch、segmented 或 bf16_histogram。", advanced=True),
    # ── speculative decoding ─────────────────────────────────────────────────
    _s("DRAFT_VOCAB", "path", str(ASSETS / "draft_vocab.json"), MTP,
       "Shortlist vocabulary of the MTP draft head; 0/none/off uses the full vocabulary.",
       "MTP 草稿头使用的候选词表；设为 0、none 或 off 时使用完整词表。"),
    _s("REASONING_DRAFT_VOCAB", "path", str(ASSETS / "reason_draft_vocab.json"), MTP,
       "Draft shortlist used inside thoughts; skipped when the file is missing.",
       "生成思考内容时使用的草稿候选词表；文件不存在时跳过。"),
    _s("PHASE_ADAPTIVE_DRAFT", "bool", "1", MTP,
       "Switch between the action and reasoning draft shortlists by phase.",
       "根据当前阶段，在动作与思考的草稿候选词表之间切换。"),
    _s("MTP_REASONING_TEMPERATURE", "float", "0.75", MTP, "Draft proposal temperature inside thoughts.",
       "生成思考内容时，草稿提议分布的采样温度。"),
    _s("MTP_ACTION_TEMPERATURE", "float", "1.0", MTP, "Draft proposal temperature for actions.",
       "生成动作时，草稿提议分布的采样温度。"),
    _s("MTP_REASONING_HOPS", "int", "2", MTP, "Draft hops per step inside thoughts: 2 or 3.",
       "生成思考内容时，每个解码步骤的草稿跳数，可设为 2 或 3。"),
    _s("MTP_ROLLBACK", "bool", "1", MTP,
       "Roll the MTP cache back over entries conditioned on rejected drafts.",
       "回滚 MTP 缓存，移除依赖已被拒绝草稿的缓存条目。", advanced=True),
    _s("MTP_LOCAL_PREFILL", "bool", "1", MTP,
       "Prefill the MTP cache with the last MTP_LOCAL_MAX_CHUNK prompt tokens.",
       "使用提示序列末尾的 MTP_LOCAL_MAX_CHUNK 个 token 预填充 MTP 缓存。", advanced=True),
    _s("MTP_LOCAL_MAX_CHUNK", "int", "1024", MTP, "Window of MTP_LOCAL_PREFILL.",
       "MTP_LOCAL_PREFILL 的窗口大小，以 token 数计。", advanced=True),
    _s("MTP_KV_LEN", "int", "16384", MTP, "MTP draft cache capacity in entries.",
       "MTP 草稿缓存的条目容量。", advanced=True),
    # ── action grammar and validation ────────────────────────────────────────
    _s("ACTION_GRAMMAR", "bool", "1", ACTION, "Constrain action blocks with the GPU grammar.",
       "使用 GPU 上的语法约束限制动作块的生成。"),
    _s("GRAMMAR_SPARSE_HEAD", "bool", "1", ACTION,
       "Evaluate only grammar-legal logits inside action blocks.",
       "在动作块内仅计算符合语法的 token 的 logits。", advanced=True),
    _s("MTP_ACTION_GRAMMAR", "bool", "1", ACTION,
       "Apply the grammar to draft proposals as well.",
       "对草稿提议同样施加动作语法约束。", advanced=True),
    _s("ACTION_FORMAT_GUARD", "bool", "1", ACTION,
       "Validate every reply's thought and action format and retry malformed ones.",
       "校验每条回复的思考和动作格式，格式不合法时重试。"),
    _s("MAX_DECODE_RETRIES", "int", "8", ACTION, "Retry budget of ACTION_FORMAT_GUARD per turn.",
       "ACTION_FORMAT_GUARD 每轮允许的最大重试次数。"),
    # ── server ───────────────────────────────────────────────────────────────
    _s("SERVER_MAX_OUTPUT_TOKENS", "int", "0", SERVER,
       "Upper bound applied to every request's max_tokens; 0 disables.",
       "对每个请求的 max_tokens 施加统一上限；0 表示不启用此上限。"),
    _s("ALLOW_CONTEXT_IMAGE_ECHO", "bool", "0", SERVER,
       "Allow include_reasoning_context_images to return raw base64 frames.",
       "允许 include_reasoning_context_images 返回 Base64 编码的原始图像帧。"),
    _s("OMP_NUM_THREADS", "int", "8", SERVER, "CPU threads of torch and the image libraries.",
       "PyTorch 和图像处理库使用的 CPU 线程数。",
       advanced=True),
    _s("SKIP_ENGINE_WARMUP", "bool", "0", SERVER,
       "Skip the startup Triton warmup (first requests will JIT-compile).",
       "跳过启动时的 Triton 预热；最初的请求将触发即时编译（JIT）。", advanced=True),
    # ── kernels and hardware ─────────────────────────────────────────────────
    _s("KV_CACHE_DTYPE", "str", "fp8", HARDWARE,
       "KV cache of the attention layers. fp8 uses the architecture's FP8 layout (paged on "
       "SM120 and other GPUs, contiguous on SM90); bf16 keeps contiguous BF16 keys and values "
       "on any GPU: higher precision, twice the KV memory, FlashAttention decode.",
       "注意力层 KV 缓存的数据类型。fp8 使用对应架构的 FP8 布局（SM120 等 GPU 使用分页布局，SM90 使用连续布局）；bf16 在所有 GPU 上使用连续 BF16 键值缓存，精度更高、KV 显存占用加倍，并使用 FlashAttention 解码。",
       choices=("fp8", "bf16")),
    _s("ATTENTION_BACKEND", "str", None, HARDWARE,
       "Prefill attention: fa3 (Hopper), fa2, or portable (PyTorch SDPA / Triton). Default: portable on ROCm, fa3 on SM90, fa2 elsewhere (portable if flash-attn is absent).",
       "预填充注意力后端，可选 fa3（Hopper）、fa2 或 portable（PyTorch SDPA / Triton）。默认在 ROCm 上使用 portable，在 SM90 上使用 fa3，在其他 GPU 上使用 fa2（未安装 flash-attn 时回退为 portable）。",
       choices=("fa2", "fa3", "portable")),
    _s("SM90_FA3_KV", "bool", "1", HARDWARE,
       "SM90: contiguous FP8 KV cache with FA3 prefill.",
       "在 SM90 上使用连续 FP8 KV 缓存，并通过 FA3 执行预填充。", advanced=True),
    _s("SM90_FP8_NSPLIT", "int", None, HARDWARE,
       "SM90: split-KV count of FP8 decode attention. Default: from SM count.",
       "SM90 上 FP8 解码注意力的 split-KV 分块数，默认根据 SM 数量确定。", advanced=True),
    _s("FUSED_DECODE_NSPLIT", "int", "32", HARDWARE,
       "Split count of the fused T=4 decode attention (non-SM90).",
       "非 SM90 架构上，融合 T=4 解码注意力的分块数。", advanced=True),
    _s("UNIFIED_DECODE_GRAPH", "bool", None, HARDWARE,
       "Single CUDA graph per speculative step. Default: on for SM90.",
       "每个推测解码步骤使用单个 CUDA 图；SM90 默认启用。", advanced=True),
    _s("FUSED_FP8_DECODE", "bool", None, HARDWARE,
       "FP8xFP8 decode trunk with fused Split-K epilogues. Default: on for SM90.",
       "使用 FP8×FP8 解码主干，并融合 Split-K 后处理；SM90 默认启用。", advanced=True),
    _s("VIT_FP8_OPT", "bool", None, HARDWARE,
       "FP8 ViT blocks. Default: on for SM90.",
       "使用 FP8 ViT 模块；SM90 默认启用。", advanced=True),
    _s("SM89_FP16_ACCUM", "bool", "0", HARDWARE,
       "Ada SM89 (opt-in): staged FP8->FP16-accumulate Triton GEMM (m16n8k32.f16 -> FP32 every K=64) for prefill and ViT. Quantizes trunk/ViT weights to max 28.0 (also read by decode, which affects decode precision). Recommended only on consumer GeForce RTX 40-series with Triton 3.7.x (~1.4-1.7x faster prefill GEMMs); leave 0 on L4 or Triton 3.8+ to use the default native CUTLASS rowwise BF16 fast-accum path.",
       "在 Ada SM89 上按需启用分段 FP8→FP16 累加 Triton GEMM（每 K=64 提升至 FP32），用于预填充与 ViT；会将主干与 ViT 权重量化上限收紧至 28.0（解码路径同样读取这些权重，因此也会影响解码精度）。仅建议在消费级 GeForce RTX 40 系配合 Triton 3.7.x 时设为 1（预填充 GEMM 提速约 1.4–1.7×）；在 L4 或 Triton 3.8+ 下请保持默认 0，使用原生 CUTLASS rowwise BF16 fast-accum 路径。", advanced=True),
    _s("SM89_ROWWISE_FAST_ACCUM", "bool", "1", HARDWARE,
       "Ada SM89: use PyTorch native rowwise BF16 FP8 _scaled_mm with use_fast_accum=True (CUTLASS 2.x) when SM89_FP16_ACCUM=0. Set 0 to fall back to the tensor-wise FP32 + epilogue path.",
       "在 Ada SM89 上（当 SM89_FP16_ACCUM=0 时）默认使用 PyTorch 原生 rowwise BF16 FP8 _scaled_mm（use_fast_accum=True，CUTLASS 2.x）；设为 0 可回退至 tensor-wise FP32 + 后处理路径。", advanced=True),
    _s("GDN_PREFILL_GVA", "bool", "1", HARDWARE,
       "Grouped-value GDN prefill preprocessing.",
       "在 GatedDeltaNet（GDN）预填充阶段启用按 value 分组的预处理。", advanced=True),
    _s("VIT_GRAPH_MAX_SHAPES", "int", "2", HARDWARE,
       "CUDA-graph cache slots for the vision tower (one slot per pixel grid). 0 keeps the "
       "ViT eager: it saves ~430 MiB of graph memory on small cards and costs a few ms per frame.",
       "视觉塔的 CUDA 图缓存槽位（每种像素网格一个槽位）。设为 0 时视觉塔走 eager 路径："
       "在小显存卡上可省约 430 MiB 图内存，代价是每帧多几毫秒。", advanced=True),
    _s("TRIM_MEMORY_AFTER_WARMUP", "bool", "1", HARDWARE,
       "Release the warmup's cached allocations back to the driver once the CUDA graphs are "
       "armed. Warmup allocates and frees hundreds of megabytes of temporaries that the caching "
       "allocator keeps reserved, so a card that fits the weights can still run out of VRAM "
       "(measured: 684 MiB freed on an 8 GB card). The graphs keep their own private pools.",
       "在 CUDA 图就绪后，把 warmup 阶段被缓存的临时显存还给驱动。warmup 会分配并释放数百 MiB 的临时张量，"
       "缓存分配器会把它们留在显存里，导致权重放得下的卡仍然显存不足（实测在 8 GB 卡上释放了 684 MiB）。"
       "CUDA 图使用自己的私有内存池，不受影响。", advanced=True),
    _s("PINNED_EMBED_OFFLOAD", "bool", "0", HARDWARE,
       "Keep embed_tokens in zero-copy pinned host RAM (via cudaHostGetDevicePointer) to save ~2 GB VRAM; CUDA-graph compatible.",
       "将 embed_tokens 驻留在零拷贝锁页主机内存中（通过 cudaHostGetDevicePointer），可节省约 2 GB 显存且兼容 CUDA Graph。",
       advanced=True),
    _s("EMBED_HOST_DTYPE", "str", "auto", HARDWARE,
       "Precision of the host-resident embed_tokens when PINNED_EMBED_OFFLOAD=1: auto (int4 when "
       "WEIGHT_QUANT=int4, else bf16), bf16 (1.94 GB host, 0 VRAM) or int4 (0.55 GB host, 0 VRAM, "
       "needs the int4 artifact).",
       "PINNED_EMBED_OFFLOAD=1 时主机驻留 embed_tokens 的精度：auto（WEIGHT_QUANT=int4 时用 int4，否则 bf16）、"
       "bf16（主机 1.94 GB，显存 0）或 int4（主机 0.55 GB，显存 0，需要 int4 权重产物）。",
       advanced=True, choices=("auto", "bf16", "int4")),
    _s("WEIGHT_QUANT", "str", "fp8", HARDWARE,
       "Weight precision of the served checkpoint: fp8 (the shipped engine path) or int4 (affine "
       "group-64 artifact from `python -m sash.quant_int4 convert`). int4 cuts resident weights from "
       "~9.9 GiB to ~5.0 GiB, which is what makes a 6-8 GB card usable; it trades a few percent of "
       "output quality and some per-token latency for that.",
       "所服务权重的精度：fp8（原引擎路径）或 int4（由 `python -m sash.quant_int4 convert` 生成的仿射 group-64 "
       "产物）。int4 把常驻权重从约 9.9 GiB 降到约 5.0 GiB，这是 6-8 GB 显卡可用的前提；代价是少量输出质量"
       "与每个 token 的延迟。",
       choices=("fp8", "int4")),
    _s("MTP_ENABLED", "bool", "1", HARDWARE,
       "Speculative-decoding (MTP) head. Turn off to serve an artifact converted with --drop-mtp, "
       "or to save the draft head and its cache on a memory-bound card: the draft head is 130 MiB "
       "in the int4 artifact and its cache is 4 MiB at MTP_KV_LEN=1024. With MTP off the target "
       "model decodes one token per step instead of verifying up to four speculative ones, so a "
       "reply takes more steps but the card keeps more VRAM headroom.",
       "推测解码（MTP）头。关闭后可以加载用 --drop-mtp 转换的产物，或在显存受限的显卡上省下草稿头"
       "及其缓存：int4 产物里草稿头占 130 MiB，MTP_KV_LEN=1024 时缓存占 4 MiB。关闭后目标模型每步"
       "只解出一个 token，不再验证最多四个投机 token，因此回复的步数变多，但显卡能留出更多显存余量。",
       advanced=True),
    _s("LM_HEAD_HOST_OFFLOAD", "bool", "0", HARDWARE,
       "Keep the output head in pinned host RAM and gather only the grammar shortlist (~475 rows, "
       "~1 MiB) per step, saving 0.55 GB VRAM. Requires ACTION_GRAMMAR=1 and GRAMMAR_SPARSE_HEAD=1.",
       "将输出头驻留在锁页主机内存中，每步只搬运语法候选行（约 475 行、约 1 MiB），可节省 0.55 GB 显存。"
       "需要 ACTION_GRAMMAR=1 且 GRAMMAR_SPARSE_HEAD=1。",
       advanced=True),
    # ── tensor parallelism ───────────────────────────────────────────────────
    _s("TP_SIZE", "int", "1", PARALLEL, "1 or 2 GPUs.", "使用 1 张或 2 张 GPU。"),
    _s("TP2_ALLOW_ANY_PAIR", "bool", "0", PARALLEL,
       "Accept any peer-capable GPU pair (e.g. NVSwitch SXM5), not only NVLink-bridged NV12.",
       "允许任意支持 GPU 对等访问的双卡组合（如 NVSwitch SXM5），不局限于 NVLink 桥接的 NV12 组合。"),
    _s("TP2_ALLOW_PCIE_NV12_PAIR", "bool", "0", PARALLEL,
       "Accept a PCIe pair reported as NV12.",
       "允许拓扑报告为 NV12 的 PCIe 双卡组合。", advanced=True),
    _s("TP2_SHARD_VIT", "bool", "0", PARALLEL, "Shard the ViT across both GPUs.",
       "将 ViT 分片到两张 GPU 上运行。", advanced=True),
    _s("TP2_P2P_STRICT_FENCE", "bool", None, PARALLEL,
       "Use system-scope fences in the TP2 all-reduce. Default: on for shm, off for p2p.",
       "在 TP2 all-reduce 中使用系统作用域的内存栅栏；默认在 shm 下启用，在 p2p 下禁用。",
       advanced=True),
    _s("TP2_TRANSPORT", "str", "auto", PARALLEL,
       "TP2 collective transport: auto (NVLink/CUDA P2P when supported, else zero-copy mapped host SHM), p2p, or shm.",
       "TP2 通信传输后端：auto（支持时使用 NVLink/CUDA P2P，否则使用零拷贝映射主机共享内存）、p2p 或 shm。",
       advanced=True, choices=("auto", "p2p", "shm")),
    _s("TP_RANK", "int", "0", PARALLEL, "Set by the runtime for the Rank-1 worker; do not set.",
       "由运行时为 Rank-1 工作进程设置，请勿手动设置。",
       advanced=True),
    # ── diagnostics ──────────────────────────────────────────────────────────
    _s("STRICT_NO_POST_WARMUP_JIT", "bool", "0", DEBUG,
       "Raise on any Triton compilation after warmup.",
       "预热完成后，若再次发生 Triton 编译则抛出异常。", advanced=True),
    _s("SPEC_DIAG", "bool", "0", DEBUG, "Record per-hop speculative-decoding diagnostics.",
       "记录推测解码每一跳的诊断信息。",
       advanced=True),
    _s("VISION_CACHE_AUDIT", "bool", "0", DEBUG,
       "Check every VISION_FEATURE_CACHE hit against an uncached ViT pass.",
       "每次 VISION_FEATURE_CACHE 命中时，重新运行一次不使用缓存的 ViT 计算以核对结果。", advanced=True),
)

BY_NAME: dict[str, Setting] = {s.name: s for s in SETTINGS}
if len(BY_NAME) != len(SETTINGS):
    raise RuntimeError("duplicate setting names")


# ── reading ──────────────────────────────────────────────────────────────────

def _raw(name: str, environ) -> str | None:
    try:
        setting = BY_NAME[name]
    except KeyError:
        raise KeyError(f"{name} is not a declared setting; add it to config.SETTINGS") from None
    source = os.environ if environ is None else environ
    value = source.get(name)
    return setting.default if value is None else value


def is_disabled(value: str | None) -> bool:
    """True for a path-like setting explicitly switched off (0, none, off, false or empty)."""
    return value is not None and str(value).strip().lower() in _DISABLED


def get_str(name: str, environ=None) -> str | None:
    value = _raw(name, environ)
    choices = BY_NAME[name].choices
    if choices is not None and value is not None and value not in choices:
        raise ValueError(f"{name}={value!r}; use one of {', '.join(choices)}")
    return value


def get_bool(name: str, default: bool | None = None, environ=None) -> bool:
    """``default`` is required for settings whose default depends on the hardware."""
    raw = _raw(name, environ)
    if raw is None:
        if default is None:
            raise KeyError(f"{name} has no static default; pass one")
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{name}={raw!r} is not a boolean (use 1/0, true/false, on/off)")


def get_int(name: str, default: int | None = None, environ=None) -> int:
    raw = _raw(name, environ)
    if raw is None:
        if default is None:
            raise KeyError(f"{name} has no static default; pass one")
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None


def get_float(name: str, environ=None) -> float:
    raw = _raw(name, environ)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name}={raw!r} is not a number") from None
    if not math.isfinite(value):
        raise ValueError(f"{name}={raw!r} must be finite")
    return value


_GETTERS = {"bool": get_bool, "int": get_int, "float": get_float, "str": get_str, "path": get_str}


def validate(environ=None) -> None:
    """Parse every setting that has a value, so a typo fails at startup, not mid-run."""
    for setting in SETTINGS:
        if _raw(setting.name, environ) is not None:
            _GETTERS[setting.kind](setting.name, environ=environ)
    # The host-resident output head only pays off with the grammar shortlist: a
    # full-vocabulary gather would move 140 MiB of weights per decoded token.
    if get_bool("LM_HEAD_HOST_OFFLOAD", environ=environ) and not (
            get_bool("ACTION_GRAMMAR", environ=environ)
            and get_bool("GRAMMAR_SPARSE_HEAD", environ=environ)):
        raise ValueError("LM_HEAD_HOST_OFFLOAD=1 requires ACTION_GRAMMAR=1 and GRAMMAR_SPARSE_HEAD=1 "
                         "so each step gathers only the grammar shortlist")
    for name in _AWAITING_ENGINE:
        raw = _raw(name, environ)
        if raw is None or raw == BY_NAME[name].default:
            continue
        raise NotImplementedError(
            f"{name}={raw} is accepted by the kernel layer but `engine.load_weights()` and the "
            f"decode loop do not consume it yet; serving would silently fall back to FP8. "
            f"See docs/INT4.md for the tested pieces and the remaining wiring.")


# Settings whose artifact and kernels exist and are covered by tests, but that the
# engine does not read yet. Deleting a name here is the last step of wiring it.
_AWAITING_ENGINE = ("LM_HEAD_HOST_OFFLOAD",)


# ── defaults ─────────────────────────────────────────────────────────────────

def _module_installed(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


def recommended_backend() -> str:
    """FA3 only builds for Hopper; ROCm and flash-attn-less installs fall back to portable."""
    try:
        import torch
        if getattr(torch.version, "hip", None) is not None:
            return "portable"
        if torch.cuda.is_available() and torch.cuda.get_device_capability() != (9, 0):
            return "fa2" if _module_installed("flash_attn") else "portable"
    except Exception:
        pass
    if _module_installed("flash_attn_interface"):
        return "fa3"
    return "fa2" if _module_installed("flash_attn") else "portable"


def apply_defaults(environ: MutableMapping[str, str] | None = None) -> None:
    """Write the default of every unset setting into the environment, then validate."""
    env = os.environ if environ is None else environ
    if not env.get("ATTENTION_BACKEND"):
        env["ATTENTION_BACKEND"] = recommended_backend()
    # Turning a feature off also turns off what depends on it, unless set explicitly.
    if is_disabled(env.get("DRAFT_VOCAB")):
        env.setdefault("PHASE_ADAPTIVE_DRAFT", "0")
        env.setdefault("MTP_ACTION_GRAMMAR", "0")
    # MTP off means there is no draft head at all, so the proposal-side
    # features have nothing to attach to: the phase-adaptive draft head, the
    # MTP grammar masking and the local MTP prefill.
    if not get_bool("MTP_ENABLED", environ=env):
        for name in ("PHASE_ADAPTIVE_DRAFT", "MTP_ACTION_GRAMMAR", "MTP_LOCAL_PREFILL"):
            if name in env and not is_disabled(env[name]):
                raise ValueError(f"MTP_ENABLED=0 requires {name}=0: without a draft head there is "
                                 f"nothing for it to attach to")
            env[name] = "0"
    if "ACTION_GRAMMAR" in env and not get_bool("ACTION_GRAMMAR", environ=env):
        env.setdefault("MTP_ACTION_GRAMMAR", "0")
        env.setdefault("GRAMMAR_SPARSE_HEAD", "0")
    # int4 keeps BF16 activations, so the FP8-fused projections it cannot express are
    # off: the grammar sparse head and the phase-adaptive draft head both project
    # through FP8 output rows, and MTP action-grammar masking needs the latter. None
    # of them is a saving on a card that cannot hold the FP8 path anyway.
    if (env.get("WEIGHT_QUANT") or "fp8").lower() == "int4":
        for name in ("GRAMMAR_SPARSE_HEAD", "PHASE_ADAPTIVE_DRAFT", "MTP_ACTION_GRAMMAR"):
            if name in env and not is_disabled(env[name]):
                raise ValueError(f"WEIGHT_QUANT=int4 requires {name}=0: the int4 path keeps BF16 "
                                 f"activations and has no FP8 projection kernel")
            env[name] = "0"
    for setting in SETTINGS:
        if setting.default is not None:
            env.setdefault(setting.name, setting.default)
    validate(env)


def snapshot(environ=None) -> dict[str, str | None]:
    """Effective value of every setting, for the startup log record."""
    return {setting.name: _raw(setting.name, environ) for setting in SETTINGS}


# ── documentation ────────────────────────────────────────────────────────────

_DOC_SECTIONS = (
    (MODEL, "model", "Model and Capacity", "模型与容量",
     "Checkpoint location, KV cache capacity and the context length used during fine-tuning.",
     "查询模型检查点位置、KV 缓存容量，以及微调时的上下文长度。"),
    (CONTEXT, "context", "Context and Reasoning History", "上下文与思考历史",
     "Action-frame windows, retained thoughts and cache maintenance. Frame counts here are distinct from the token capacity set by MAX_LEN.",
     "控制动作帧窗口、保留的思考轮数和缓存整理。这里的帧数窗口与 MAX_LEN 的 token 容量是不同的限制。"),
    (SAMPLING, "sampling", "Sampling", "采样",
     "Target-model temperature and top-p settings for thoughts and actions. You can try adjusting them yourself for better results in a particular game. Draft proposal temperatures are listed under [MTP](#mtp).",
     "分别设置目标模型生成思考和动作时的温度与 top-p，可以尝试自行调节以在具体游戏中获得更好的效果；草稿提议温度见 [MTP](#mtp) 章节。"),
    (MTP, "mtp", "Speculative Decoding (MTP)", "推测解码（MTP）",
     "Draft vocabularies, proposal temperatures, draft hops and MTP cache management.",
     "查询草稿词表、提议温度、草稿跳数和 MTP 缓存管理参数。"),
    (ACTION, "action", "Action Grammar and Validation", "动作语法与校验",
     "Grammar constraints during generation and retries when a reply has an invalid format.",
     "控制生成过程中的动作语法约束，以及回复格式不合法时的重试。"),
    (SERVER, "server", "Server Limits and Resources", "服务限制与资源",
     "Request output limits, image-echo permissions, CPU threads and startup warmup. Host, port and session flags are listed in the [CLI reference](#command-line).",
     "设置请求输出上限、图像回传权限、CPU 线程数和启动预热。监听地址、端口及会话选项见[命令行参数](#command-line)。"),
    (HARDWARE, "hardware", "KV Cache and Compute Backends", "KV 缓存与计算后端",
     "KV cache precision, attention backends and architecture-specific kernel switches.",
     "选择 KV 缓存精度、注意力后端，以及特定 GPU 架构的计算内核开关。"),
    (PARALLEL, "parallel", "Tensor Parallelism (TP2)", "双卡张量并行（TP2）",
     "GPU count, supported pairs and two-GPU execution options. TP_RANK is set by the runtime and should not be configured manually.",
     "设置 GPU 数量、双卡组合及并行执行选项。TP_RANK 由运行时设置，请勿手动修改。"),
    (DEBUG, "diagnostics", "Diagnostics and Auditing", "诊断与审计",
     "Advanced checks for post-warmup compilation, speculative decoding and vision-cache correctness.",
     "用于检查预热后编译、推测解码和视觉缓存正确性的高级诊断开关。"),
)


_DOC_CLI_FLAGS = (
    ("--reasoning-temperature FLOAT", "1.0",
     "Thought temperature; finite and positive. Overrides REASONING_TEMPERATURE.",
     "思考采样温度，必须为有限正数。覆盖 REASONING_TEMPERATURE。"),
    ("--reasoning-top-p FLOAT", "0.95",
     "Thought top-p in (0, 1]. Overrides REASONING_TOP_P.",
     "思考 top-p，范围为 (0, 1]。覆盖 REASONING_TOP_P。"),
    ("--action-temperature FLOAT", "1.0",
     "Action temperature; finite and positive. Overrides ACTION_TEMPERATURE.",
     "动作采样温度，必须为有限正数。覆盖 ACTION_TEMPERATURE。"),
    ("--action-top-p FLOAT", "0.99",
     "Action top-p in (0, 1]. Overrides ACTION_TOP_P.",
     "动作 top-p，范围为 (0, 1]。覆盖 ACTION_TOP_P。"),
    ("--reasoning / --no-reasoning", "--reasoning",
     "Select Reasoning with retained thought history, or Instant (actions only). See the startup examples above.",
     "选择 Reasoning（思考与思考历史）或 Instant（仅动作）；见上方启动示例。"),
    ("--action-window-frames N", "120 / 135",
     "Frames kept, including the current frame. Uses ACTION_WINDOW_FRAMES if set; otherwise 120 with reasoning or 135 without.",
     "保留的帧数，包含当前帧。优先读取 ACTION_WINDOW_FRAMES；未设置时，思考模式为 120，纯动作模式为 135。"),
    ("--reasoning-history-rounds N", "REASONING_HISTORY_ROUNDS (15)",
     "Thought rounds kept in the protected prefix; 0 keeps none. Reasoning mode only.",
     "受保护前缀中保留的思考轮数；0 表示不保留。仅用于思考模式。"),
    ("--force-thinking-steps N", "FORCE_THINKING_STEPS (120)",
     "Force a thought on turn N when the preceding N-1 turns had none. A thought or session reset restarts the count; 1 forces every turn, <= 0 disables. Reasoning mode only.",
     "前 N-1 轮均未思考时，在第 N 轮强制思考。思考或会话重置后重新计数；1 表示每轮强制思考，<= 0 表示禁用。仅用于思考模式。"),
    ("--host", "0.0.0.0", "Listen address.", "监听地址。"),
    ("--port", "8000", "Listen port.", "监听端口。"),
    ("--log-file PATH", "server.jsonl",
     "Structured JSONL log path; entries are appended.", "结构化 JSONL 日志路径，以追加方式写入。"),
    ("--idle-reset-secs S", "10",
     "Reset the session after S seconds of inactivity; <= 0 disables idle resets.",
     "空闲 S 秒后重置会话；<= 0 表示禁用空闲重置。"),
    ("--stateless", "off",
     "Reset the session before every request. Requires --no-reasoning.",
     "每次请求前重置会话，需要同时使用 --no-reasoning。"),
    ("--frame-size WxH", "off",
     "Largest frame the server accepts; bigger frames are downscaled before "
     "the vision encoder sees them. 0 disables the cap.",
     "服务端接受的最大帧尺寸；更大的帧会在进入视觉编码器前被降采样。0 表示不限制。"),
    ("--run-note TEXT", "\"\"",
     "Free-text label recorded in the startup log.", "写入启动日志的自定义标签。"),
    ("--help / -h", "—", "Show command-line help and exit.", "显示命令行帮助并退出。"),
)


_DOC_STARTUP_EXAMPLES = {
    'zh-CN': r"""<a id="startup-examples"></a>

### 使用 start.sh 启动

以下命令在已完成安装的 `server/` 目录执行，模型路径会从安装时保存的设置读取。采样、模式与窗口参数统一写在 `bash start.sh` 后；修改后重启服务。示例使用默认值，可省略不需要调整的参数。显式采样参数优先于对应环境变量。

**Reasoning：思考与动作分别采样**

```bash
bash start.sh --reasoning \
  --reasoning-temperature 1.0 --reasoning-top-p 0.95 \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 120 --reasoning-history-rounds 15 \
  --force-thinking-steps 120 --idle-reset-secs 3600
```

示例保留 15 轮思考历史、最多 120 帧近期历史。`--force-thinking-steps 120` 在连续 119 轮未思考后强制下一轮思考；思考或会话重置后重新计数。设为 `-1` 只关闭周期性强制思考，模型仍可自行选择思考。

**Instant：仅动作模式**

```bash
bash start.sh --no-reasoning \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 135 --idle-reset-secs 3600
```

只生成动作，使用动作采样参数；保留最近 135 帧，旧帧滑动移除。思考采样参数在此模式下不参与生成。

`--action-window-frames` 是上下文中的帧数上限（含当前帧），不是游戏测试总轮数；总轮数由 Client 的 `--max-steps` 控制。Instant 不接受 `--force-thinking-steps` 或 `--reasoning-history-rounds`。

评测模式由服务端决定：Client 通过 `GET /health` 的 `reasoning` 字段跟随，不在请求里选择模式。完整的客户端/服务端分工见 [客户端与服务端契约](CONTRACT.zh-CN.md)。

**更换端口或模型**：在上述命令末尾添加 `--port 8002`，并让 Client 的 API 地址使用同一端口。需要临时覆盖模型路径或上下文容量时：

```bash
MODEL_PATH=/path/to/model MAX_LEN=32768 \
bash start.sh --port 8002 --idle-reset-secs 3600
```
""",
    'en': r"""<a id="startup-examples"></a>

### Start with start.sh

Run these commands from `server/` after installation; the saved model path is loaded automatically. Put sampling, mode and window flags after `bash start.sh`, then restart Server to apply changes. The examples use defaults; omit flags you do not need to change. Explicit sampling flags override the corresponding environment variables.

**Reasoning: separate thought and action sampling**

```bash
bash start.sh --reasoning \
  --reasoning-temperature 1.0 --reasoning-top-p 0.95 \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 120 --reasoning-history-rounds 15 \
  --force-thinking-steps 120 --idle-reset-secs 3600
```

This retains 15 thought rounds and at most 120 recent frames. `--force-thinking-steps 120` forces a thought after 119 consecutive turns without one; a thought or session reset restarts the count. Set it to `-1` to disable periodic forcing while allowing the model to choose when to think.

**Instant: action-only mode**

```bash
bash start.sh --no-reasoning \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 135 --idle-reset-secs 3600
```

Generate actions only, using action sampling settings. Retain the latest 135 frames and slide out older ones. Thought sampling settings do not participate in generation in this mode.

`--action-window-frames` limits context frames, including the current one; it does not set the total test length. Use Client’s `--max-steps` for that. Instant does not accept `--force-thinking-steps` or `--reasoning-history-rounds`.

The evaluation mode belongs to the server: Client follows the `reasoning` field of `GET /health` instead of choosing the mode in the request. The full client/server split is in [Client and server contract](CONTRACT.md).

**Change the port or model**: append `--port 8002` to either command and match that port in Client’s API URL. To override the model path or context capacity for one launch:

```bash
MODEL_PATH=/path/to/model MAX_LEN=32768 \
bash start.sh --port 8002 --idle-reset-secs 3600
```
""",
}


def markdown(lang: str = "en") -> str:
    if lang not in ("en", "zh-CN"):
        raise ValueError(f"Unsupported documentation language: {lang!r}")
    zh = lang == "zh-CN"
    if zh:
        lines = [
            '<h1 align="center">配置附录</h1>',
            "",
            '<p align="center"><a href="CONFIGURATION.md">English</a> · <strong>简体中文</strong> · <a href="INSTALL.zh-CN.md">返回安装指南</a></p>',
            "",
            "<!-- 由 `python -m sash.config --lang zh-CN > docs/CONFIGURATION.zh-CN.md` 生成；请修改 sash/config.py。 -->",
            "",
            "本页是[安装指南](INSTALL.zh-CN.md)的参数附录，A–I 章按主题列出运行时环境变量，第 J 章集中列出命令行参数。",
            "",
            "[阅读约定](#conventions) · [J. 命令行参数](#command-line) · [模型下载设置](INSTALL.zh-CN.md#step-3)",
        ]
    else:
        lines = [
            '<h1 align="center">Configuration Appendix</h1>',
            "",
            '<p align="center"><strong>English</strong> · <a href="CONFIGURATION.zh-CN.md">简体中文</a> · <a href="INSTALL.md">Back to installation</a></p>',
            "",
            "<!-- Generated by `python -m sash.config > docs/CONFIGURATION.md`; edit sash/config.py instead. -->",
            "",
            "This appendix accompanies the [installation guide](INSTALL.md). Chapters A–I group runtime environment variables by topic; chapter J lists command-line flags.",
            "",
            "[Reading Conventions](#conventions) · [J. Command-Line Flags](#command-line) · [Model download settings](INSTALL.md#step-3)",
        ]

    lines += ["", '<table align="center">']
    for start in range(0, len(_DOC_SECTIONS), 3):
        lines.append("  <tr>")
        for index in range(start, min(start + 3, len(_DOC_SECTIONS))):
            _, anchor, title_en, title_zh, _, _ = _DOC_SECTIONS[index]
            title = title_zh if zh else title_en
            lines += [
                '    <td width="33%" align="center">',
                f'      <p align="center"><a href="#{anchor}"><strong>{chr(65 + index)}. {title}</strong></a></p>',
                "    </td>",
            ]
        lines.append("  </tr>")
    lines += ["</table>", "", '<a id="conventions"></a>', "",
              "## 阅读约定" if zh else "## Reading Conventions", ""]

    if zh:
        lines += [
            "**范围与设置方式**",
            "",
            "环境变量定义在 [sash/config.py](../sash/config.py)，命令行选项定义在 [sash/server.py](../sash/server.py)；中英文共用同一组参数和默认值。",
            "对于有对应环境变量的 `python -m sash.server` 命令行选项，显式传入的选项会覆盖该环境变量提供的默认值。",
            "安装后可在 `server/` 目录执行以下命令；两种模式的完整命令见[启动示例](#startup-examples)：",
            "",
            "```bash",
            "MODEL_PATH=/path/to/local/model MAX_LEN=131072 bash start.sh --port 8000",
            "```",
            "",
            "**如何阅读参数表**",
            "",
            "- **类型**：`path` 为路径，`int` 为整数，`float` 为浮点数，`str` 为字符串；`bool` 为布尔值，`1` 启用、`0` 禁用。",
            "- **默认值 `—`**：没有固定默认值，可能需要手动提供，也可能在启动时根据硬件或运行模式确定，具体见该行说明。",
            "- **常用与高级**：每章先列常用参数，再列调优或调试参数。高级参数通常保留默认值；诊断章节的参数均为高级开关。",
        ]
    else:
        lines += [
            "**Scope and setting values**",
            "",
            "Environment variables are declared in [sash/config.py](../sash/config.py), and CLI flags in [sash/server.py](../sash/server.py); both languages share the same settings and defaults.",
            "For `python -m sash.server` flags with a matching environment variable, an explicit flag overrides the default supplied by that variable.",
            "After installation, run the following command from `server/`. See [startup examples](#startup-examples) for both modes:",
            "",
            "```bash",
            "MODEL_PATH=/path/to/local/model MAX_LEN=131072 bash start.sh --port 8000",
            "```",
            "",
            "**Reading the tables**",
            "",
            "- **Types**: `path` is a file or directory path, `int` an integer, `float` a floating-point number, `str` a string, and `bool` a boolean (`1` enables, `0` disables).",
            "- **Default `—`**: No fixed default. The value may be required or resolved at startup from the hardware or mode; see the row's description.",
            "- **Common and advanced**: Each chapter lists common settings before tuning or debugging settings. Normally, keep advanced defaults. All settings in the diagnostics chapter are advanced.",
        ]
    headers = ("参数", "类型", "默认值", "说明") if zh else (
        "Setting", "Type", "Default", "Description")
    for index, (group, anchor, title_en, title_zh, intro_en, intro_zh) in enumerate(_DOC_SECTIONS):
        title = title_zh if zh else title_en
        lines += ["", f'<a id="{anchor}"></a>', "", f"## {chr(65 + index)}. {title}",
                  "", intro_zh if zh else intro_en]
        for advanced in (False, True):
            settings = [s for s in SETTINGS if s.group == group and s.advanced == advanced]
            if not settings:
                continue
            subtitle = ("高级参数" if advanced else "常用参数") if zh else (
                "Advanced Settings" if advanced else "Common Settings")
            lines += ["", f"### {subtitle}", ""]
            rows = []
            for s in settings:
                default = "—" if s.default is None else _doc_code(_display_default(s.default))
                note = (" <em>（高级）</em>" if zh else " <em>(advanced)</em>") if s.advanced else ""
                kind = " | ".join(_doc_code(c) for c in s.choices) if s.choices else s.kind
                description = _doc_text(s.help_zh if zh else s.help)
                rows.append((_doc_code(s.name), kind, default, description + note))
            lines += _doc_table(headers, (26, 10, 18, 46), rows)
    lines += ["", '<a id="command-line"></a>', "",
              "## J. 命令行参数" if zh else "## J. Command-Line Flags", "",
              ("以下选项用于 `python -m sash.server`，也可传给 `bash start.sh`。以下示例均通过 `start.sh` 启动。"
               if zh else "These flags work with `python -m sash.server` and can also be passed to `bash start.sh`. The examples below all use `start.sh`."), ""]
    lines += _DOC_STARTUP_EXAMPLES[lang].strip().splitlines()
    lines += ["", "### 参数列表" if zh else "### Flag Reference", ""]
    cli_headers = ("参数", "默认值", "说明") if zh else ("Flag", "Default", "Description")
    rows = [(_doc_code(flag), _doc_code(default), _doc_text(zh_help if zh else en_help))
            for flag, default, en_help, zh_help in _DOC_CLI_FLAGS]
    lines += _doc_table(cli_headers, (30, 24, 46), rows)
    return "\n".join(lines) + "\n"


def _doc_table(headers, widths, rows) -> list[str]:
    # Width attributes and soft breaks provide a fallback on Markdown hosts
    # that strip inline CSS; fixed layout keeps local previews consistent.
    lines = ['<table width="100%" style="display: table; width: 100%; table-layout: fixed;">',
             "  <thead>", "    <tr>"]
    for label, width in zip(headers, widths):
        lines.append(f'      <th width="{width}%" align="left" scope="col">{label}</th>')
    lines += ["    </tr>", "  </thead>", "  <tbody>"]
    for row in rows:
        lines.append("    <tr>")
        for cell in row:
            lines.append('      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">'
                         f'{cell}</td>')
        lines.append("    </tr>")
    return lines + ["  </tbody>", "</table>"]


def _doc_text(value: str) -> str:
    # <wbr> adds a visual break opportunity without changing copied text.
    return escape(value).replace("_", "_<wbr>").replace("/", "/<wbr>")


def _doc_code(value: str) -> str:
    return ('<code style="white-space: normal; overflow-wrap: anywhere;">'
            f'{_doc_text(value)}</code>')


def _display_default(value: str) -> str:
    try:
        return Path(value).relative_to(ROOT).as_posix()
    except ValueError:
        return value


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate the configuration reference as Markdown.")
    parser.add_argument("--lang", choices=("en", "zh-CN"), default="en",
                        help="Documentation language (default: en).")
    args = parser.parse_args()
    sys.stdout.buffer.write(markdown(args.lang).encode("utf-8"))
