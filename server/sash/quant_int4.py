"""Affine int4 weight quantization in the MLX safetensors layout.

The shipped Lumine2 checkpoint stores 9.653 B parameters in BF16 (19.31 GB).
SASH serves it as FP8, which still needs 8.0–9.9 GiB of VRAM — more than a 6 GB
consumer card has. This module produces the 4-bit artifact that the int4 kernels
(`sash.kernels.int4_gemm`) and the pinned-host embed/lm_head path consume, and
answers "does this fit?" for a given checkpoint and context length without
loading a single GPU tensor.

Format (bit-compatible with `mlx.core.quantize(..., group_size=64, bits=4)`):

* `w = q * scale + bias`, `q ∈ [0, 15]`, computed in FP32.
* One `(scale, bias)` pair per row and per group of 64 consecutive columns,
  stored as BF16 under `<module>.scales` / `<module>.biases`.
* Eight consecutive 4-bit codes are packed LSB-first into one `U32` word:
  element `i` of the group occupies bits `[4i, 4i+4)`.  The packed matrix keeps
  the source name (`<module>.weight`) with shape `[rows, cols // 8]`.
* Every other tensor (norms, conv1d, biases, rotary buffers) stays BF16
  verbatim, so only dense 2-D `.weight` matrices change precision.

Two consumers share one artifact: the CUDA int4 path in this repository and
`mlx-vlm` on Apple Silicon.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import torch

GROUP_SIZE = 64
BITS = 4
LEVELS = (1 << BITS) - 1        # 15
PACK = 32 // BITS               # 8 codes per U32 word
QUANTIZATION_KEY = "sash_quantization"

# safetensors dtype names this module reads and writes.
_ITEM_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4}
_TORCH_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
# Checkpoint files copied next to the converted shards.
_COPY_FILES = (
    "tokenizer.json", "tokenizer_config.json", "processor_config.json",
    "preprocessor_config.json", "chat_template.jinja", "generation_config.json",
    "special_tokens_map.json", "vocab.json", "merges.txt",
)


# ── packing ───────────────────────────────────────────────────────────────────
def dense_weight(name: str, shape) -> bool:
    """True for a 2-D `.weight` matrix: the FP8 path quantizes all of them."""
    return name.endswith(".weight") and len(shape) == 2


# Tensors the engine reads as dense tables rather than matmul weights. The
# vision position table is interpolated per frame, so it stays BF16: quantizing it
# buys ~5 MiB and costs spatial precision.
_DENSE_TABLES = ("pos_embed.weight",)


def quantizable(name: str, shape) -> bool:
    """True iff this tensor is a dense 2-D weight whose K divides into groups."""
    if not name.endswith(".weight") or len(shape) != 2:
        return False
    if name.endswith(_DENSE_TABLES):
        return False
    cols = int(shape[1])
    return cols % GROUP_SIZE == 0 and cols % PACK == 0 and cols > 0


def pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """[rows, cols] codes in [0, 15] → [rows, cols // 8] U32, LSB-first."""
    if codes.ndim != 2 or codes.shape[1] % PACK:
        raise ValueError(f"pack_nibbles needs [rows, cols%{PACK}==0], got {tuple(codes.shape)}")
    if codes.numel() and (codes.min() < 0 or codes.max() > LEVELS):
        raise ValueError("pack_nibbles received a code outside [0, 15]")
    rows, cols = codes.shape
    grouped = codes.to(torch.int64).reshape(rows, cols // PACK, PACK)
    shifts = torch.arange(0, 32, BITS, dtype=torch.int64, device=codes.device)
    words = (grouped << shifts).sum(-1)
    return (words & 0xFFFFFFFF).to(torch.uint32)


def unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """[rows, cols // 8] U32 → [rows, cols] codes in [0, 15] (uint8)."""
    if packed.ndim != 2 or packed.dtype != torch.uint32:
        raise ValueError(f"unpack_nibbles needs a 2-D U32 tensor, got {packed.dtype} {tuple(packed.shape)}")
    rows, words = packed.shape
    raw = packed.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(0, 32, BITS, dtype=torch.int64, device=packed.device)
    codes = (raw.unsqueeze(-1) >> shifts) & LEVELS
    return codes.reshape(rows, words * PACK).to(torch.uint8)


# ── quantization ──────────────────────────────────────────────────────────────
def quantize_int4(weight: torch.Tensor, group_size: int = GROUP_SIZE):
    """Quantize one [rows, cols] matrix. Returns (packed U32, scales BF16, biases BF16).

    A constant group (max == min) gets `scale = 0`, so dequantization returns the
    group's value exactly: `q * 0 + bias`.
    """
    if weight.ndim != 2:
        raise ValueError(f"quantize_int4 expects a 2-D matrix, got {tuple(weight.shape)}")
    rows, cols = weight.shape
    if cols % group_size or group_size % PACK:
        raise ValueError(f"columns ({cols}) must be a multiple of group_size ({group_size}), "
                         f"which must itself be a multiple of {PACK}")
    w = weight.detach().to(device="cpu", dtype=torch.float32).reshape(rows, cols // group_size, group_size)
    low = w.amin(dim=-1, keepdim=True)
    high = w.amax(dim=-1, keepdim=True)
    scale = (high - low) / LEVELS
    nonzero = scale > 0
    q = torch.round((w - low) / torch.where(nonzero, scale, torch.ones_like(scale)))
    codes = q.clamp_(0, LEVELS).reshape(rows, cols).to(torch.int64)
    packed = pack_nibbles(codes)
    return (packed,
            scale.squeeze(-1).to(torch.bfloat16),
            low.squeeze(-1).to(torch.bfloat16))


def dequantize_int4(packed: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor,
                    group_size: int = GROUP_SIZE, dtype=torch.bfloat16) -> torch.Tensor:
    """Inverse of `quantize_int4`, computed in FP32 and cast to `dtype`."""
    codes = unpack_nibbles(packed).to(torch.float32)
    rows, cols = codes.shape
    if scales.shape != (rows, cols // group_size) or biases.shape != scales.shape:
        raise ValueError(f"scale/bias shape {tuple(scales.shape)} does not match "
                         f"{cols} columns grouped by {group_size}")
    s = scales.to(torch.float32).repeat_interleave(group_size, dim=1)
    b = biases.to(torch.float32).repeat_interleave(group_size, dim=1)
    return (codes * s + b).to(dtype)


def relative_l2(reference: torch.Tensor, actual: torch.Tensor) -> float:
    ref = reference.to(torch.float32)
    diff = ref - actual.to(torch.float32)
    denom = torch.linalg.vector_norm(ref)
    return float(torch.linalg.vector_norm(diff) / denom) if float(denom) else 0.0


# ── loading, as `engine.load_weights()` consumes it ──────────────────────────
def load_int4_triple(read, key: str, device=None):
    """Load one ``<module>.weight`` matrix as a device int4 triple.

    ``read`` is any ``name -> torch.Tensor`` callable (``engine._Checkpoint``, a
    plain dict). This plays the role ``engine.fp8_quant_w()`` plays for the FP8
    path: it returns what the int4 GEMM consumes directly, with no intermediate
    FP8 or BF16 copy of the matrix.
    """
    module = key[: -len(".weight")] if key.endswith(".weight") else key
    packed = read(key)
    if packed.dtype == torch.int32:
        packed = packed.view(torch.uint32)
    if packed.dtype != torch.uint32:
        raise ValueError(f"{key}: expected packed U32 int4 weights, got {packed.dtype} "
                         f"(convert the checkpoint with `python -m sash.quant_int4 convert`)")
    scales = read(module + ".scales").to(torch.bfloat16)
    biases = read(module + ".biases").to(torch.bfloat16)
    rows, words = packed.shape
    if scales.shape != (rows, words * PACK // GROUP_SIZE) or biases.shape != scales.shape:
        raise ValueError(f"{key}: scales {tuple(scales.shape)} do not match packed "
                         f"{tuple(packed.shape)} at group {GROUP_SIZE}")
    if device is None:
        return packed.contiguous(), scales.contiguous(), biases.contiguous()
    return (packed.to(device).contiguous(), scales.to(device).contiguous(),
            biases.to(device).contiguous())


def cat_int4_rows(triples):
    """Row-wise concatenation, matching how `load_weights` fuses q/k/v, gate/up, in_proj."""
    if not triples:
        raise ValueError("cat_int4_rows needs at least one triple")
    return tuple(torch.cat(parts, dim=0) for parts in zip(*triples, strict=True))


# ── safetensors plumbing (streaming, no full-tensor residency) ────────────────
def _read_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(size))
    header.pop("__metadata__", None)
    return 8 + size, header


def _write_header(handle, header: dict, offsets: dict) -> int:
    body = {}
    for name, (dtype, shape) in header.items():
        start, end = offsets[name]
        body[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, end]}
    encoded = json.dumps(body, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    handle.write(struct.pack("<Q", len(encoded)))
    handle.write(encoded)
    return handle.tell()


def _raw_bytes(tensor: torch.Tensor) -> bytes:
    t = tensor.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    elif t.dtype == torch.uint32:
        t = t.view(torch.int32)
    return t.numpy().tobytes()


def _read_block(handle, base: int, entry: dict, row: int, rows: int, width: int,
                dtype: torch.dtype) -> torch.Tensor:
    """Read one row block of a source matrix as `dtype` (16-bit types via int16)."""
    item = 2 if dtype in (torch.bfloat16, torch.float16) else 4
    handle.seek(base + entry["data_offsets"][0] + row * width * item)
    raw = handle.read(rows * width * item)
    if len(raw) != rows * width * item:
        raise EOFError("Truncated tensor data in source shard")
    # Torch has no bfloat16 buffer format; label the bytes int16 and reinterpret.
    buffer = bytearray(raw)
    array = torch.frombuffer(buffer, dtype=torch.int16 if item == 2 else torch.float32)
    return array.view(dtype).reshape(rows, width)


def _shard_plan(header: dict, *, drop_mtp: bool, quantize_vision: bool):
    """Map each source tensor to its output tensors: name -> {out_name: (dtype, shape)}."""
    plan, dropped = {}, []
    for name, entry in header.items():
        shape = tuple(entry["shape"])
        if drop_mtp and name.startswith("mtp."):
            dropped.append(name)
            continue
        quantize = (quantizable(name, shape)
                    and (quantize_vision or not name.startswith("model.visual.")))
        if quantize:
            if entry["dtype"] != "BF16":
                raise ValueError(f"{name}: int4 conversion needs BF16 source, found {entry['dtype']}")
            rows, cols = shape
            module = name[: -len(".weight")]
            plan[name] = {
                name: ("U32", (rows, cols // PACK)),
                module + ".scales": ("BF16", (rows, cols // GROUP_SIZE)),
                module + ".biases": ("BF16", (rows, cols // GROUP_SIZE)),
            }
        else:
            plan[name] = {name: (entry["dtype"], shape)}
    return plan, dropped


def _convert_shard(src: Path, dst: Path, *, block_bytes: int, drop_mtp: bool,
                   quantize_vision: bool, worst: list) -> tuple[list[str], int, int, int]:
    """Stream one shard. Returns (output names, output bytes, quantized count, dropped count)."""
    base, header = _read_header(src)
    plan, dropped = _shard_plan(header, drop_mtp=drop_mtp, quantize_vision=quantize_vision)
    out_header, offsets, cursor = {}, {}, 0
    for source_name, outputs in plan.items():
        for name, (dtype, shape) in outputs.items():
            elements = math.prod(shape) if shape else 1
            size = elements * _ITEM_BYTES[dtype]
            out_header[name] = (dtype, shape)
            offsets[name] = (cursor, cursor + size)
            cursor += size
    with src.open("rb") as reader, dst.open("w+b") as writer:
        data_start = _write_header(writer, out_header, offsets)
        writer.truncate(data_start + cursor)
        quantized = 0
        for source_name, entry in header.items():
            if source_name in dropped:
                continue
            outputs = plan[source_name]
            shape = tuple(entry["shape"])
            if len(outputs) == 1 and source_name in outputs:
                writer.seek(data_start + offsets[source_name][0])
                length = entry["data_offsets"][1] - entry["data_offsets"][0]
                reader.seek(base + entry["data_offsets"][0])
                remaining = length
                while remaining:
                    chunk = reader.read(min(remaining, block_bytes))
                    if not chunk:
                        raise EOFError("Truncated tensor data in source shard")
                    writer.write(chunk)
                    remaining -= len(chunk)
                continue
            rows, cols = shape
            module = source_name[: -len(".weight")]
            names = (source_name, module + ".scales", module + ".biases")
            item = _ITEM_BYTES[entry["dtype"]]
            rows_per_block = max(1, min(rows, block_bytes // (cols * item)))
            sample_error = None
            for row in range(0, rows, rows_per_block):
                count = min(rows_per_block, rows - row)
                block = _read_block(reader, base, entry, row, count, cols,
                                    _TORCH_DTYPES[entry["dtype"]])
                packed, scales, biases = quantize_int4(block)
                if sample_error is None:
                    restored = dequantize_int4(packed[:1], scales[:1], biases[:1])
                    sample_error = relative_l2(block[:1], restored)
                    worst.append((sample_error, source_name))
                for name, tensor in zip(names, (packed, scales, biases), strict=True):
                    writer.seek(data_start + offsets[name][0] + row * _row_stride(out_header[name]))
                    writer.write(_raw_bytes(tensor))
            quantized += 1
        writer.flush()
        writer.seek(0)
    return list(out_header), cursor, quantized, len(dropped)


def _row_stride(spec: tuple[str, tuple[int, ...]]) -> int:
    dtype, shape = spec
    return (shape[1] if len(shape) > 1 else 1) * _ITEM_BYTES[dtype]


def convert_checkpoint(src, dst, *, block_bytes: int = 8 << 20, drop_mtp: bool = False,
                       quantize_vision: bool = True, log=print) -> dict:
    """Convert a BF16 checkpoint directory into the int4 artifact.

    Streams one row block at a time, so peak host memory stays at `block_bytes`
    (plus the output header). The destination is published atomically.
    """
    src, dst = Path(src), Path(dst)
    if not (src / "config.json").is_file():
        raise FileNotFoundError(f"{src} does not look like a checkpoint directory")
    if dst.exists() and (src.resolve() == dst.resolve()):
        raise ValueError("source and destination directories must differ")
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise ValueError(f"{dst} must be absent or an empty directory")

    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards in {src}")
    index_path = src / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else None

    dst.parent.mkdir(parents=True, exist_ok=True)
    worst: list[tuple[float, str]] = []
    weight_map: dict[str, str] = {}
    total = quantized = dropped_total = 0
    with tempfile.TemporaryDirectory(dir=dst.parent) as staging_dir:
        staging = Path(staging_dir)
        for shard in shards:
            names, size, count, dropped = _convert_shard(
                shard, staging / shard.name, block_bytes=block_bytes,
                drop_mtp=drop_mtp, quantize_vision=quantize_vision, worst=worst)
            weight_map.update(dict.fromkeys(names, shard.name))
            total += size
            quantized += count
            dropped_total += dropped
            log(f"{shard.name}: {size / 2**20:8.1f} MiB, {count:3d} matrices int4, {dropped:3d} tensors dropped")
        for name in _COPY_FILES:
            if (src / name).is_file():
                shutil.copyfile(src / name, staging / name)
        config = json.loads((src / "config.json").read_text(encoding="utf-8"))
        quant = {"group_size": GROUP_SIZE, "bits": BITS, "mode": "affine"}
        config["quantization"] = dict(quant)
        config["quantization_config"] = dict(quant)
        config[QUANTIZATION_KEY] = dict(quant, packing="lsb_first", dropped_mtp=drop_mtp)
        (staging / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (staging / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}), encoding="utf-8")
        staging.rename(dst)

    worst.sort(reverse=True)
    return {
        "destination": str(dst),
        "weight_bytes": total,
        "tensors": len(weight_map),
        "matrices_int4": quantized,
        "dropped_mtp_tensors": dropped_total,
        "worst_relative_l2": worst[0][0] if worst else 0.0,
        "worst_tensor": worst[0][1] if worst else "",
    }


# ── "does it fit?" ledger ─────────────────────────────────────────────────────
_BUCKETS = ("embed", "lm_head", "trunk", "mtp", "vision", "other")


def _bucket(name: str) -> str:
    if name == "model.language_model.embed_tokens.weight":
        return "embed"
    if name == "lm_head.weight":
        return "lm_head"
    if name.startswith("mtp."):
        return "mtp"
    if name.startswith("model.visual."):
        return "vision"
    if name.startswith("model.language_model.layers."):
        return "trunk"
    return "other"


def _quantized_bytes(elements: int) -> float:
    """int4 payload plus one BF16 (scale, bias) pair per 64 weights."""
    groups = elements / GROUP_SIZE
    return elements * BITS / 8 + groups * 4


def plan_checkpoint(model_path, *, max_len: int = 8192, kv_dtype: str = "fp8",
                    vram_mib: int | None = None, drop_mtp: bool = False,
                    embed_host: bool = False, lm_head_host: bool = False) -> dict:
    """Estimate resident VRAM for BF16 / FP8 / int4 serving of one checkpoint."""
    model_path = Path(model_path)
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if "quantization" in config:
            raise ValueError("This checkpoint is already quantized; point --model-path at the BF16 original")
        shards = sorted({str(model_path / name) for name in index["weight_map"].values()})
    else:
        shards = sorted(str(p) for p in model_path.glob("*.safetensors"))

    totals = {bucket: {"bf16": 0.0, "fp8": 0.0, "int4": 0.0, "elements": 0} for bucket in _BUCKETS}
    for shard in shards:
        _, header = _read_header(Path(shard))
        for name, entry in header.items():
            shape = tuple(entry["shape"])
            elements = math.prod(shape) if shape else 1
            key = _bucket(name)
            bucket = totals[key]
            item = _ITEM_BYTES[entry["dtype"]]
            bucket["elements"] += elements
            bucket["bf16"] += elements * item
            # Resident FP8 as engine.load_weights() actually builds it: embed stays
            # BF16, every dense 2-D matrix is FP8, norms/scalars stay BF16.
            dense_fp8 = dense_weight(name, shape)
            dense_int4 = quantizable(name, shape)
            if key == "embed":
                bucket["fp8"] += 0.0 if embed_host else elements * 2
            elif key == "lm_head":
                bucket["fp8"] += 0.0 if lm_head_host else (elements if dense_fp8 else elements * item)
            elif drop_mtp and key == "mtp":
                continue
            else:
                bucket["fp8"] += elements if dense_fp8 else elements * item
            if drop_mtp and key == "mtp":
                continue
            if dense_int4:
                bucket["int4"] += _quantized_bytes(elements)
            else:
                bucket["int4"] += elements * item

    layers = text.get("layer_types") or []
    attention_layers = sum(1 for kind in layers if kind == "full_attention") or int(text.get("num_hidden_layers", 0))
    kv_heads = int(text.get("num_key_value_heads", 1))
    head_dim = int(text.get("head_dim", text.get("hidden_size", 0) // max(1, text.get("num_attention_heads", 1))))
    kv_item = 2 if kv_dtype == "bf16" else 1
    kv_per_token = attention_layers * 2 * kv_heads * head_dim * kv_item
    recurrent = (sum(1 for kind in layers if kind == "linear_attention")
                 * int(text.get("linear_num_value_heads", 0))
                 * int(text.get("linear_key_head_dim", 0))
                 * int(text.get("linear_value_head_dim", 0)) * 2)

    for bucket_name, zero in (("embed", embed_host), ("lm_head", lm_head_host)):
        if zero:
            totals[bucket_name]["int4"] = 0.0
    return {
        "model_path": str(model_path),
        "buckets": totals,
        "kv_bytes_per_token": kv_per_token,
        "kv_bytes": kv_per_token * max_len,
        "recurrent_bytes": recurrent,
        "max_len": max_len,
        "kv_dtype": kv_dtype,
        "vram_mib": vram_mib,
        "drop_mtp": drop_mtp,
        "embed_host": embed_host,
        "lm_head_host": lm_head_host,
    }


def format_plan(plan: dict, *, overhead_mib: float = 600.0) -> str:
    """Render `plan_checkpoint` as a table with a per-configuration verdict."""
    mib = 2 ** 20
    lines = [f"{'bucket':10s} {'BF16':>10s} {'FP8':>10s} {'int4':>10s}"]
    for bucket, values in plan["buckets"].items():
        lines.append(f"{bucket:10s} {values['bf16'] / mib:10.1f} {values['fp8'] / mib:10.1f} "
                     f"{values['int4'] / mib:10.1f}")
    weights = {key: sum(values[key] for values in plan["buckets"].values()) / mib
               for key in ("bf16", "fp8", "int4")}
    lines.append(f"{'weights':10s} {weights['bf16']:10.1f} {weights['fp8']:10.1f} {weights['int4']:10.1f}")
    lines.append("")
    lines.append(f"KV cache: {plan['kv_bytes_per_token']} B/token, {plan['max_len']} tokens "
                 f"({plan['kv_dtype']}) -> {plan['kv_bytes'] / mib:.1f} MiB")
    lines.append(f"recurrent state (GDN): {plan['recurrent_bytes'] / mib:.1f} MiB")
    total = {key: weights[key] + plan["kv_bytes"] / mib + plan["recurrent_bytes"] / mib + overhead_mib
             for key in weights}
    lines.append(f"activations/graphs/context overhead assumed: {overhead_mib:.0f} MiB")
    lines.append("")
    for key, label in (("fp8", "FP8 weights (current engine)"), ("int4", "int4 weights (this artifact)")):
        verdict = ""
        if plan["vram_mib"]:
            fits = total[key] <= plan["vram_mib"]
            verdict = f"  {'FITS' if fits else 'DOES NOT FIT'} {plan['vram_mib']} MiB"
        lines.append(f"{label:30s} ~ {total[key]:8.1f} MiB{verdict}")
    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────
def _cmd_plan(args) -> int:
    vram = args.vram_mib
    if vram is None and torch.cuda.is_available():
        vram = int(torch.cuda.get_device_properties(0).total_memory / 2**20)
    plan = plan_checkpoint(args.model_path, max_len=args.ctx, kv_dtype=args.kv_dtype,
                           vram_mib=vram, drop_mtp=args.drop_mtp,
                           embed_host=args.embed_host, lm_head_host=args.lm_head_host)
    if args.json:
        print(json.dumps(plan, indent=2))
    else:
        print(format_plan(plan))
    return 0


def _cmd_convert(args) -> int:
    report = convert_checkpoint(args.source, args.destination, drop_mtp=args.drop_mtp,
                                quantize_vision=not args.no_vision,
                                block_bytes=args.block_mib << 20)
    print(json.dumps(report, indent=2))
    if report["worst_relative_l2"] > args.max_error:
        print(f"WARNING: worst relative L2 {report['worst_relative_l2']:.4f} exceeds "
              f"--max-error {args.max_error:.4f} on {report['worst_tensor']}", file=sys.stderr)
        return 1
    return 0


def _cmd_selftest(args) -> int:
    torch.manual_seed(args.seed)
    matrix = torch.randn(args.rows, args.cols, dtype=torch.bfloat16) * 0.05
    packed, scales, biases = quantize_int4(matrix)
    restored = dequantize_int4(packed, scales, biases)
    error = relative_l2(matrix, restored)
    rebuilt = unpack_nibbles(packed)
    assert rebuilt.shape == matrix.shape
    round_trip = quantize_int4(dequantize_int4(packed, scales, biases, dtype=torch.float32))
    assert torch.equal(packed, round_trip[0]), "packing is not idempotent across a dequantize"
    print(json.dumps({"rows": args.rows, "cols": args.cols, "relative_l2": error,
                      "packed_bytes": packed.numel() * 4,
                      "bf16_bytes": matrix.numel() * 2}))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="estimate resident VRAM for BF16 / FP8 / int4 serving")
    plan.add_argument("--model-path", required=True)
    plan.add_argument("--ctx", type=int, default=8192)
    plan.add_argument("--kv-dtype", choices=("fp8", "bf16"), default="fp8")
    plan.add_argument("--vram-mib", type=int, default=None, help="budget to test (default: first GPU)")
    plan.add_argument("--drop-mtp", action="store_true")
    plan.add_argument("--embed-host", action="store_true", help="assume embed_tokens lives in pinned host RAM")
    plan.add_argument("--lm-head-host", action="store_true")
    plan.add_argument("--json", action="store_true")
    plan.set_defaults(run=_cmd_plan)

    convert = sub.add_parser("convert", help="write the int4 artifact for a BF16 checkpoint")
    convert.add_argument("source")
    convert.add_argument("destination")
    convert.add_argument("--drop-mtp", action="store_true", help="omit the CUDA speculative-draft head")
    convert.add_argument("--no-vision", action="store_true", help="keep the vision tower in BF16")
    convert.add_argument("--block-mib", type=int, default=8, help="row-block size streamed through RAM")
    convert.add_argument("--max-error", type=float, default=0.35,
                         help="fail if a sampled row's relative L2 exceeds this")
    convert.set_defaults(run=_cmd_convert)

    selftest = sub.add_parser("selftest", help="quantize/dequantize one random matrix on CPU")
    selftest.add_argument("--rows", type=int, default=512)
    selftest.add_argument("--cols", type=int, default=4096)
    selftest.add_argument("--seed", type=int, default=0)
    selftest.set_defaults(run=_cmd_selftest)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
