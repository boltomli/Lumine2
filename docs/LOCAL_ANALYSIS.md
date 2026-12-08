# Lumine 2 本地环境与平台分析（arm64 macOS 排除）

> 整理自本机实测 + 代码/文档静态分析。结论：本机（Windows 11 x64 + RTX 4050 Laptop）**环境可装、模型不能跑**（显存 6 GB < 所需约 13.1–14.1 GB）；**arm64 macOS 不支持**。

## 1. 本机实际配置

| 项目 | 值 |
|---|---|
| OS | Windows 11 x64 |
| GPU | NVIDIA GeForce RTX 4050 Laptop（Ada SM89，compute capability **8.9**） |
| VRAM | 约 **6 GB**（6141 MiB） |
| 系统 Python | 只有 3.12（无 python3.13） |
| uv | 0.13.13 可用 |
| 可用系统内存 | 约 20.8 GB |

官方要求（`README.md`、`server/docs/INSTALL.md`）：Server 仅支持 Linux x86_64（含 WSL2）或 Windows x64；Python 3.13；GPU 为 NVIDIA RTX 50 系列（SM120）、H100（SM90）或 RTX 40 系列（SM89）；≥16 GB VRAM（默认 128K 上下文峰值约 13.1–14.1 GB）。Client 仅支持 Windows / Linux。

## 2. 已完成的本地环境搭建（uv + 官方 install.ps1 流程）

本机没有 PowerShell 环境，故按 `server/install.ps1` 的步骤手动重做：

1. `uv venv --python 3.13 .venv-windows`（在 `server/` 下）→ Python 3.13.18。
2. 装 CUDA torch（必须用 cu130 索引，否则 uv 会解析成 `+cpu` 版本，CUDA 不可用）：
   `uv pip install --python .venv-windows/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu130 'torch==2.12.0+cu130' 'torchvision==0.27.0+cu130'`
3. 装 sash 本体及依赖：`uv pip install --python .venv-windows/Scripts/python.exe --editable .`（Windows 路径：triton-windows、nvidia-cutlass-dsl[cu13]、apache-tvm-ffi、cuda-bindings；无 flash-attn/causal-conv1d）。
4. 验证（venv 内）：
   - `torch.cuda.is_available()` → True；检测到 RTX 4050，CC 8.9；
   - `python -m sash.check_install --smoke` → 通过（`gpu_smoke` 通过、`paged_fp8_triton_prefill_smoke` 通过；`sm120_fmha` 因 SM89 跳过）；
   - arch profile：`generic`（capability 8.9）、kv backend `paged_fp8`；
   - `--verify-warmup` 需 `MODEL_PATH`（模型目录）。

## 3. 阻塞：本机显存不足，模型跑不动

- 模型权重（Lumine2 / Lumine2-EN，HF）约 **19.3 GB**（4 个 shard，每个约 4.4–5.0 GB），需 `hf download LumineResearch/Lumine2 --local-dir <dir>` 后置 `MODEL_PATH`。
- 官方峰值 VRAM 约 **13.1–14.1 GB**（默认 128K 上下文；文档建议 ≥16 GB）。
- 本机只有 **6 GB**，任何方式都装不下。

## 4. arm64 macOS：不支持

证据：官方支持仅 Linux x86_64 / Windows x64；Client 对非 win32/linux 直接抛 `RuntimeError`；`triton`、`flash-attn`、`causal-conv1d`、`nvidia-cutlass-dsl` 在 PyPI 均无 macOS/darwin wheel；引擎全程 CUDA（`.cu`/`.cpp` 内核需 nvcc、`torch.cuda`、CUDA graphs）；arch_profile 无 arm64 路径；Apple Silicon 无 NVIDIA GPU。

## 5. “内存交换 / 量化”的重新结论

- **内存交换**：引擎只有一处下溢——`PINNED_EMBED_OFFLOAD=1` 将 embed_tokens（约 2 GB）零拷贝留主机锁页内存（`server/sash/engine.py` `load_weights`）。其余权重/KV 仍全在 GPU。最多省 ~2 GB，6 GB 仍不够。
- **量化**：模型权重已是 FP8（`fp8_quant_w`，权重 dtype `float8_e4m3fn`）；KV cache 默认 fp8（`KV_CACHE_DTYPE=bf16` 是精度更高、显存加倍的选项）。没有 int4/int8 等更低比特率选项。

可用的调优：MAX_LEN 减小（如 32768）减小 KV 缓存；PINNED_EMBED_OFFLOAD=1 省 ~2 GB。

## 一句话结论

本地需 ≥16 GB（建议 24 GB）的 NVIDIA GPU（SM89/SM120/SM90）+ Python 3.13 + CUDA 13 环境；arm64 macOS 完全不支持。
