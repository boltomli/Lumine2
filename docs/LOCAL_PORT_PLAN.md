# Lumine2 本地化改造方案：内存受限运行 + macOS 支持

> 承接 [`LOCAL_ANALYSIS.md`](LOCAL_ANALYSIS.md) 的结论（本机 RTX 4050 Laptop 6 GB 装不下、arm64 macOS 不支持）。
> 本文给出**可执行的改造路线**：每条路线的设计、逐文件改动点、峰值内存、预期延迟、工期与风险。
> macOS 部分基于公开的 `mlx` / `mlx-vlm` 文档与本仓库代码做可行性分析，未在本机实测（无 Apple Silicon 设备）。
>
> 所有数字来自：HF 权重 header 实测（`LumineResearch/Lumine2@64536d0`，775 个张量）、本仓库代码静态分析，以及在本机 RTX 4050 上的 `plan` / `bench_int4_memory.py` 实测。

---

## 0. 结论（TL;DR）

> **状态（本次已落地）**：int4 量化器、int4 GEMM kernel、`embed_tokens`/`lm_head` 主机驻留、
> `plan`/`convert`/`--int4-smoke`/bench 均已实现并在本机 RTX 4050 上实测通过，
> 详见 [`server/docs/INT4.md`](../server/docs/INT4.md)。**实测峰值 4805.6 MiB（含 ViT 与输出头）确实装得下 6 GB**，
> 但一次动作 **2.4 s**（达不到实时）。引擎接线也已完成：`WEIGHT_QUANT=int4` 走
> `_load_weights_int4` + `fp8w_bf16a_gemm` 三分支 shim + BF16 prefill，`tests/test_int4_engine.py`
> 用自建 2 层小模型验过加载/`_embed`/真实 GEMM。仍未接线：`MTP_ENABLED=0`、
> `LM_HEAD_HOST_OFFLOAD`、`TP_SIZE=2`（启动即报错，不会静默回退）。

| 目标 | 可行路径 | 结论 |
|---|---|---|
| 6 GB 显存跑起来（离线可用） | **int4 W4A16 改造**（唯一自洽方案，需新写 int4 kernel） | 峰值 4.81 GiB（实测），可装下；延迟 **≈2.4 s/帧**（实测，**不能与游戏同卡共跑**） |
| 6 GB 显存 + 主机内存卸载 | **fp8 常驻主机 + 逐层 H2D 流式** | 峰值 ≈ 1 GiB；延迟 **40–60 s/帧**，只能做数据/回归验证 |
| 现有参数救急（不改代码） | `MAX_LEN` / `PINNED_EMBED_OFFLOAD` / `KV_CACHE_DTYPE` | **无效**：权重本身 fp8 就 8.0–9.9 GiB，KV 不是瓶颈 |
| Mac（Apple Silicon） | **新增 MLX 后端（`apple_backend.py` + `apple_server.py`）**，Windows 客户端 + Mac 服务端 | 后端只依赖 protocol/tokenizer，不碰 CUDA 引擎；4-bit 权重 ≈5.4 GB；BF16 常驻需 ≥64 GB 统一内存；单帧预计数十秒级（需在 M 系列上实测） |
| Mac 上跑原 SASH 引擎（MPS） | 不推荐 | Triton / CuTeDSL / FP8 / CUDA Graph / FA 内核全链路依赖 CUDA，等于重写 |
| Mac 当客户端（采集 + 输入） | 不建议 | 该游戏无 macOS 原生版；正解是"Windows 管游戏、Mac 管模型" |

**零代码建议**：先用「客户端本机 + 模型服务器异地」跑通全流程（上游已支持，`MODEL_API_URL` 即可），再决定是投 int4 内核（本地）还是投 MLX 后端（Mac）。

---

## 1. 事实基线（实测账本）

### 1.1 权重账本（BF16 原始 checkpoint，19.31 GB / 9.653 B 参数 / 775 张量）

| 部分 | BF16 常驻 | FP8 常驻（引擎现状） | int4 g64（含 bf16 scale+bias） | 说明 |
|---|---:|---:|---:|---|
| `embed_tokens` [248320,4096] | 1940 MiB | 1940 MiB（**保持 BF16**） | 546 MiB | 可用 `PINNED_EMBED_OFFLOAD=1` 零拷贝留在主机锁页内存 |
| `lm_head` [248320,4096] | 1940 MiB | 970 MiB | 546 MiB | 动作语法稀疏头只需 ~475 行，可放主机 |
| trunk（32 层：24 GDN + 8 full-attn） | 13198 MiB | 6600 MiB | 3713 MiB | 单层 BF16 ≈ 400–417 MiB，FP8 ≈ 200–208 MiB，int4 ≈ 112–117 MiB |
| `mtp.*`（推测解码头，15 张量） | 464 MiB | 232 MiB | 131 MiB（可整体丢弃） | 上游**没有**关闭 MTP 的开关，丢弃需改代码 |
| `model.visual.*`（27 层 ViT） | 870 MiB | 437 MiB | 431 MiB（`linear_fc2` K=4304 不满足 64 对齐，保持 BF16） | 每帧只用一次，适合流式/主机驻留 |
| **合计** | 18412 MiB | **10179 MiB（9.94 GiB）** | **5366 MiB（5.24 GiB）** | |

> ink 参数换算：int4 载荷 **0.5625 B/权重**（4 bit 的 0.5 B 加上每 64 个权重一对 BF16 scale+bias 的 0.0625 B）。
> 上表由 `python -m sash.quant_int4 plan` 实测生成（只读 safetensors header）。

### 1.2 运行期账本

| 项 | 大小 | 依赖 |
|---|---|---|
| KV cache（fp8，仅 8 个 full-attn 层，4 KV 头 × 256 dim） | **16 KiB/token** → 8K=128 MiB；32K=512 MiB；128K=2048 MiB | `MAX_LEN`、`KV_CACHE_DTYPE` |
| GDN 循环状态（24 层 × 32×128×128 bf16） | ≈ 25 MiB（**与上下文长度无关**） | 固定 |
| MTP KV（`MTP_KV_LEN=16384` 条目） | ≈ 470 MiB | 见 `engine.py` 里 `MTP_KV_LEN` 的注释 |
| 激活 / 分块 prefill 缓冲（`PREFILL_CHUNK=2048`）/ CUDA graph 静态池 | ≈ 400–700 MiB | 形状相关 |

### 1.3 为什么 6 GB 上"调参"一定失败

- 现状最小常驻：`PINNED_EMBED_OFFLOAD=1` 也只能做到 **8236 MiB ≈ 8.04 GiB**（embed 已移出），仍比 6141 MiB 多出 ~2 GiB。
- KV 占比很小（8K 上下文仅 128 MiB），所以 `MAX_LEN=32768` 之类的调整**救不了**：`LOCAL_ANALYSIS.md` 把"减 MAX_LEN + 免 embed"当成主要手段，实际收益上限约 2 GB，结论方向正确但幅度需要修正为"权重位数问题，不是上下文问题"。
- 另外 Windows WDDM 还要占几百 MiB，且 6 GB 卡若同时跑游戏（Genshin 1080p 约 4–5 GB）模型侧最多剩 ~1 GB —— **任何方案都不可能边玩边推理**。

### 1.4 引擎的平台硬绑定（决定改造边界）

| 绑定 | 位置 | 影响 |
|---|---|---|
| `DEVICE = "cuda"`、`torch.cuda.set_device` | `server/sash/engine.py` 顶部常量 | 无 device 抽象层 |
| FP8 权重在加载期由 `fp8_quant_w()` 现算 | `engine.py`（`fp8_quant_w` / `load_weights`） | 换位宽 = 换整个 `load_weights` |
| decode 走 T=4 CUDA Graph + MTP Graph，**无 eager 回退** | `engine.py`（`GraphExecutor.setup_graph()` / `graph.replay()`） | 权重指针被图固化 → 任何"每步搬权重"的卸载都必须新增无图路径 |
| 自定义 kernel：Triton / CuTeDSL / `.cu` / FA2/FA3 / flash-attn | `server/sash/kernels/**` | macOS/CPU 无法复用 |
| 注意力后端三选一 `fa3 / fa2 / portable` | `kernels/attention_backend.py` | `portable` 是 Triton 实现，**不是** PyTorch MPS 后端，仍要求 CUDA |
| `arch_profile` 只有 `sm90 / sm120 / rocm / generic` | `kernels/arch_profile.py`（`resolve_arch_profile`） | 无 Apple 分支 |

---

## 2. 路线 A：内存受限运行

### A0. 现有参数（先做，成本≈0，但只能省 ~2 GB）

```bash
cd server
MODEL_PATH=/path/to/model \
MAX_LEN=8192 \
MTP_KV_LEN=2048 \
PINNED_EMBED_OFFLOAD=1 \
KV_CACHE_DTYPE=fp8 \
uv run python -m sash.server --port 8000
```

| 参数 | 位置 | 默认 | 效果 |
|---|---|---|---|
| `MAX_LEN` | `config.py`（`MAX_LEN`） | 131072 | KV：每 8K 省/用 128 MiB |
| `PINNED_EMBED_OFFLOAD` | `config.py`（`PINNED_EMBED_OFFLOAD`） | 0 | **-1940 MiB**，零拷贝、CUDA Graph 兼容 |
| `KV_CACHE_DTYPE` | `config.py`（`KV_CACHE_DTYPE`） | fp8 | bf16 会让 KV 翻倍，**不要开** |
| `MTP_KV_LEN` | `config.py`（`MTP_KV_LEN`） | 16384 | 最多省 ~470 MiB（会缩短免重置会话长度） |
| `UNIFIED_DECODE_GRAPH` | `config.py`（`UNIFIED_DECODE_GRAPH`） | SM90 才默认开 | 非 SM90 默认已关 |

合计 ≈ 8.04 GiB 常驻 → **仍然 OOM**。所以：A0 只是给 A1/A2 打底。

### A1. int4（W4A16）改造 —— 本地唯一实用路径

**目标峰值**（已实测，见下方“实测”）：int4 trunk + int4 lm_head + 丢弃 MTP + int4 ViT + embed 主机驻留 + `MAX_LEN=8192`：

```
3713 (trunk) + 546 (lm_head) + 431 (vit) + 0 (embed, 主机) + 128 (KV 8K) + ~600 (激活/图/上下文) ≈ 5.3 GiB
```
- `lm_head` 放主机锁页内存 + 语法稀疏头按需 gather（-546 MiB），或 `embed` 放主机（-546 MiB），
  各自可再多省 0.53 GiB；两者同时做 + 丢 MTP 后，32K 上下文也能装（`plan` 报 5280.5 MiB）。
- **int4 可以继续复用 CUDA Graph**：权重格式固定、只换 kernel，指针不变；A2 的"每步搬权重"不行（见 A2）。

**实测（RTX 4050 Laptop 6141 MiB，桌面已占 ~1.06 GiB）**：

| 项 | 值 |
|---|---:|
| trunk / ViT / 输出头 / KV(8K fp8) | 3711.4 / 404.0 / 545.6 / 128.0 MiB |
| **峰值分配** | **4805.6 MiB（装得下）** |
| decode 单 token（trunk） | **35.3 ms / 110 GB/s**（调优后；调优前 78–92 ms / 42–50 GB/s） |
| decode 再加全量输出头 / 语法稀疏头 | +5.5 ms / +0.06 ms |
| 880 token 预填充 | 1.0–1.4 s（计算受限：11.3 TFLOPS） |
| ViT（220 merged token） | 12.3 ms |
| **一次动作（24 token）** | **≈ 2.4 s**（调优前 3.6 s） |

调优关键（详见 `server/docs/INT4.md` 的 A/B 记录）：用只读 kernel 测出同一布局的
**32 B/行 只有 59 GB/s、128 B/行 能到 185 GB/s** —— 瓶颈是"部分 cache line 的请求速率"，不是 DRAM 带宽。
因此把 `BLOCK_K` 从 64 加到 128（一个 tile 含 2 个量化组），并把"把 scale 提出点积"的写法换回
"解量化到 BF16 再点积"（实测 affine 几乎零成本，反而让宽 tile 可行）：53 GB/s → 97–118 GB/s。
剩余空间（123 GB/s vs 只读 185 GB/s）实测分布：nibble 展开只占 ~5%（换成 interleave 或干脆不解包都只差几 %），
**~30% 在带转置 B 操作数的 tensor-core 点积上**。所以下一步收益在点积侧（GEMV 化解码、N 方向 split-K、更宽的累加器），
而不是更快的解包器。

**验收方式**：`python -m sash.quant_int4 plan` → `convert` → `python -m sash.check_install --int4-smoke`
→ `python tests/bench_int4_memory.py --with-lm-head --with-vision`。

**改动清单**（依依赖顺序，✅ = 本次已落地并测试）：

1. ✅ `server/sash/quant_int4.py`（**新增**，替代原计划的 `quantize_int4.py`）
   - 逐 shard / 逐 8 MiB 行块流式转换，原子发布；`plan` 只读 header 就能算“装不装得下”。
   - 格式**与 MLX affine 对齐**：`packed`（U32，每字 8 个 4-bit，LSB-first）+ `.scales/.biases`（bf16, g64），
     `config.json` 写 `quantization`/`quantization_config={group_size:64,bits:4,mode:"affine"}` → **同一份 4-bit checkpoint 同时给 CUDA 和 mlx-vlm 用**。
   - 只量化 `ndim==2 and endswith(".weight") and shape[1]%64==0`（334 个张量）；样本相对 L2 ≈ 0.09。
   - 另外提供 `load_int4_triple()` / `cat_int4_rows()` 供 `load_weights` 直接调用（已测）。
2. ✅ `server/sash/kernels/int4_gemm.py`（**新增**）
   - `int4w_bf16a_gemm(x_bf16, packed, scales, biases)`：Triton，`tl.reshape` + 位移解包 8 个 nibble，`scale/bias` 按 (row, group) 广播后 `tl.dot`；prefill 按 M 分块（1024 行的 tile 会超 100 KB smem）。
   - 已覆盖 decode（M=1/2/4）与 prefill（M=17/64/256）以及 N/K 非整倍数尾部；`gather_int4_rows()` 供语法稀疏头用。
   - 尚未做：M≤4 的 split-K、`decode_gemm_bk._CONFIGS` 同构的调优表（当前只到峰值带宽的 26%）。
3. 部分 ✅ `server/sash/kernels/pinned_host.py`（**新增**）—— `embed_tokens` 与输出头主机驻留
   - `PinnedEmbedding`（int4 / bf16 两种，`cudaHostGetDevicePointer` 零拷贝，CUDA Graph 兼容，已测 bit-exact）。
   - `PinnedHead.shortlist(ids)`：锁页主机选行 → 每步约 1 MiB 上传（已测与常驻结果 bit-exact）。
4. ✅ `server/sash/engine.py`（第一版接线完成，`tests/test_int4_engine.py` 4 项通过）
   - `load_weights()` → `_load_weights_int4`：`_W4` 句柄，q/k/v、gate/up、in_proj 用 `cat_int4_rows` 融合，`mtp.*` 与 ViT 一起装（`linear_fc2` K=4304 保持 BF16 稠密）。
   - `engine.fp8w_bf16a_gemm` 变成三分支 shim（`_W4` / BF16 稠密 / FP8+scale），eager 解码路径（attention、GDN、MLP、MTP、输出头）零改动复用。
   - prefill 走 BF16 激活：`_layer_prefill_step_int4` + `_act_linear`，绕开 FP8 的 deferred-scale 机制；`dn_prefill` 的门控归一化用 `gemma_rms_norm * silu(z)`。
   - `_embed` 支持 pinned int4 / pinned bf16 / 设备 `_W4` 三种 embed；`int4` 下强制关闭 `GRAMMAR_SPARSE_HEAD`/`PHASE_ADAPTIVE_DRAFT`/`MTP_ACTION_GRAMMAR`（它们都走 FP8 投影核）。
   - 仍未接线并保持报错：`MTP_ENABLED=0`（无 T=1 解码循环）、`LM_HEAD_HOST_OFFLOAD`（依赖稀疏头）、`TP_SIZE=2`。
5. ⬜ `server/sash/kernels/vit_fp8.py` → 可选 `vit_int4`（实测 ViT 全部量化后 404 MiB，收益已包含在上表）。
6. ✅ 激活侧**不需要**改：W4A16 让激活保持 BF16，现成的 `splitk_add_gemma_rms_norm_bf16`、`fused_silu_mul_bf16`、`fused_sigmoid_mul_bf16` 可直接复用。
7. ✅ 测试：`tests/test_quant_int4.py`(16) / `tests/test_int4_gemm.py`(7) / `tests/test_pinned_host.py`(7) / `tests/test_config.py`(12) 全部通过；
   `sash.check_install --int4-smoke` 与 `tests/bench_int4_memory.py` 提供装机验收。

**工期（修正）**：量化器 + kernel + 主机驻留 + 引擎接线已完成；剩余是真实权重上的数值回归与调优（3–5 人日），
kernel 调优第一轮已完成（见下），第二轮可选 2–3 人日。

### A2. 主机内存分层卸载（fp8 常驻主机 + 逐层 H2D）

**目标峰值**：max(单层 fp8 ≈ 208 MiB) + KV + 激活 ≈ **1.0–1.3 GiB** → 任何 4 GB+ 卡都能跑。

**关键改动**：

1. `engine.py:load_weights()`
   - 把每层 fp8 权重放**主机锁页内存**（`pin_memory()`），额外准备 1–2 个 GPU 侧 staging 缓冲（按层大小）。
   - `W` 命名空间增加 `layer_host[i]`；`w.layers[i]` 只保留小张量（norm、A_log、dt_bias、conv_w）。
2. `engine.py` 的 `decode_trunk_forward()`（其中的层循环）
   - 循环内 `stage(i)`：`staging.copy_(host[i], non_blocking=True)` + `torch.cuda.Event` 同步；**双缓冲预取** `stage(i+1)` 到 `stream_prefetch`，用 `wait_stream` 在下一层前对齐。
3. **必须新增无图 eager decode 路径**
   - `GraphExecutor.__init__(run_setup_graph=True)`、`setup_graph()`（T=4 trunk 图 + MTP 图）、`graph.replay()` 都要能关；`MTP_ENABLED=0` 时走 T=1 eager decode。
   - 代价：丢掉图捕获与推测解码的加速（约 1.5–2×），在卸载场景下无所谓。
4. 交叉点：与 A1 叠加 → 主机只放 4.34 GiB int4，每 token 搬 4.34 GiB 而非 9.4 GiB（带宽减半）。

**预期延迟**：PCIe4 ×8 有效 ~5–6 GB/s → 9.4 GiB/token ≈ **1.6 s/token**，30 token 动作 ≈ **50 s**；prefill 单 chunk 再 1.6 s → **≈40–60 s/帧**。改用 int4 主机副本后 ≈ **25 s/帧**。

**工期**：5–10 人日（含无图路径）。**风险**：Windows 锁页内存配额（WDDM 下 `cudaHostAlloc` 总量有限，9.4 GiB 可能分配失败 → 退化为 pageable + `cudaMemcpyAsync`，带宽再降 30–50%）。**定位**：回归/离线验证工具，不是可玩方案。

### A3. KV / lm_head 主机驻留（小收益，可顺手做）

- KV 放主机锁页内存：`kernels/paged_kv.py`（`alloc_paged_pool`）改分配位置 + prefill/decode kernel 通过 `cudaHostGetDevicePointer` 零拷贝访问（`pinned_embed.py` 同款技巧，Triton 直接吃宿主指针）。收益 ≤512 MiB（32K 上下文），**优先级低**。
- `lm_head` 放主机 + 语法稀疏头按需 gather（`GRAMMAR_SPARSE_HEAD` 已有 ~475 行的工作集）：省 515–970 MiB，每 token 只需搬 ~2 MB，**收益/成本比很高**，建议与 A1 一起做。

### A4. 不建议的路线

- **全参数磁盘流式**：每个 token 都要把权重从 NVMe 逐层读一遍，单帧读盘量在数百 GB 量级、耗时分钟级。只适合"内存极小也能验证正确性"，不适合交互。
- **CPU-only 运行 SASH**：Triton/CUDA 内核需整体重写，等价于新写一个后端；即便换 MLX 在 x86 CPU 上跑完整 8-bit 模型，单帧也是数百秒到十几分钟 —— 同样不交互。
- **更低比特（int3/int2）**：质量下降不可控，且 6 GB 目标已能被 int4 + lm_head 卸载满足。

### A 路线汇总

| 方案 | 峰值显存 | 每帧延迟 | 工期 | 风险 | 用途 |
|---|---|---|---|---|---|
| A0 现有参数 | 8.04 GiB | — | 0 | 无 | **装不下，仅供打底** |
| A1 int4（kernel+产物+引擎接线 ✅） | **4.81 GiB（实测）** | **2.4 s（实测，调优后）** | 已投入 4 人日 + 剩 3–5 人日（真实权重回归） | 中 | 本地离线/回归（不能同卡跑游戏） |
| A3 embed/lm_head 主机驻留（模块 ✅） | 4.81 → 4.27 GiB | 不变 | 已完成 | 低 | 6 GB 卡留余量 / 支持 32K 上下文 |
| A2 fp8 逐层卸载 | 1.0–1.3 GiB | 40–60 s | 5–10 人日 | 中（锁页配额） | 回归/数据集验证 |
| A2 + int4 主机副本 | ≈ 1.0 GiB | ≈ 25 s | +A1 | 中 | 同上，快一倍 |
| A4 磁盘流式 | 0.9 GiB | 10–15 min | 3–5 人日 | 低 | 仅数值验证 |

---

## 3. 路线 B：macOS 支持

### B0. 先明确 Mac 侧的定位

该游戏没有 macOS 原生客户端，所以"Mac 上跑完整 Lumine"的实用形态是
**Mac 跑模型 + Windows 跑游戏/采集/输入**。这样 6 GB 笔记本天然变成瘦客户端。

### B1.（推荐）为 MLX 新增一个服务端后端

**架构**：新增 `server/sash/apple_backend.py`（`mlx` / `mlx-vlm` 前向 + 动作语法采样）、
`server/sash/apple_history.py`（会话动作窗口）、`server/sash/apple_server.py`（独立 HTTP 服务：
`/health`、`/reset`、`/v1/frames`（JPEG 二进制）、`/release`，并兼容 `/v1/chat/completions`）。
SASH/CUDA 引擎原封不动留给 NVIDIA。

**依赖**：arm64 CPython 3.12、macOS 15+、`mlx-vlm`、`transformers`、`starlette` + `uvicorn` + `Pillow`。
三者必须钉版本：`mlx-vlm` 与 `transformers 5.x` 联动紧密，随版本升级会连带改动；旧 pip 的 marker
解析还可能拒掉 `mlx-audio` 的 `stt` extra，要配较新的 pip。

**可行性（本仓库代码静态核查）**：这样的后端只依赖 `special_tokens.py` 与
`protocol/{action_grammar,action_only,action_validation,reasoning_history}.py`（本仓库 HEAD 与上游一致），
再加 `config` 里一个读取凭证的 `model_api_key()`（约 12 行）。也就是说它是**新增文件**，
不需要碰 CUDA 引擎、Triton kernel 或 `arch_profile`。

**工作分解（估算 8–12 人日）**

| 步骤 | 内容 | 人日 |
|---|---|---:|
| 1 | MLX 前向 + 动作 DFA 采样 + 会话历史 + JPEG 请求/回放保护 | 3–4 |
| 2 | 客户端 LAN 传输：`--server-url`、二进制 JPEG、`X-Session-Id`/`X-Frame-Index` 租约、丢回包后的 `reset_before_retry`、帧尺寸/质量参数 | 3–5 |
| 3 | 双机部署与实测（SSH 隧道或 HTTPS + 令牌） | 2–3 |
| 4 | 文档与验证记录 | 1 |

**内存与延迟预期（估算，需在自己的 Mac 上实测）**

* 按本仓库的 4-bit 载荷换算（0.5625 B/参数 × 9.653 B），权重 ≈ **5.4 GB**；4-bit 是 Mac 上唯一实用精度。
* BF16 常驻需要 ≥64 GB 统一内存（19.3 GB 权重 + 激活 + 图像缓存）。
* 单帧延迟由统一内存带宽与 prefill 主导，预计 **数十秒到分钟级**；不要按"实时可玩"预期。

**坑**

1. `mlx-vlm` / `transformers` 必须钉死版本，升级会连带改动。
2. 动作采样必须与 SASH 对齐：动作 `temperature=1.0 / top_p=0.99`、思考 `1.0 / 0.95`、
   tokenizer 逐字节校验、动作 DFA 状态与 token 集合一致。改这两处，对齐即失效。
3. 4-bit checkpoint 可直接复用 A1 的 int4 产物（同为 affine group 64 布局），
   但要先验证权重命名/布局与 `mlx-vlm` 的 loader 兼容。
4. 协议不同：二进制 `/v1/frames` 与上游 JSON base64 不通用，客户端必须同步改，
   否则只能走兼容端点（无租约、无重放保护）。
5. 认证：`MODEL_API_KEY` / `MODEL_API_KEY_FILE`；非 loopback 必须 HTTPS，或用 SSH 隧道到 loopback。

### B2. 把 SASH 原生移植到 PyTorch MPS —— 不建议

需要重写：ViT（`vit_fp8.py` 的 CuTeDSL/Triton）、GDN（`fla` 的 `chunk_gated_delta_rule`、`gdn_t4` 系列）、
attention（FA2 / MTP-FA / 分页 split-K）、FP8 GEMM + 融合 epilogue、CUDA Graph 捕获、推测解码。
≈ 重写整个 `kernels/`，工作量 60–120 人日且性能未知。

### B3. macOS 当客户端（采集 + 输入）—— 不建议，但可行

如果坚持要让 Mac 端到端跑：

- 需要新增 `client/lumine2_client/env/macos_capture.py`（ScreenCaptureKit 或 `mss` + Quartz）、
  `macos_input.py`（`CGEventPost` 键鼠 / `CGWarpMouseCursorPosition`）、
  `macos_desktop.py`（窗口枚举/焦点用 `AXUIElement`），并在
  `client/lumine2_client/env/__init__.py` 的 `platform_modules()` 加 `sys.platform == "darwin"` 分支；
  `game_env.py` 里 5 处 `sys.platform != "win32"` 的裁剪/焦点逻辑要加 darwin 分支。
- 还要 `pyobjc-framework-{Quartz,CoreGraphics,AppKit,ScreenCaptureKit}` 依赖 + 辅助功能/屏幕录制授权。
- 价值：仅在 Mac 上能跑该游戏时才有意义，因此**不建议**；跨平台玩法应按 B1 的"Mac 服务 + Windows 客户端"。

---

## 4. 零代码先用起来：异地 GPU / 双机

上游**已经支持**（无需改动）：

```bash
# 服务器（Linux x86_64 + NVIDIA SM89/SM90/SM120，或 WSL2）
cd server && MODEL_PATH=/models/Lumine2 bash start.sh --port 8000 --host 0.0.0.0

# 客户端（本机 Windows；--host 默认就是 0.0.0.0）
cd client
$env:MODEL_API_URL = "http://<server>:8000/v1"   # 或 https + MODEL_API_KEY
python -m lumine2_client --game genshin_impact_cn --max-steps 5
```

要跑通"无游戏验证"，用 `server/tests/test_data/screenshots/room.png` 这类离线截图直接打服务端。

> 同时建议：把 6 GB 卡上的模型推理与游戏彻底分开（同一张卡跑 Genshin + 9.7 GB 权重不可能），本地只保留客户端。

---

## 5. 建议路线（按投入产出排序）

**阶段 0（0.5 天，现在就能做）**
1. 用 `MODEL_API_URL` 指向任意可用服务器/云 GPU，本机只跑客户端，跑通全流程与日志。
2. 本机设置 `PINNED_EMBED_OFFLOAD=1, MAX_LEN=8192` 记录一次 OOM 边界（验证第 1.3 节的账本）。

**阶段 1（1–2 周，取决于是否需要 Mac）**
- 若要 Mac：按 B1 新增 `apple_backend.py` / `apple_history.py` / `apple_server.py` + `config.model_api_key()` + `deploy/macos`，先在 Linux CPU 上用 MLX 跑数值用例，再到 Mac 上跑 4-bit 模型。
- 若不需要 Mac：跳过，直接进入阶段 2。

**阶段 2（3–6 周，本地化核心）**
- ✅ A1 量化器 + int4 GEMM + 主机驻留（已完成并在 4050 上实测：峰值 4.81 GiB / 35 ms 每 token / 2.4 s 每动作）。
- ✅ 引擎接线第一版：`_load_weights_int4` + `fp8w_bf16a_gemm` shim + BF16 prefill + `_embed` 三态。
- ✅ kernel 调优第一轮：`BLOCK_K=64→128`（32 B→128 B/行的读宽是 53→97 GB/s 的关键）+ 按 regime 的固定 tile；
  ⬜ 第二轮（可选）：`prmt/lop3` 内联汇编解包、M≤4 split-K，目标再快 ~1.5×。
- 交叉验证：同一份 4-bit checkpoint 在 CUDA 路径与 Mac MLX 路径上对同一张截图输出动作，比对 token 序列。

**验收标准**
- A1（kernel 层，已达成）：int4 GEMM 与反量化参考的数值对齐（decode/prefill/tail 全形状）通过；
  显存峰值 4.81 GiB < 6 GB；单帧 2.4 s < 5 s；`--int4-smoke` 与 `bench_int4_memory.py` 可重现。
- A1（端到端，待接线）：`WEIGHT_QUANT=int4` 下 `/health` 正常、一帧输出合法 6 段动作，
  且与 FP8 路径在固定种子下输出一致或差异可解释。
- A2：显存峰值 <1.5 GiB，单帧 <90 s，与 fp8 常驻在相同输入上输出一致（确定性采样）。
- B1：`deploy/macos/start.sh` 起服务、`/health` 报 `runtime.framework=MLX`、`device=Device(gpu, 0)`，Windows 客户端拿到 6 段动作并回放。

**风险登记**

| 风险 | 影响 | 缓解 |
|---|---|---|
| int4 GEMM 调优吃掉主要工期 | 进度 | 先上"正确但慢"的实现（`tl.dot` + 块内解包），tuning 后置 |
| int4 质量下降（尤其 HUD 小字/长思考） | 效果 | 只量化 2D 权重、g64、保留 bf16 的 embed/norm；对拍 bf16 输出 |
| 6 GB 卡与游戏共跑 | 不可行 | 明确"本地只做离线/验证"，游戏用另一台机器 |
| Windows 锁页内存配额（A2） | 卸载失败 | 回退 pageable + `cudaMemcpyAsync`；或只卸载一半层 |
| `mlx-vlm` / `transformers` 版本漂移 | Mac 侧装不起来 | `deploy/macos/requirements.txt` 全量锁版本 |
| CUDA Graph 与动态权重冲突 | 图捕获崩溃 | int4 保持"权重静态、只换 kernel"；卸载路径显式关闭图 |

---

## 6. 附录

### 6.1 关键代码位置索引

| 关注点 | 位置 |
|---|---|
| `MAX_LEN` / `PREFILL_CHUNK` / `MTP_KV_LEN` / `DRAFT_VOCAB` | `server/sash/engine.py` 顶部常量 |
| 权重加载与 FP8 量化 | `server/sash/engine.py`（`load_weights` / `_load_weights_int4`） |
| 主机锁页 embed（卸载范式） | `server/sash/kernels/pinned_embed.py` |
| 层循环（卸载插入点） | `server/sash/engine.py`（`decode_trunk_forward` / `layer_decode`） |
| Graph 捕获 / replay | `server/sash/engine.py`（`setup_graph` / `graph.replay`） |
| decode GEMM 与融合 epilogue | `server/sash/kernels/decode_gemm_bk.py`、`kernels/kernels.py`（`fp8w_bf16a_gemm` 等） |
| KV 后端选择与分页分配 | `server/sash/kernels/kv_backend.py`、`paged_kv.py`（`alloc_paged_pool`） |
| 架构档位（无 Apple 分支） | `server/sash/kernels/arch_profile.py`（`resolve_arch_profile`） |
| 客户端平台分支 | `client/lumine2_client/env/__init__.py`（`platform_modules`）、`env/game_env.py` |
| 现有配置文档 | `server/docs/CONFIGURATION.md`、`server/docs/INSTALL.md` |
| int4 产物 + 显存账本 | `server/sash/quant_int4.py`（`plan` / `convert`） |
| int4 GEMM | `server/sash/kernels/int4_gemm.py` |
| 主机驻留 embed / lm_head | `server/sash/kernels/pinned_host.py` |
| int4 实测评测 | `server/tests/bench_int4_memory.py`、`server/sash/check_install.py --int4-smoke` |
| int4 使用与待接线清单 | `server/docs/INT4.md` |
