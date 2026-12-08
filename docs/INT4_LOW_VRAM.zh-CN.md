# int4 低显存分支（`feat/int4-low-vram`）

> 一句话：把 Lumine2 的**服务端**从"需要 ≥16 GB 显存、只能 FP8 + CUDA"扩展成
> "**6–8 GB 单卡也能用 int4 跑完一帧**"，配套量化产物、显存账本、kernel 与引擎接线。
> 全部改动都在 `server/` 内，**默认 FP8 路径行为不变**，客户端零改动。

本文是这个分支的入口文档。细节见：

* [`LOCAL_PORT_PLAN.md`](LOCAL_PORT_PLAN.md) — 本地化分析（内存账本、路线对比、Mac 方案、工期/风险）
* [`../server/docs/INT4.md`](../server/docs/INT4.md) — 实现文档（产物格式、调优记录、接线方式、未完成项）

---

## 1. 关键数字（RTX 4050 Laptop，6141 MiB，实测）

| 指标 | 值 |
|---|---:|
| 常驻显存（trunk 3711.4 + ViT 404.0 + 输出头 545.6 + 8K FP8 KV 128.0） | **4805.6 MiB** |
| decode（单 token，32 层主干） | **35.3 ms**（110 GB/s） |
| decode + 全量输出头 | +5.5 ms |
| 预填充（880 图像 token） | 1.0–1.4 s（计算受限，11.3 TFLOPS） |
| ViT（220 merged token） | 12–15 ms |
| **一次动作（24 token）** | **≈ 2.4 s** |
| 权重载荷 | **0.5625 B/参数**（4 bit + 每 64 个权重一对 BF16 scale/bias） |

对照：原 FP8 引擎常驻 **9.9 GiB**（`PINNED_EMBED_OFFLOAD=1` 也要 8.0 GiB），本机 6 GB 完全装不下；
int4 产物把 trunk 从 6600 MiB 压到 3711 MiB。

⚠️ 两个必须记住的限制：

* **不能和游戏同卡跑**。4.8 GiB 权重之后只剩 ~1 GiB，Genshin 自身要 4–5 GiB。
* **不是实时**。官方目标是 200 ms/帧（24 GB 卡），这里是 2.4 s/帧，定位是离线数据集、回归、提示词调试。

---

## 2. 快速上手

```bash
cd server

# 0) 需要一台 CUDA 机器；依赖按 docs/INSTALL.md 装好（Python 3.13 + cu13 torch）

# 1) 这台卡装得下吗？只读 safetensors header，不加载权重
python -m sash.quant_int4 plan --model-path /models/Lumine2 --ctx 8192 --vram-mib 6141

# 2) 从官方 BF16 checkpoint 生成 int4 产物（流式，峰值主机内存 < 几百 MiB）
python -m sash.quant_int4 convert /models/Lumine2 /models/Lumine2-int4

# 3) 在这张卡上验收 int4 内核（数值对齐 + 主宿 embed + 单层耗时）
python -m sash.check_install --int4-smoke

# 4) 用发布模型的真实形状量显存与延迟（不需要下载 19 GB 权重）
python tests/bench_int4_memory.py --max-len 8192 --with-lm-head --with-vision

# 5) 起服务（服务端专用；客户端用 MODEL_API_URL 指过来即可）
MODEL_PATH=/models/Lumine2-int4 \
WEIGHT_QUANT=int4 \
PINNED_EMBED_OFFLOAD=1 EMBED_HOST_DTYPE=int4 \
MAX_LEN=8192 MTP_KV_LEN=2048 \
python -m sash.server --host 0.0.0.0 --port 8000
```

`MTP_KV_LEN=2048` 是 6 GB 场景的重要一步：默认 16384 的 MTP 草稿缓存约 470 MiB，压到 2048 后约 59 MiB。

> `convert` 目前**不要**加 `--drop-mtp`：丢掉草稿头需要一条非投机的 T=1 解码路径，尚未实现
> （`MTP_ENABLED=0` 会在启动时报错，见第 6 节）。

---

## 3. 这个分支改了什么

### 新增

| 文件 | 作用 |
|---|---|
| `server/sash/quant_int4.py` | 仿射 int4（group 64）量化 + 流式 checkpoint 转换 + 显存账本 `plan` + `load_int4_triple`/`cat_int4_rows` |
| `server/sash/kernels/int4_gemm.py` | int4 权重 × BF16 激活 GEMM（decode/prefill 双 regime 固定 tile）+ 输出头按行 gather |
| `server/sash/kernels/pinned_host.py` | `embed_tokens` 零拷贝主机驻留（int4 / bf16，CUDA Graph 兼容）+ 输出头短表 gather |
| `server/tests/test_quant_int4.py` | 16 项：打包位序、量化误差、常数 group、幂等、转换、账本 |
| `server/tests/test_int4_gemm.py` | 8 项：decode/prefill/tail 形状与"反量化后 matmul"对齐、行 gather、K 回退 |
| `server/tests/test_pinned_host.py` | 7 项：int4 主宿 embed（bit-exact、graph 兼容）、bf16 路径、输出头短表 |
| `server/tests/test_int4_engine.py` | 4 项：自建 2 层模型 → 转换 → 子进程跑 `load_weights`，验句柄布局 / `_embed` / GEMM 分派 |
| `server/tests/bench_int4_memory.py` | 用发布模型的真实形状做显存与延迟实测（零权重下载） |
| `server/docs/INT4.md` | 实现文档：产物格式、调优 A/B 记录、接线方式、未完成项 |
| `docs/LOCAL_PORT_PLAN.md` | 分析文档：内存账本、A 路线（本地内存）与 B 路线（Mac/MLX）对比、工期与风险 |

### 修改

| 文件 | 改动 |
|---|---|
| `server/sash/engine.py` | `load_weights` → `_load_weights_int4`；`fp8w_bf16a_gemm` 改为三分支 shim；`_embed` 三态；`_act_linear` + `_layer_prefill_step_int4` + BF16 prefill；MTP prefill 分支；int4 跳过融合 FP8 解码主干与 SM90 ViT 快路径 |
| `server/sash/config.py` | 新增 `WEIGHT_QUANT` / `EMBED_HOST_DTYPE`；`MTP_ENABLED` / `LM_HEAD_HOST_OFFLOAD` 声明但带启动守卫；int4 下强制关闭 `GRAMMAR_SPARSE_HEAD`/`PHASE_ADAPTIVE_DRAFT`/`MTP_ACTION_GRAMMAR` 并拒绝显式开启 |
| `server/sash/check_install.py` | 新增 `--int4-smoke` |
| `server/docs/CONFIGURATION.md`、`CONFIGURATION.zh-CN.md` | 由 `python -m sash.config` 重新生成（4 个新设置项） |

---

## 4. 产物格式（可直接给 Apple 侧复用）

`python -m sash.quant_int4 convert` 写出的是 **MLX affine 布局**，所以同一份 4-bit checkpoint
既能给本仓库的 CUDA 路径用，也能给 `mlx-vlm` 在 Apple Silicon 上用：

* `w = q * scale + bias`，`q ∈ [0,15]`，FP32 计算后落 bf16；
* 每行、每 **64** 列一组一对 BF16 `(scale, bias)` → `<module>.scales` / `<module>.biases`；
* 8 个 4-bit 码 **LSB-first** 打进一个 `U32` → `<module>.weight`，形状 `[rows, cols/8]`；
* 其余张量（norm、conv1d、bias）原样 BF16 —— 只有 2-D 稠密 `.weight` 换精度；
* `config.json` 写 `quantization` / `quantization_config`（给 mlx-vlm）与 `sash_quantization`
  （group、bits、打包位序、是否丢 MTP）。

单矩阵抽样相对 L2 ≈ **0.09**（group 64）。

---

## 5. 设计取舍（评审重点）

1. **为什么 W4A16 而不是 W4A8/W4A4**：SASH 的激活本来就由融合 epilogue 产出 BF16，
   W4A16 不需要新的激活量化器，精度也最好；代价是 decode 变成权重带宽受限——而这正是 6 GB 卡的处境。
2. **为什么 GEMM 用 `BLOCK_K=128`**：只读探针实测，同一布局下每行每次迭代读 32 B 只有 59 GB/s、
   读 128 B 能到 **185 GB/s**（规格 192 GB/s）。瓶颈是"部分 cache line 的请求速率"，不是 DRAM。
   改宽 tile 后 decode 从 42–50 GB/s 升到 110 GB/s（3.6 s → 2.4 s/动作）。
   剩余空间也测过：nibble 展开只占 ~5%，**~30% 在带转置 B 操作数的 tensor-core 点积上**。
3. **为什么用 shim 而不改 30 处调用点**：`_W4` 句柄放进历史的 `*_fp8` 槽位、`*_s=None`，
   `engine.fp8w_bf16a_gemm` 按类型三分派（int4 / BF16 稠密 / FP8+scale），于是整条 eager
   解码路径（attention、GDN、MLP、MTP、输出头）一份代码跑两种精度，FP8 路径零风险。
4. **为什么 prefill 单独走 BF16**：FP8 prefill 用 deferred-scale（`_fp8_mm_raw` + `prev_sa/prev_sb`
   + 融合 add+rmsnorm+quantize）把残差链压进内核，W4A16 无法表达；int4 用 `gemma_rms_norm` /
   `fused_add_gemma_rms_norm` / `fused_silu_mul_bf16` / `fused_sigmoid_mul_bf16` 逐层显式相加。
5. **为什么关掉语法稀疏头**：它通过 FP8 输出行做投影（`phase_adaptive_draft_head`）。
   关掉后目标头每 token 跑全量 248,320 行 int4 GEMM = **5.5 ms**（稀疏头 0.06 ms），这是明确代价。

---

## 6. 未完成 / 已知限制

| 项 | 状态 | 说明 |
|---|---|---|
| `MTP_ENABLED=0` | 启动即报错 | 没有非投机 T=1 解码循环；产物必须保留 MTP 头，用 `MTP_KV_LEN` 控缓存 |
| `LM_HEAD_HOST_OFFLOAD` | 启动即报错 | 依赖已强制关闭的语法稀疏头；全词表每步要搬 140 MiB |
| `TP_SIZE=2` | 启动即报错 | int4 分片未实现 |
| 真实权重数值对拍 | 待做 | 需要 19.3 GB checkpoint；计划用固定种子比较 FP8 与 int4 的动作 token 序列 |
| 与游戏同卡 | 不可行 | 4.8 GiB 权重后只剩 ~1 GiB |
| 实时 | 不可行 | 2.4 s/帧 vs 官方 200 ms/帧目标 |
| 预填充 | 未优化 | 计算受限（11.3 TFLOPS / 约 60），占每动作一半时间 |

---

## 7. 验证

```bash
cd server
python -m unittest tests.test_quant_int4 tests.test_int4_gemm tests.test_pinned_host \
                     tests.test_pinned_embed tests.test_config tests.test_int4_engine \
                     tests.test_server_endpoints tests.test_arch_profile
# Ran 69 tests ... OK
python -m sash.check_install --int4-smoke
python tests/bench_int4_memory.py --max-len 8192 --with-lm-head --with-vision
```

`tests/test_int4_engine.py` 会自己造一个 2 层小 checkpoint（hidden 64 / vocab 256，含 GDN + 全注意力 + MTP），
转换为 int4 后在**子进程**里跑 `load_weights`（`sash.engine` 在 import 时解析 `MODEL_PATH`/几何/硬件，
无法在同一进程内重复 import），断言：融合后的行布局（`qkv`、`in_proj`、`gateup`、`in_split`）、
主宿 int4 `embed` 与反量化参考 **bit-exact**、以及一次真实 GEMM 经 `engine.fp8w_bf16a_gemm` 与参考一致。
