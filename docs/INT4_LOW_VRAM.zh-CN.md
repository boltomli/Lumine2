# int4 低显存运行（`feat/int4-low-vram`）

> 把 Lumine2 服务端从"需要 ≥16 GB 显存、只能 FP8 + CUDA"扩展到**6–8 GB 单卡也能跑完一帧**：
> 量化产物（W4A16）、显存账本、int4 内核、引擎接线，以及一条**按显存自动选档**的启动方式。
> 默认 FP8 路径行为不变，客户端零改动。

实现细节（产物格式、tiling 依据、接线方式）在 [`../server/docs/INT4.md`](../server/docs/INT4.md)。

## 1. 数字

| 指标 | 值 |
|---|---:|
| int4 权重常驻（trunk 3711 + 视觉塔 404 + 输出头 546） | **4661 MiB** |
| `embed_tokens` | 546 MiB **在主机锁页内存**，0 显存 |
| 载荷 | **0.5625 B/参数**（4 bit + 每 64 个权重一对 BF16 scale/bias） |
| 产物大小 | 5.24 GiB（1457 张量 / 341 个 int4 矩阵，MTP 头保留）；`--drop-mtp` 去掉 130 MiB 草稿头 |
| 单 token（trunk） | 35 ms（RTX 4050）/ 20 ms（RTX 4060），实测 |
| 一次动作 | 360p：**0.7–2.3 s**（4050 6 GB）；720p：1.2–1.5 s（4060 8 GB）；720p + `MTP_ENABLED=0`：4.4 s（4050 6 GB） |
| 对照 FP8 | 权重 9.9 GiB，6/8 GB 卡都放不下 |

## 2. 启动：自动选档

```bash
cd server
python start-int4-local.py --model c:/models/Lumine2-int4      # 按当前空闲显存自动选档
```

输出示例（RTX 4050，6141 MiB，桌面占 ~1 GiB）：

```
model    c:/models/Lumine2-int4  (4 shards, 1457 tensors)
gpu        221 MiB used, 5920 MiB free of 6141 MiB
choice   auto: 360p needs 4790 + 224 MiB, 5920 MiB free
profile        360p  (6 GB-class card, or an 8 GB card shared with a desktop)
frame size     640x360  (~220 image tokens)
MAX_LEN        2048 tokens
MTP_KV_LEN     128
client   send 640x360 frames (client: --frame-size 640x360)
```

自动档按**启动瞬间的空闲显存**选（不是总显存），所以同一台机器关掉浏览器后能升级到更大档。
手动指定与覆盖：

```bash
python start-int4-local.py --list                       # 档位表 + 哪些现在装得下
python start-int4-local.py --model ... --profile 720p    # 强制档位（装不下会提示差多少）
python start-int4-local.py --model ... --max-len 4096 --frame 1280x720 --no-warmup
# 6 GB 卡上想跑 720p：关掉投机解码，常驻少 642 MiB（见 4.3）
#   POSIX: MTP_ENABLED=0 python start-int4-local.py --model ... --profile 720p
#   Windows: set MTP_ENABLED=0 && python start-int4-local.py --model ... --profile 720p
#   档位表按“开着投机解码”的实测占用算，所以仍会提示 “MiB short”；
#   关掉 MTP 后实测占用更低，这条提示可以忽略（启动器照常启动）。
#   这条命令已实测：720p + reasoning 模式，prefill 3.1 s，回复与开着投机解码时逐 token 相同。
python start-int4-local.py --model ... --dry-run         # 只打印环境变量与最终命令
python start-int4-local.py --model ... -- --log-file run.jsonl   # `--` 之后原样传给服务
```

脚本会校验产物（`config.json` 的量化块、索引里列出的 shard、tokenizer），然后通过
`start.ps1`（Windows）/ `start.sh`（POSIX）启动，venv 探测沿用原有那一份逻辑。

### 档位表（`server/sash/local_profile.py`）

| 档位 | MAX_LEN | MTP_KV | 视觉塔图 | 动作窗 / 思考轮 | 帧 | 服务端占用 | 整机峰值 | 适用 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `720p` | 16384 | 2048 | 2 | 6 / 6 | 1280×720 | 6189 MiB | 6421 MiB | ≥8 GB 独显 |
| `360p` | 8192 | 128 | 0 | 2 / 6 | 640×360 | 5801 MiB | 6033 MiB | 8 GB 与游戏共用 |
| `minimal` | 4096 | 64 | 0 | 2 / 3 | 640×360 | 5731 MiB | 5963 MiB | 6 GB 卡 |

“服务端占用”是服务端自己的分配（权重 + KV + 草稿缓存 + 激活 + CUDA 上下文），
启动器拿它和**空闲显存**比较；`nvidia-smi` 的整机峰值还包含桌面自己占的那部分。
两列都是在 RTX 4060 Laptop（8188 MiB、桌面占 232 MiB）上用**真实游戏提示词**、
reasoning 模式、每轮强制思考实测出来的：720p 跑满 8 轮、360p 与 minimal 各 6 轮，
没有出现 507 或上下文溢出。

三个档位都**每轮强制思考一次**（`--force-thinking-steps 1`），适合解谜、策略类玩法：
模型每一步先推理再动作，动作频率由推理耗时决定，而不是 200 ms 一次。

选择规则：`demand + 224 MiB 余量 ≤ 空闲显存`，取满足条件的最大档。余量不是保守，
是因为显存不够时 WDDM 会**静默回退到共享内存**而不是报错（见 §4.3）。
`demand` 随 `MAX_LEN` 变化：KV 缓存只有 32 层里的 8 层 full_attention 在用，
每 token 约 15.3 KiB（实测：+6144 token ≈ +92 MiB），所以抬高 `MAX_LEN` 几乎不花钱。

`MAX_LEN` 的硬约束来自**游戏提示词**，不是服务端默认提示（895 token）：启动器会用模型
tokenizer 实测 `client/prompts/` 里最长的“游戏提示 + 模式结尾”（当前 1688 token），
第一次 reasoning 请求还要加图像（640×360 是 220 token、1280×720 是 880）和一段思考，
约 2.4k token。`MAX_LEN` 低于这个数会直接返回 **HTTP 507**（连第一轮都跑不起来），
启动脚本会提前警告。每多保留一轮思考，再加约 490 token（360p）或 1143 token（720p）。

### 不用脚本时的等价环境变量

```bash
MODEL_PATH=<int4 产物> WEIGHT_QUANT=int4 \
GRAMMAR_SPARSE_HEAD=0 PHASE_ADAPTIVE_DRAFT=0 MTP_ACTION_GRAMMAR=0 \
PINNED_EMBED_OFFLOAD=1 EMBED_HOST_DTYPE=int4 \
MAX_LEN=8192 MTP_KV_LEN=128 KV_CACHE_DTYPE=fp8 \
VISION_FEATURE_CACHE=0 REASONING_DRAFT_VOCAB=0 VIT_GRAPH_MAX_SHAPES=0 \
TRIM_MEMORY_AFTER_WARMUP=1 \
python -m sash.server --host 127.0.0.1 --port 8000 --action-window-frames 2 \
    --reasoning-history-rounds 6 --force-thinking-steps 1
```

`SKIP_ENGINE_WARMUP`：`0`（默认）启动 ~200 s、首帧即快；`1` 启动 17–30 s、首帧补一次 Triton JIT
（+50~70 s）。常驻服务用前者，改参数试跑用后者。

## 3. 从官方 checkpoint 到能跑

```bash
cd server
# 0) 校验权重时用 hub 的 LFS sha256（api/models/.../tree/<rev>?recursive=true 的 lfs.oid）；
#    重定向 URL 里的 ETag 是 xet oid，不是校验值。
# 1) 装得下吗（只读 header，不加载权重）
python -m sash.quant_int4 plan --model-path <bf16> --ctx 2048 --vram-mib 6141
# 3) 生成 int4 产物（流式，峰值主机内存几百 MiB，本机约 50 s）
python -m sash.quant_int4 convert <bf16> <int4>
# 3b) 想省掉 130 MiB 草稿头：加 --drop-mtp 转换，或从已有产物里直接去掉（不重新量化）
python -m sash.quant_int4 convert <bf16> <int4-nomtp> --drop-mtp
python tools/drop_mtp_from_int4.py <int4> <int4-nomtp>
#    这类产物必须配 MTP_ENABLED=0 服务（单 token 解码路径）
# 4) 端到端冒烟：自起服务、逐轮发帧、回读计时
python smoke-int4-local.py --model <int4> --frame 640x360 --turns 3
```

`convert` 生成的产物同时兼容 `mlx-vlm`（同为 affine group 64 布局），Apple 侧可复用。

## 4. 实测

### 4.1 显存（`nvidia-smi` 整机口径，RTX 4050 6141 MiB，桌面占 ~1.06 GiB）

| 阶段 | 占用 |
|---|---:|
| 权重（含主机 embed） | 4661 MiB |
| 启动完成（trim 后） | 5643 MiB |
| 送帧峰值 | **5907 MiB / 6141 MiB** |

RTX 4060（8188 MiB，`720p` 档、`MAX_LEN=5120`）：稳态 6039–6083 MiB，启动峰值 6241 MiB。

### 4.2 延迟（RTX 4050，360p，`--no-reasoning`，同一会话连发）

| 轮次 | prompt tok（缓存） | prefill | decode | 墙钟 |
|---|---|---:|---:|---:|
| 1 | 1141（0） | 1939 ms | 240 ms | **2.28 s** |
| 2 | 249（1） | 462 ms | 240 ms | **0.72 s** |
| 3 | 249（2） | 469 ms | 243 ms | **0.73 s** |

decode 240 ms / 13 token ≈ **18 ms/token**（MTP 投机解码，接受率 2/3）。
RTX 4060 上 720p：首帧 2.5–2.8 s，之后 1.2–1.5 s。

### 4.3 6 GB 卡上 720p 会崩速：根因是显存余量，不是算术量

同样 `MAX_LEN`、只把帧从 640×360 换成 1280×720，prefill 从 **1.9 s 变成 60 s**。已排除：

| 猜测 | 验证 | 结论 |
|---|---|---|
| KV 容量不够 | `MAX_LEN=8192` 一样慢（59.7 s） | 不是 |
| 视觉塔慢 | 直接计时：880 patch 94 ms → 3520 patch **466 ms** | 不是主因 |
| decode 变慢 | 240 ms 与 234 ms 无差别 | 不是 |
| 权重放不下 | 两种帧尺寸峰值都在 5.91 GiB | 不是 |
| 某个内核有断崖 | 单独测 int4 GEMM / paged FP8 注意力 / GDN 分块核：随 token 数全部线性 | 不是 |

**根因是显存余量**。720p 的 prompt 有 1801 token，一次性预填充要几百 MiB 临时激活空间；
`MAX_LEN=8192` 档在 6 GB 卡上只剩几十 MiB，驱动把这部分临时分配挪到系统内存来兜底，
内核随后要跨 PCIe 访问它，预填充因此慢了 16 倍以上。

这不是推断。`server/tests/profile_prefill.py` 能人为占住显存，在真实引擎里跑同样 1801 token 的预填（随机 token、不含图像），复现同一个断崖：

| 占住的显存 | 1801 tok prefill | peak reserved | 分配器重试 | OOM |
|---:|---:|---:|---:|---:|
| 0 MiB | 2 923 ms | 5562 MiB | 0 | 0 |
| 400 MiB | 19 345 ms | 5962 MiB | 0 | 0 |
| 500 MiB | **41 574 ms** | 6062 MiB | 0 | 0 |

分配器**一次都没重试、也没有 OOM**：显存不够时申请照样成功，只是被驱动放到系统内存。
服务端侧也看得到同一现象：一次慢预填充期间，服务端进程的主机常驻内存从 2654 MiB 涨到
2854 MiB，同一段时间里 `nvidia-smi` 查询也卡住超过 60 s。这两条来自同一次运行——那次运行
被采样脚本拖慢，只能用来看方向，不能用来计时。

对照实验（同一帧、同一张卡，只改余量）：

| 配置 | 1801 tok prefill | decode | 整轮 |
|---|---:|---:|---:|
| `MAX_LEN=8192`，MTP 开 | **59 762 ms** | 293 ms | 60.2 s |
| `MAX_LEN=4096`，MTP 开 | 3 248 ms | 392 ms | 3.7 s |
| `MAX_LEN=8192`，`MTP_ENABLED=0` | **3 653 ms** | 654 ms | 4.4 s |

也就是说：**余量够，720p 就不慢**。`MTP_ENABLED=0` 省掉草稿头（int4 产物里 130 MiB）、
草稿缓存（`MTP_KV_LEN=2048` 时 8 MiB）和投机解码那套 CUDA 图的自有显存池，
6 GB 卡上因此腾出了足够的余量，断崖随之消失。逐 token 比较，回复与开着投机解码时完全
一致：两边的 `generated_token_ids` 都是 `[248077, 15, 220, 15, 220, 15, 248079×6, 248078]`，
`reply_chars` 都是 119。代价是 decode 慢一档：每步只出 1 个 token，
13 个 token 要 12 步（0.65 s 对 0.29 s）。

同一张卡、同一份 int4 产物，只改 `MTP_ENABLED` 的配对实测：

| | MTP 开 | `MTP_ENABLED=0` | 差 |
|---|---:|---:|---:|
| 启动完成（常驻） | 5729 MiB | **5087 MiB** | −642 MiB |
| 送帧峰值 | 5913 MiB | **5623 MiB** | −290 MiB |
| 峰值余量（6141 MiB 卡） | 228 MiB | **518 MiB** | +290 MiB |
| 启动到 ready（含引擎 warmup） | 462.6 s | **45.4 s** | −417 s |
| 1801 tok prefill | 59 762 ms | **3 653 ms** | 16.3× |
| decode（13 tok） | 293 ms | 654 ms | 2.2× 慢 |

642 MiB 里草稿头权重只占 130 MiB；其余 512 MiB 来自草稿 KV 缓存、投机解码图的自有
显存池等运行时开销（未逐项拆分）。`--drop-mtp` 产物省掉的是权重那一份（草稿头根本
不存在），运行时那部分靠 `MTP_ENABLED=0` 关掉。

去掉草稿头的 `--drop-mtp` 产物（`tools/drop_mtp_from_int4.py` 生成的）配 `MTP_ENABLED=0`
跑出来与完整产物一致：ready 5087 MiB、峰值 5623 MiB、1801 tok prefill 3 070 ms、回复相同。

另一个旋钮是 `PREFILL_CHUNK`（默认 2048）：它决定预填充临时激活显存的上限，
调小可以换余量，代价是多几次分块。同样在占住 500 MiB 显存的情况下把它降到 512，
1801 token 的预填从 41 574 ms 回到 **4 038 ms**——分块之后每块的临时激活放得进显存，
断崖同样消失。

## 5. 限制

* **不能和游戏同卡**：4661 MiB 权重之后 6 GB 卡只剩约 1.2 GiB，8 GB 卡约 3 GiB；游戏要 4–5 GiB。
* **不是实时**：目标 200 ms/帧（24 GB 卡），这里 0.7–2.3 s/帧。定位是离线数据集、回归、提示词调试。
* **`TP_SIZE=2`、`LM_HEAD_HOST_OFFLOAD` 未接线**，写这两个设置会在启动时直接报错：
  * `TP_SIZE=2`：int4 没有实现张量并行（import 时就被挡住）。
  * int4 保持 BF16 激活，语法稀疏头与自适应草稿头都通过 FP8 输出行投影，因此被强制关闭；
    目标头每 token 走全量 248,320 行 int4 GEMM（5.5 ms）。
* **FP8 权重 + `MTP_ENABLED=0` 只验到加载层**：FP8 权重约 9.9 GiB，6 GB 卡装不下整机跑，
  所以 FP8 的三种加载分支（开/关、有/无草稿头）只用微型合成 checkpoint 在子进程里验过，
  没有整机端到端数据；int4 路径则是整机跑通的。
* **Apple Silicon**：本分支不含 MLX 后端。结论是可行的路线为"Mac 跑模型 + Windows 跑游戏"，
  需新增 `apple_backend.py`/`apple_server.py`（只依赖 protocol/tokenizer，不碰 CUDA 引擎），
  4-bit 权重 5.4 GB、BF16 常驻需 ≥64 GB 统一内存，单帧预计数十秒级 —— 尚未实现。

## 6. 踩坑

1. **镜像站会给不存在的文件写 15 字节 `Entry not found`**。手工按清单抓权重时
   `special_tokens_map.json` / `generation_config.json` / `vocab.json` / `merges.txt`
   在上游并不存在，落盘成这句话又被复制进产物 → tokenizer 加载 `JSONDecodeError`。删掉即可。
2. **服务端只解 JPEG**：直接发 `tests/test_data/screenshots/room.png` 会报
   `Not a JPEG file: starts with 0x89 0x50`；按 640×360 / 720p、quality 95 重编码后再发。
3. **venv 目录名有两套**（`.venv` 与 `.venv-windows`）：启动/冒烟脚本都按"当前解释器 → 两个候选"探测。
4. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 在 Windows 上不支持，别指望它救碎片。
5. `MAX_LEN` 小于 prompt 长度返回 **HTTP 507**（不是 400）。
6. `.ps1` 必须存成**带 BOM 的 UTF-8**，否则 PowerShell 5.1 按 GBK 解码中文注释会把语句结构打乱，
   而语法检查仍报 OK。

## 7. 文件地图

| 路径 | 作用 |
|---|---|
| `server/sash/quant_int4.py` | 量化/流式转换/显存账本 `plan`/加载原语 |
| `server/sash/kernels/int4_gemm.py` | int4 × BF16 GEMM（decode/prefill 两套 tile）+ 行 gather |
| `server/sash/kernels/pinned_host.py` | `embed_tokens` 零拷贝主机驻留（int4/bf16）、输出头短表 |
| `server/sash/local_profile.py` | 档位定义与按空闲显存选档 |
| `server/start-int4-local.py` | 启动器：校验产物 → 选档 → 打印 → 交给 `start.ps1`/`start.sh` |
| `server/smoke-int4-local.py` | 端到端冒烟：自起服务、逐轮发帧、回读计时与显存峰值 |
| `server/sash/engine.py` | `_load_weights_int4`、GEMM 三分支 shim、BF16 prefill、`_embed` 三态 |
| `server/sash/config.py` | `WEIGHT_QUANT` / `EMBED_HOST_DTYPE` 等设置与启动守卫 |
| `server/sash/kernels/gdn_t1.py` | 单 token 的 GDN 递推 / conv1d / gated RMSNorm（`MTP_ENABLED=0` 用） |
| `server/tools/drop_mtp_from_int4.py` | 从已有 int4 产物里去掉草稿头，不重新量化 |
| `server/tests/test_mtp_off.py` | MTP 关闭路径的单测 |
| `server/tests/profile_prefill.py` | 真实引擎的分段预填计时 + 分配器计数（`--ballast-mib` 复现断崖） |
| `server/tests/bench_prefill_shapes.py` | 预填内核的形状微基准（证明内核本身没有断崖） |
| `server/tests/test_{quant_int4,int4_gemm,pinned_host,int4_engine,local_profile}.py` | 40 项单测 |
| `server/docs/INT4.md` | 实现文档：产物格式、tiling A/B、接线、未完成项 |
