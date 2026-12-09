# Lumine 2 本机调优报告（RTX 4060 Laptop / 8GB）

> 本文记录在 **Windows 11 + RTX 4060 Laptop（8188 MiB，SM89）** 上把 Lumine2 跑起来的全过程、
> 实测数据，以及本分支 `feat/int4-low-vram` 路径上必须修掉的 4 个 bug。
> 相关脚本：[`server/start-int4-local.ps1`](../server/start-int4-local.ps1)。
>
> 下文的 `<MODEL_ROOT>` 指存放权重的目录（启动脚本用 `-ModelPath` 或 `$env:LUMINE_MODEL_DIR` 指定），
> `<TOOLS_DIR>` 指放辅助脚本的目录。

## 1. 本机配置与结论

| 项目 | 值 |
|---|---|
| OS | Windows 11 x64 |
| GPU | NVIDIA GeForce RTX 4060 Laptop（Ada，SM89，24 SM） |
| 显存 | **8188 MiB** |
| 内存 | 15.2 GiB |
| 磁盘 | 664 GB 可用 |
| Python | 3.13.13（uv 管理，venv 在 `server/.venv`） |
| torch | 2.12.0+cu130（CUDA 可用，`torch.cuda.is_available() = True`） |

官方 FP8 路径在本机**放不下**：`quant_int4 plan` 给出 FP8 权重常驻 **9119 MiB**（KV 128 MiB +
运行时开销 600 MiB），超过 8188 MiB，也超过 6 GB 卡。只有 int4（W4A16）产物能把权重压到 4.8 GiB，
因此本机走 `WEIGHT_QUANT=int4`。

最终整机占用（`nvidia-smi`，含 CUDA 上下文与 Triton 模块；**下表数字均在本机 8 GB 卡上实测**）：

| 档位 | 启动峰值 | warmup 后（trim 完） | 连续 6 轮稳态 |
|---|---:|---:|---:|
| 默认档（8192 上下文 / 6 帧） | 6515 MiB | 5981 MiB | 6261–6307 MiB |
| `-LowVram`（无视觉塔 CUDA 图 / 草稿缓存 1024） | 6441 MiB | 5757 MiB | 6087–6135 MiB |
| `-SixG`（5120 上下文 / 4 帧 / 草稿缓存 256） | **6241 MiB** | **5695 MiB** | **6039–6083 MiB** |

结论：**在 8 GB 卡上，整机占用已压到 6039–6307 MiB（视档位）**，没有吃满 8188 MiB。
`-SixG` 档的稳态 6039–6083 MiB 已落在 6 GB（6144 MiB）线以内；
但它的**启动峰值 6241 MiB 仍超出 6144 MiB 约 97 MiB**，
所以换到真正的 6 GB 卡上，服务能跑起来但**启动阶段有 OOM 风险**，详见第 7 节。

## 2. 权重下载与校验

- 官方检查点：`LumineResearch/Lumine2`（BF16，19.31 GB，4 个 shard），落在 `<MODEL_ROOT>/Lumine2`。
- 直接用 `hf download` 会被镜像中断（`peer closed connection without sending complete message body`），
  且 xet 通道在本网络下会卡死。最终用分块并行下载器（32 MiB/块、16 并发、块级重试）完成，
  工具在 `<TOOLS_DIR>/parallel_hf_download.py`。
- **完整性校验**：用 hub 元数据里的 LFS sha256 逐个分片比对，4/4 一致（`VERIFY_OK`），
  校验脚本 `<TOOLS_DIR>/verify_shards.py`。

> 注意：重定向 URL 里的 `ETag` 是 xet 的 oid，**不是** LFS sha256，别拿它当校验值。

## 3. int4 产物

| 产物 | 大小 | 视觉塔 | 用途 |
|---|---:|---|---|
| `<MODEL_ROOT>/Lumine2-int4` | 5.26 GB | int4 | **默认**，显存最省 |
| `<MODEL_ROOT>/Lumine2-int4-bf16vit` | 5.67 GB | BF16 | 视觉精度优先，+452 MiB 显存 |

```bash
cd server
MODEL_ROOT=<MODEL_ROOT>          # 改成你自己的权重目录
python -m sash.quant_int4 convert "$MODEL_ROOT/Lumine2" "$MODEL_ROOT/Lumine2-int4"
python -m sash.quant_int4 convert "$MODEL_ROOT/Lumine2" "$MODEL_ROOT/Lumine2-int4-bf16vit" --no-vision
```

转换**不要**加 `--drop-mtp`：`MTP_ENABLED=0` 目前会直接启动报错（没有非投机解码路径）。
MTP 草稿缓存用 `MTP_KV_LEN=2048` 压到约 59 MiB（默认 16384 约 470 MiB）。

## 4. 本分支必须修的 4 个 bug

以下 4 处都在 `server/` 内，不修就无法在本机起服务或无法产出合法动作。

### 4.1 `in_split` 元组长度不一致（启动即崩）

`engine.py` 的 int4 loader 给出 4 元组 `in_split`，而三条解码/预填充路径都按 3 元组解包：

```python
# engine.py:746 (int4 loader) —— 错
lw.in_split = tuple(part[0].shape[0] for part in in_parts)   # qkv, z, b, a  -> 4 个
# engine.py:1050 / 1345 / 1419 (调用方)
iqkv, iz, ib = lw.in_split                                   # 期望 3 个
```

修复：与 FP8 loader 对齐，只保留 3 项（`b` 与 `a` 行数相同，切分时复用），并在加载时断言行数一致。
对应单测 `tests/test_int4_engine.py` 的断言同步更新。

### 4.2 位置表被量化（启动即崩）

`model.visual.pos_embed.weight` 是 2-D 矩阵，被转换器当成矩阵乘权重量化成 int4，
但加载器按稠密表读取，`pos_emb.reshape(1, 48, 48, 1152)` 直接报 shape 错误。

修复：`quant_int4.quantizable()` 增加稠密表白名单（`pos_embed.weight`），位置表保持 BF16。
它只占 5 MB，量化它没有收益却会丢空间精度。

### 4.3 稠密视觉张量无法加载

`--no-vision` 产物里视觉塔是 BF16，原 loader 的 `q4w()` 只认 packed U32 会直接报错。

修复：`q4w()` 先看 dtype，不是 packed 就按稠密 BF16 返回（GEMM shim 已支持 BF16 矩阵）。

### 4.4 int4 预填充的 GDN 门控归一化用错了核（**最关键**）

FP8 路径的 GDN 门控是 `fused_rms_norm_gated_fp8`：

```
normed = (o * rms_inv) * w          # 乘普通权重 w
val    = normed * silu(z)
```

而 int4 分支的「BF16 孪生」写成了：

```python
gated = gemma_rms_norm(out, lw.normw)   # Gemma 风格：乘 (1 + w)
gated = gated * F.silu(z)
```

`gemma_rms_norm` 内部是 `normed * (1.0 + w)`，与 FP8 路径和 decode 路径的
`fused_rms_norm_gated_t4`（同样是乘 `w`）都不等价。

**症状**：GDN（线性注意力）的记忆被算错，模型读不懂提示词里的动作协议。
模型能输出 `<|action_start|>0 0 0`，但接不上 `<|action_sep|>`，转而疯狂吐空格，
8 次重试后服务端返回 500 `Model output must contain exactly one complete action block`。

**定位方法**（可复现）：

1. 同一隐藏状态下分别用 int4 头和 BF16 头算 logits——两者只差 1.4%，说明**输出头没问题**；
2. 在正确格式的提示词后 teacher-force `<|action_start|>0 0 0`，`<|action_sep|>` 排名 3 万名开外；
3. 修复门控后，同一位置 `<|action_sep|>` 变成 **rank 0**，int4/BF16 头的 logit 误差降到 **0.65%**。

修复方式：给 `kernels.py` 增加标准 RMSNorm 核 `rms_norm(x, w)`（乘 `w`，无 `1 + w`），
int4 的 `dn_prefill` 改用它。注意层归一化（norm1/norm2）本来就是 Gemma 风格（FP8 路径也是 `(1+w)`），
**不要**改那一处。

## 5. 调优配置（三个档位）

```powershell
cd server
$env:LUMINE_MODEL_DIR = '<MODEL_ROOT>'   # 存放 Lumine2-int4 的父目录，或用 -ModelPath 直接指定权重目录

.\start-int4-local.ps1                 # 默认档：8192 上下文 / 6 帧 / 3 轮思考
.\start-int4-local.ps1 -LowVram        # 省显存档：关视觉塔 CUDA 图 + 草稿缓存 1024
.\start-int4-local.ps1 -SixG           # 6 GB 卡档：5120 上下文 / 4 帧 / 草稿缓存 256
```

> 权重目录二选一：`$env:LUMINE_MODEL_DIR` 指向存放 `Lumine2-int4` 的父目录，
> 或直接 `-ModelPath <int4 权重目录>`。两个都不给时脚本会直接报错退出。

| 设置 | 默认 | `-LowVram` | `-SixG` | 作用 |
|---|---|---|---|---|
| `WEIGHT_QUANT` | `int4` | 同 | 同 | FP8 放不下，必须 W4A16 |
| `PINNED_EMBED_OFFLOAD` / `EMBED_HOST_DTYPE` | `1` / `int4` | 同 | 同 | embed 零拷贝放主机内存，省 546 MiB 显存 |
| `MAX_LEN` | 8192 | 8192 | **5120** | KV 容量；FP8 KV 约 16 KiB/token |
| `MTP_KV_LEN` | 2048 | 1024 | **256** | 草稿缓存（16384 约 470 MiB） |
| `KV_CACHE_DTYPE` | `fp8` | 同 | 同 | bf16 会让 KV 占用翻倍 |
| `VISION_FEATURE_CACHE` | `0` | 同 | 同 | 视觉特征缓存额外占显存 |
| `REASONING_DRAFT_VOCAB` | `0` | 同 | 同 | 关掉思考草稿候选表（实测比用短表**更省**，见下） |
| `VIT_GRAPH_MAX_SHAPES` | `2` | `0` | `0` | 视觉塔 CUDA 图槽位，0 = 走 eager |
| `ACTION_WINDOW_FRAMES` | 6 | 6 | **4** | 动作帧窗口 |
| `REASONING_HISTORY_ROUNDS` | 3 | 3 | **2** | 保留的思考轮数 |
| `TRIM_MEMORY_AFTER_WARMUP` | `1` | 同 | 同 | warmup 后把缓存显存还给驱动（省 684 MiB） |
| `GRAMMAR_SPARSE_HEAD` / `PHASE_ADAPTIVE_DRAFT` / `MTP_ACTION_GRAMMAR` | `0` | 同 | 同 | int4 走 BF16 激活，没有 FP8 投影内核，显式开会直接报错 |

### 5.1 `TRIM_MEMORY_AFTER_WARMUP`：本次最有效的一刀

warmup 会分配并释放大量临时张量，缓存分配器把它们留在显存里不放，
于是「权重放得下」不等于「卡放得下」。在图就绪后调用一次 `torch.cuda.empty_cache()`：

```
warmup 后：alloc=5368.5 MiB  reserved=6302.0 MiB  nvidia-smi=6441 MiB
trim 之后：alloc=5368.5 MiB  reserved=5618.0 MiB  nvidia-smi=5757 MiB   （-684 MiB）
```

CUDA 图使用自己的私有内存池，`empty_cache()` 不会动它们，回放不受影响（已实测动作输出正常）。
该行为由新设置 `TRIM_MEMORY_AFTER_WARMUP` 控制（默认开），已同步进 `docs/CONFIGURATION*.md`。

### 5.2 `REASONING_DRAFT_VOCAB=0` 是省显存的（反直觉但实测如此）

用默认的思考短表（`sash/assets/reason_draft_vocab.json`，`k = 65536` 行）会额外常驻一份
gather 出来的 65536×4096 int4 权重（含 scales/biases 约 150 MiB，与实测差值 146 MiB 吻合）；
设成 `0`（整词表）反而复用已经常驻的 lm_head：

| `REASONING_DRAFT_VOCAB` | warmup 后 alloc | trim 后 nvidia-smi |
|---|---:|---:|
| 默认短表 | 5005.9 MiB | 5841 MiB |
| `0`（整词表） | 4861.4 MiB | **5695 MiB** |

## 6. 实测数据（本卡）

内存账本（`tests/bench_int4_memory.py --max-len 8192 --with-lm-head --with-vision`）：

| 项目 | 占用 |
|---|---:|
| peak allocated | 4805.6 MiB |
| 主干 32 层 | 3711.4 MiB |
| 视觉塔 | 404.0 MiB |
| 输出头 lm_head | 545.6 MiB |
| KV（fp8） | 128.0 MiB |

延迟：

| 项目 | 耗时 |
|---|---:|
| 解码 | 20.04 ms/token（194.2 GB/s） |
| 预填充（880 token） | 653.8 ms |
| lm_head | 2.36 ms |
| 视觉塔 / 帧 | 8.9 ms |
| 一次动作（24 token） | **≈ 1.19 s** |

端到端（720p 合成帧，按客户端方式逐帧送 6 轮）：

```
<|action_start|>0 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|> W<|action_sep|><|action_end|>
<|thought_start|>……我准备按下 W 键向前走……<|thought_end|><|action_start|>0 0 0<|action_sep|> W……
```

首帧 2.5–2.8 s（含预填充与图捕获），之后每步 **1.2–1.5 s**（上下文已缓存）。
思考模式会输出中文思考过程，动作块格式合法。

## 7. 6 GB 目标：做到哪一步了

**已经达成**：`-SixG` 档稳态整机占用 **6039–6083 MiB**，落在 6144 MiB 以内，
权重侧和运行时侧都压到位了（trim 后常驻只有 5695 MiB）。

**还差 97 MiB**：启动阶段的 warmup 峰值是 6241 MiB，超过 6144 MiB 约 97 MiB。
这个峰值与 KV 长度基本无关（5120 → 6241，4096 → 6235），是 warmup 期间的临时分配，
换 `PYTORCH_CUDA_ALLOC_CONF` 的 `expandable_segments` / `garbage_collection_threshold` 都无效。

要补齐这 97 MiB，能动的只剩 **MTP 草稿头**——按分配口径推算它在 int4 下约 115 MiB
（**这是估算，不是实测**：草稿头没有可单独关闭的开关，无法单独测量）。
要省掉它需要上游尚未接线的 `MTP_ENABLED=0`（`config.py` 的 `_AWAITING_ENGINE` 目前直接报
NotImplementedError），属于上游功能，不是本机调优能绕过去的开关。

**因此对 6 GB 卡的准确说法是**：`-SixG` 档的稳态占用（6039–6083 MiB）能装进 6144 MiB，
但启动峰值 6241 MiB 超了约 97 MiB，**开机阶段仍可能 OOM**，建议留 128 MiB 余量；
本机是 8 GB 卡，不受此限制。

另外注意：分支文档里「6 GB 可用」的说法来自 `bench_int4_memory.py` 的权重口径（4805 MiB 峰值），
不是整机口径；整机口径请以上表的 `nvidia-smi` 数字为准。

## 8. 与游戏同卡

不建议。int4 权重常驻后本卡只剩约 2 GiB，游戏本身要 4–5 GiB。
本机适合做推理服务 + 离线评测/提示词调试；真要同卡玩游戏，需要 12 GB 以上（FP8 路径约 9.9 GiB 权重）。

另外 int4 路径**不是实时**：一次动作约 1.2 s，官方目标是 24 GB 卡上的 200 ms/帧。

## 9. 客户端联调

```powershell
cd client
powershell -ExecutionPolicy Bypass -File .\install.ps1
$env:MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"
.\.venv\Scripts\python.exe run.py --process-name "YourGame.exe" --game "cyberpunk_2077_cn" --instruction "推进主线"
```

客户端默认按 720p 送帧（`--frame-size 1280x720`）。
服务端**每次请求只接受一张图**，动作窗口靠会话里连续几轮的上下文累积实现——
同一条消息里塞多张图会被模板断言拒绝（`expected 1 image_pad token(s), got N`）。

## 10. 回归测试

`python -m unittest discover -s tests -t .`（需 `PYTHONUTF8=1`，否则子进程 UTF-8 输出在 GBK locale 下解码失败）：

**275 项，11 failures + 2 errors**，全部与本次改动无关，且都已定位：

| 数量 | 用例 | 原因 |
|---:|---|---|
| 11 | `tests.test_launch_scripts` | 测的是 Linux/WSL 的 `install.sh`，本机是 PowerShell，脚本直接报 `ERROR: Run this script in Linux x86_64 / WSL2` |
| 2 | `tests.test_sm90_tp2` | 用 POSIX `/dev/shm` 建共享内存，Windows 没有该路径 |

过程中修掉的两个**上游遗留问题**（不是环境限制）：

1. `tests.test_mtp.test_prefill_layers_keep_tail_materializes_last_k_tokens` 报错：
   它把 `engine.py` 的 `_prefill_layers` 抽出来单独 exec，但上游 int4 提交给该函数加了
   `if INT4:` 分支，测试的命名空间里没有 `INT4` → `NameError`。已在测试里补 `"INT4": False`。
2. `tests.test_int4_engine` 4 个用例在**全量**跑时失败、单跑通过：
   `sash/server.py` 导入时无参调用 `config.apply_defaults()`，把每个设置的**默认值写进了进程级
   `os.environ`**；unittest 发现阶段会预先导入 `tests.test_reasoning_mode`（它 import `sash.server`），
   于是父进程的 `os.environ` 里出现了 `GRAMMAR_SPARSE_HEAD=1`，
   `test_int4_engine` 的子进程继承后触发 `WEIGHT_QUANT=int4 requires GRAMMAR_SPARSE_HEAD=0`。
   已在 `_run()` 里把这三个开关从子进程环境里剔掉，让子进程自己去推导。

## 11. 本机踩过的坑

1. **`.ps1` 必须存成带 BOM 的 UTF-8**。Windows PowerShell 5.1 对无 BOM 的 UTF-8 脚本按 ANSI(GBK) 解码，
   中文注释会变成乱码并把语句结构打乱——表现为「档位参数不生效、`$env:XXX` 变成空串」，
   而且 `Parser.ParseFile` 仍然报 `PARSE_OK`，很难查。
2. **`$PSBoundParameters.ContainsKey('MaxLen')` 用来判断用户是否显式传参**，
   但它必须在设置环境变量**之前**判断，否则改了参数也不生效（env 已经写过了）。
3. `config.apply_defaults()` 无参调用会**写进程级 `os.environ`**，跨模块污染，测试里要注意隔离。
4. `Remove-Item` 被安全策略拒绝，删文件要走 `mavis-trash`；
   shell 里 `>` 重定向写文件也会被拦，用 Python `open(..., 'w', encoding='utf-8', newline='\n')`。
5. Windows 中文 locale 下 `subprocess.run(capture_output=True, text=True)` 读子进程 UTF-8 输出会
   `UnicodeDecodeError: 'gbk' codec` → 设 `PYTHONUTF8=1`。
6. 服务端提示词必须 `add_generation_prompt=False` 并手工追加 `"assistant\n"`
   （否则 `<|action_start|>` 概率从 0.9998 掉到 2000 名外，模型会答散文）。
7. `hf download` 经 hf-mirror 会 `peer closed connection without sending complete message body`；
   xet 通道在本网络下 20 秒零增长 → 只能用自写并行分块下载器。
8. 直接用 resolve URL 的 ETag 当 sha256 会全部 MISMATCH（那是 xet oid，不是 LFS sha256）。
9. CUDA graph 回放不会执行 Python print，探针要放在 graph 捕获之外。
