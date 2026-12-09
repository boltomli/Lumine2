# Lumine 2 本机调优报告（RTX 4050 Laptop / 6 GB）

> 本文记录在 **Windows 11 + RTX 4050 Laptop（6141 MiB，SM89，20 SM）** 上，
> 用本分支的 int4（W4A16）路径把官方 checkpoint 跑起来的完整流程、实测数据与踩坑。
> 6 GB 卡的结论与 8 GB 卡（见 [`LOCAL_TUNING_RTX4060.zh-CN.md`](LOCAL_TUNING_RTX4060.zh-CN.md)）
> **不同**：720p 在本机会掉进 WDDM 共享内存回退，必须用 640×360。

## 1. 本机配置

| 项目 | 值 |
|---|---|
| OS | Windows 11 x64 |
| GPU | NVIDIA GeForce RTX 4050 Laptop（Ada，SM89，20 SM） |
| 显存 | **6141 MiB**（其中 Windows 桌面常驻约 **1.06 GiB**，`torch.cuda.mem_get_info()` 空闲约 **5080 MiB**） |
| 内存 / 磁盘 | 20.8 GB / 72 GB 可用 |
| Python / torch | 3.13.18 / 2.12.0+cu130（venv 在 `server/.venv-windows`） |

关键差异：本机显存只有 6 GB，且**桌面已经占掉约 1 GiB**，可用余量比同级别裸机紧张得多。

## 2. 模型处理流程（四步，全部可复现）

```bash
cd server
MODEL=c:/models/Lumine2            # 官方 BF16 checkpoint（19.31 GB，4 个 shard）
ART=c:/models/Lumine2-int4         # int4 产物

# 1) 校验权重：用 hub 的 LFS sha256，而不是重定向 URL 的 ETag
python - <<'PY'
import hashlib, json, pathlib, urllib.request
root, rev = pathlib.Path("c:/models/Lumine2"), "64536d015fde3c5b519b05b314ada4c64beb646f"
url = f"https://hf-mirror.com/api/models/LumineResearch/Lumine2/tree/{rev}?recursive=true"
lfs = {e["path"]: e["lfs"] for e in json.load(urllib.request.urlopen(url)) if e.get("lfs")}
for name, meta in sorted(lfs.items()):
    path = root / name
    if not path.is_file():
        print("MISSING", name); continue
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(64 << 20), b""):
            digest.update(block)
    print("OK  " if digest.hexdigest() == meta["oid"] else "FAIL", name)
PY

# 2) 装得下吗？只读 header
python -m sash.quant_int4 plan --model-path $MODEL --ctx 2048 --vram-mib 6141

# 3) 生成 int4 产物（流式，峰值主机内存 < 几百 MiB；本机约 50 秒）
python -m sash.quant_int4 convert $MODEL $ART

# 4) 起服务并发一帧
python smoke-int4-local.py --model $ART --frame 640x360 --turns 3 --max-len 2048 --mtp-kv 128
```

本机实测结果：

| 项目 | 值 |
|---|---|
| 产物大小 | **5 630 813 536 B（5.24 GiB）** |
| 张量 / int4 矩阵 | 1457 / 341（MTP 头保留，`dropped_mtp_tensors=0`） |
| 量化抽样误差 | 最差单矩阵相对 L2 **0.148**（ViT `blocks.0.attn.qkv`），典型 ≈0.09 |
| 转换耗时 | ≈50 s（读 17.7 GB + 写 5.24 GB） |
| 权重账本（`plan`） | FP8 ≈ **10 883 MiB 装不下** → int4 权重 5370 MiB，embed 驻留主机后 4824 MiB |

## 3. 启动档位

6 GB + 桌面占用 1 GiB 的可用配置（等价于 `start-int4-local.ps1 -SixG` 再压一档）：

| 设置 | 值 | 原因 |
|---|---|---|
| `WEIGHT_QUANT` | `int4` | FP8 常驻 ≈10.9 GiB，6 GB 不可能 |
| `PINNED_EMBED_OFFLOAD` / `EMBED_HOST_DTYPE` | `1` / `int4` | embed 放锁页主机内存，省 546 MiB 显存 |
| `MAX_LEN` | **2048** | FP8 KV 16 KiB/token；提示词 895 + 图像 token 必须放得下（见下） |
| `MTP_KV_LEN` | **128** | 草稿缓存 16384→128，约 470 MiB → 4 MiB |
| `KV_CACHE_DTYPE` | `fp8` | bf16 会翻倍 |
| `VISION_FEATURE_CACHE` / `REASONING_DRAFT_VOCAB` | `0` / `0` | 视觉特征缓存与思考短表都额外吃显存 |
| `VIT_GRAPH_MAX_SHAPES` | `0` | 视觉塔不建 CUDA 图（省约 430 MiB） |
| `TRIM_MEMORY_AFTER_WARMUP` | `1` | warmup 后把缓存还给驱动（本机省 160 MiB） |
| `GRAMMAR_SPARSE_HEAD` / `PHASE_ADAPTIVE_DRAFT` / `MTP_ACTION_GRAMMAR` | `0` | int4 走 BF16 激活，没有 FP8 投影核，显式开会直接报错 |

`SKIP_ENGINE_WARMUP` 两种选择，按用途定：

| 取值 | 启动到 ready | 首帧 | 适合 |
|---|---:|---:|---|
| `1`（跳过 warmup） | **17–30 s** | +50–70 s（首次请求触发 Triton JIT） | 调脚本、只跑几帧 |
| `0`（默认 warmup） | **200–222 s** | 2.3 s | 长期常驻、跑数据集 |

> `MAX_LEN` 必须 ≥ 系统提示 895 tok + 图像 token + 输出预算。
> 本机验证：`MAX_LEN=1024` + 640×360（1141 tok）直接返回 **HTTP 507**（容量不足）；
> 图像 token 数实测 220@640×360、880@1280×720。

## 4. 实测

### 4.1 显存（`nvidia-smi`）

| 阶段 | 占用 |
|---|---:|
| ready（warmup + trim 后） | **5643 MiB** |
| 送帧时 | 5865 MiB |
| 全过程峰值 | **5907 MiB / 6141 MiB**（余量约 234 MiB） |

重量构成（`bench_int4_memory.py` 口径）：主干 3711 + 视觉塔 404 + 输出头 546 + KV(2048) 32 MiB，
embed 546 MiB 在主机锁页内存里。

### 4.2 端到端（640×360，`--no-reasoning`，连续三轮同一会话）

| 轮次 | prompt tok（缓存） | prefill | decode | 墙钟 | 显存 |
|---|---|---:|---:|---:|---:|
| 1 | 1141（0） | 1939 ms | 240 ms | **2.28 s** | 5865 MiB |
| 2 | 249（1，前缀复用） | 462 ms | 240 ms | **0.72 s** | 5865 MiB |
| 3 | 249（2） | 469 ms | 243 ms | **0.73 s** | 5865 MiB |

动作块合法（静态房间截图 + 通用指令，输出全零动作为正常）：

```
<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>
```

decode 稳定在 240 ms / 13 token ≈ **18 ms/token**（含 MTP 投机解码，2/3 接受率）。

### 4.3 1280×720 在本机会失效（重要）

同样 `MAX_LEN=2048`，只把帧换成 1280×720（图像 token 880，prompt 1801）：

| 帧 | prompt tok | prefill | decode | 墙钟 |
|---|---:|---:|---:|---:|
| 640×360 | 1141 | 1.9 s | 240 ms | **2.3 s** |
| 1280×720 | 1801 | **25–45 s** | 234 ms | 25–45 s |

判断：**不是算力问题，是显存不够导致 WDDM 共享内存回退**。

* decode 完全没变（240 ms vs 234 ms）——常驻权重与 KV 都还在显存里；
* 只有 prefill 逐 token 慢约 11 倍（1.7 ms/tok → 14–25 ms/tok），prefill 恰好是临时分配最大的阶段；
* 峰值 5907/6141 MiB，只剩 234 MiB 余量；1801 token 的 fla / 注意力临时张量（数百 MB 量级）放不下。

同一份产物在 8 GB 卡（RTX 4060 Laptop，[另一份报告](LOCAL_TUNING_RTX4060.zh-CN.md)）上 720p 是正常速度，
所以结论是**余量问题**而非代码问题。要在这台机器上跑 720p，需要腾出 ≥800 MiB 显存
（关掉浏览器等占用 GPU 的程序），或者把服务放到 8 GB 以上的卡上。

## 5. 与 8 GB 卡报告的差异

| 项目 | RTX 4060 8 GB | RTX 4050 6 GB（本文） |
|---|---|---|
| 总显存 / 桌面占用 | 8188 / ≈0 MiB | 6141 / ≈1060 MiB |
| 720p 每步 | 1.2–1.5 s（可用） | 25–45 s（共享内存回退，不可用） |
| 可用帧尺寸 | 1280×720 | **640×360** |
| 每步 | 1.2–1.5 s | 0.72–2.28 s |
| `-SixG` 稳态 / 启动峰值 | 6039–6083 / 6241 MiB | 5643 / 5907 MiB（本机因 `MAX_LEN=2048` 更低） |

## 6. 踩坑记录

1. **镜像站会为不存在的文件写 15 字节的 `Entry not found`**。用 curl 按清单抓取时，
   `special_tokens_map.json` / `generation_config.json` / `vocab.json` / `merges.txt`
   在上游仓库里并不存在，于是落盘成了这句话；转换器把它们原样复制进产物，
   之后 tokenizer 加载直接 `JSONDecodeError: Expecting value: line 1 column 1`。
   **删掉这 4 个文件即可**（`tokenizer.json` + `tokenizer_config.json` 已足够）。
2. **服务端只解 JPEG**：直接把 `tests/test_data/screenshots/room.png` 发过去会得到
   `decode_jpeg ... Not a JPEG file: starts with 0x89 0x50`。测试脚本先把帧重编码成
   1280×720/640×360、quality 95 的 JPEG（与客户端一致）。
3. **venv 目录名不统一**：本机是 `server/.venv-windows`，8 GB 机器上是 `server/.venv`。
   `smoke-int4-local.py` 会按“当前解释器 → 两个候选路径”的顺序自动挑。
4. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 在 Windows 上不支持（会有
   `UserWarning: expandable_segments not supported on this platform`），不要指望它救碎片。
5. `MAX_LEN` 设得比 prompt 短会返回 **HTTP 507**（`Insufficient Storage`），不是 400。

## 7. 复现

```bash
cd server
python smoke-int4-local.py --model c:/models/Lumine2-int4 --frame 640x360 \
    --turns 3 --max-len 2048 --mtp-kv 128          # 常驻：先 warmup（约 200 s）
python smoke-int4-local.py --model ... --no-warmup  # 快速起：17–30 s，首帧补 JIT
```

脚本自己拉起 `sash.server`、等 `/health`、逐轮发帧，并回读 `server.jsonl` 里的
`prefill_ms` / `decode_ms` / 缓存命中和 `nvidia-smi` 峰值；不需要游戏客户端。
