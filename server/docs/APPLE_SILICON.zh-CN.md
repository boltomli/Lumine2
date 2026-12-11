<h1 align="center">Apple Silicon 上的 Lumine 2（int4 / MLX）</h1>

<p align="center"><a href="APPLE_SILICON.md">English</a> · <strong>简体中文</strong> · <a href="INSTALL.zh-CN.md">安装指南</a></p>

本页描述 `server/tools/` 下的 Mac 服务端：它如何在 Apple Silicon 上跑 int4 权重、一轮请求的完整流程、每个参数花掉多少毫秒，以及遇到「智能体只看着不动手」时该查哪一处。

---

## 1. 一轮请求的完整流程

```
  游戏客户端 lumine2_client
        │  system prompt（解谜模板）+ 一帧截图（data:image/jpeg）+ max_tokens
        ▼
  POST /v1/chat/completions
        ▼
  apple_server._run_turn
        │
        ├─ ① 解码图片 → 按 --frame-size 降到上限（服务端强制）
        │
        ├─ ② 会话：MLXSession.turn()
        │      ├─ 增量 mRoPE 位置（RopeTracker，O(1) 增量，不重扫全序列）
        │      ├─ 窗口：SlidingKVCache 保留最近 N 轮的行，旧的整轮驱逐
        │      ├─ prefill：只灌新的一帧（约 225 个视觉 token @640x360）
        │      └─ decode：思考门（_ThinkingGate）+ 双相采样（_PhaseSampler）
        │
        ├─ ③ 校验动作包络（sash.protocol.action_validation）
        ▼
  回复  <|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>键…<|action_end|>
        ▼
  客户端 parse_output → 6 个时间片的动作
```

关键点：**同一段 system prompt 只灌一次**。服务端的会话跨请求保留 KV 缓存，每轮只新增「一帧 + 上一轮的回答」。所以第 2 轮起比第 1 轮快得多。

### 预热（warmup）

系统提示约 1250 token，在 M4 上灌一次要 6～7 秒——比一整轮允许的时间还多。所以客户端在**游戏开始前**把提示词交给服务端（`POST /warmup`），服务端趁游戏还没开始把它灌好，第一个请求就只需要灌新的一帧（12.1s → 4.5s）。

拿到热前缀有两条路，要求是一样的：提示词必须和客户端发的一模一样。

- `POST /warmup`（游戏客户端走这条）：客户端把自己拼好的提示词发过去，服务端负责灌。不用管文件。
- `--warmup-prompt-file`（服务端启动时走这条）：文件里必须是**拼好的**提示词。
  `python -m lumine2_client --dump-prompt /tmp/prompt.txt` 写出的就是这份文件——占位符
  已填、节奏说明已追加。

提示词对不上就不算预热：服务端会在第一个请求时重建会话，预填又落回那个动作里。

`POST /reset` 丢弃的是对话，不是长期指令：只装了预填提示词的会话会保留它，所以客户端
启动时那一次重置不会把预填又付一遍。

---

## 2. 五秒预算花在哪

M4 / 16 GB 实测（解谜提示、640x360）：

| 段 | 代价 | 由谁决定 |
|---|---|---|
| prefill 新帧 | 1.8s（640x360）／6.4s（1280x720） | `--frame-size` |
| decode 思考+动作 | 52 ms/token | `--thinking-budget-tokens` |
| 每轮新增行数 | 约 340 行（640x360） | 帧尺寸 |
| 缓存越大，每 token 的 attention 越贵 | 缓存 1.5k 行时 51ms，4.6k 行时 52ms | `--window-turns` |

所以预算公式大致是：

```
一轮 ≈ 1.8s（prefill） + (思考 token + 动作 token) × 52ms
```

1280x720 一帧是约 900 个视觉 token，灌进去要 6.4 秒，光这一项就超预算——这和 CUDA 侧 360p / 720p 两个 int4 profile 的取舍是同一件事。

---

## 3. 服务端参数

```bash
cd server
python tools/apple_server.py --model ../models/Lumine2-int4 --port 8081 \
    --warmup-prompt-file ../client/prompts/games/puzzle_generic_cn.txt \
    --warmup-instruction "找出房间里的钥匙。"
```

上面这条命令用的就是解谜档默认值。其余可调项：

| 参数 | 默认 | 作用 |
|---|---|---|
| `--frame-size` | `640x360` | 服务端接受的最大帧，**更大的会被降采样**。帧是每轮最贵的一段，1280x720 的光预填充就要 6.4s |
| `--force-thinking-steps` | `1` | 每轮都先思考。1 = 每轮思考；N = 连续 N-1 轮没思考就强制一次；≤0 交给模型自己决定 |
| `--thinking-budget-tokens` | `32` | 思考长度上限（token）。这是保护每轮时间的闸门 |
| `--window` | `slide` | 窗口满了怎么办：`none` 重置会话；`slide` 丢掉最旧几轮的行、保留递归状态；`rebuild` 回滚递归状态并重灌保留的轮次 |
| `--window-turns` | `16` | 窗口保留多少轮。轮数越多，智能体能记住的「试错记录」越多 |
| `--max-len` | `8192` | KV 容量上限（token）。必须装得下系统提示 + 窗口里的轮次 |
| `--max-output-tokens` | `256` | 服务端对单次回复的上限；请求可以要更少，不能要更多 |
| `--reasoning-temperature` / `--reasoning-top-p` | `1.0` / `0.95` | 思考段的采样 |
| `--action-temperature` / `--action-top-p` | `1.0` / `0.99` | 动作段的采样 |
| `--no-reasoning` | 关 | 即时模式：只出动作，不思考 |
| `--warmup-prompt-file` / `--warmup-instruction` | 空 | 启动时预填的系统提示 |

`/health` 会报告当前生效的全部参数，客户端也从那里读模式。模式、采样与帧上限都归服务端，客户端只负责送观察和执行动作。完整分工见[客户端与服务端契约](CONTRACT.zh-CN.md)。

---

## 4. 客户端参数

```bash
cd client
python -m lumine2_client --game puzzle \
    --model-api-url http://192.168.3.103:8081 \
    --frame-size 640x360 --step-interval 5
```

| 参数 | 说明 |
|---|---|
| `--frame-size` | 送给模型的帧尺寸。服务端也会再压一次，但**客户端先压更省带宽**；不传就是 1280x720 |
| `--step-interval` | 每隔几秒抓一帧、请求一次动作。0 = 服务端一答应就立刻下一轮。解谜建议 5，和服务端每轮 5 秒的预算对齐 |
| `--max-steps` | 跑多少步 |

客户端自带**停滞守卫**：连续 3 帧画面没变、且连续 3 步没有任何输入，就判定智能体卡住，注入一条提醒，并在最多 3 次后清空服务端上下文。所以「智能体不动」会表现成「反复重开」。

---

## 5. 采样：思考和动作不是一个温度

CUDA 服务端不是用一套参数采样整轮：思考段用 reasoning 的温度和 top-p，动作段用 action 的（见 `sash/kernels/phase_temperature.py`）。阶段从 `<|thought_start|>` 开始，到 `<|thought_end|>`、`<|action_start|>`、`<|action_end|>` 或 `<|im_end|>` 结束。Mac 侧按同样规则实现。

**贪心解码会让智能体原地踏步**：每步都取 argmax，模型会把同一个动作无限重放。实测 40 轮里 0 轮有按键，而思考里 11 次写着「我准备按下 E 键拾取」——说了要做，手不动。空动作让画面不变，客户端的停滞守卫随即把上下文清空，智能体从头再来，于是表现为「一直在观察，一段时间后就没操作了」。

思考门（`_ThinkingGate`）另外保证两件事：

* 思考未闭合时不允许打开动作块——模型想动手时，先强制写 `<|thought_end|>`，并且在思考持续期间把动作块的开头屏蔽掉；
* 思考态里屏蔽 `<|action_sep|>` / `<|action_end|>`（CUDA 动作语法约束的等价物），否则会出现「有内容没动作头」的回复，客户端解析不了。

屏蔽动作块的开头不只是为了分隔符：不屏蔽的话，模型可能在思考里打开**第二个**动作块，
而带两个动作块的回复不是客户端能执行的动作包络——那一轮会以报错收场，而不是给出一个动作。
屏蔽发生在「模型是否想动手」这个判断之后，因为被屏蔽的 token 恰好是模型再也选不到的那个。

---

## 6. 窗口与会话

* `slide`：每轮结束后驱逐最旧一轮的 KV 行，**保留递归状态**（GDN）。和 CUDA 的 `evict_turn_span` 语义一致，每轮 O(1)，最便宜。
* `rebuild`：驱逐时把递归状态一起回滚，并重灌保留的轮次。状态最干净，但重灌那一轮要几秒。
* `none`：不驱逐，缓存满了就重置会话。上下文最完整，但会越来越慢。

驱逐掉的行**保留原来的绝对位置**（不做 RoPE 反向旋转），所以保留部分的相位和它与新 query 的距离都是对的。

---

## 7. 排障

| 症状 | 先查 |
|---|---|
| 智能体只看不点 | `/health` 的 `reasoning_temperature` / `action_temperature` 是否为 1.0；贪心解码是这个症状的根因 |
| 动作一直重复 | 采样参数同上；另外看思考是否总被 `--thinking-budget-tokens` 截断 |
| 每轮超过 5 秒 | `x_timing` 里的 `prefill_s` vs `decode_s`：prefill 大是帧太大（`--frame-size`），decode 大是思考太长（`--thinking-budget-tokens`） |
| 首轮特别慢 | 预热没生效：提示词必须和客户端发的一模一样。`POST /warmup` 自己就保证了；用 `--warmup-prompt-file` 时文件里得是拼好的提示词 |
| 回复解析失败 | 服务端日志里的 `invalid reply`；多为思考未闭合或动作块缺头 |
| 服务端 500 | 看 `/tmp/apple_server_puzzle.log` 里 `[apple-server] invalid reply` 的原文 |

`x_timing` 同时出现在响应体和 `X-Evaluation-Timing` 头里（和 CUDA 服务端同名字段）。

---

## 8. 已知限制

* **帧尺寸是硬约束**。5 秒预算下只有 640x360 可行，模型看到的画面比游戏原生分辨率低。想看得更清楚，就得放宽到 9～10 秒一轮。
* **窗口 16 轮 ≈ 80 秒记忆**。再往上是延迟而不是显存先到顶：缓存到 6k 行时显存只多 100 MiB，但每 token 的 attention 变贵。
* **实时性**：一轮 5 秒，游戏以 200ms 一帧在跑，智能体实际是「每 5 秒决策一次」。这是 Mac 上 int4 模型的速度，不是协议问题。
