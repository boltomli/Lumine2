<h1 align="center">客户端与服务端契约</h1>
<p align="center">谁观察、谁决定、谁按键</p>
<p align="center"><a href="CONTRACT.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">服务端</a> · <a href="API.zh-CN.md">API</a> · <a href="CONFIGURATION.zh-CN.md">配置</a> · <a href="APPLE_SILICON.zh-CN.md">Apple Silicon</a></p>

本文档说明游戏客户端（`client/`）与模型服务端（`server/`，CUDA 或 Apple
Silicon）之间的契约：哪一方负责哪一个决定，双方都不需要猜。

<a id="the-split"></a>

## 1. 一句话概括分工

> **客户端负责观察与执行，服务端负责决定。**

游戏归客户端：它截屏、发送看到的画面、按下服务端给出的按键。模型归服务端：
它决定是否思考、如何采样、保留多少历史、接受多大的帧、什么样的回答才算合格。

由此推出一条规则：**凡是会改变模型行为的策略，都在服务端配置。** 客户端从
`GET /health` 读出来并照做。客户端不重复编码服务端已经拥有的策略，服务端也
不把自己能做的事推回给客户端。

<a id="routes"></a>

## 2. 四条接口

| 接口 | 用途 | 归属 |
|---|---|---|
| `GET /health` | 回报服务端的策略 | 服务端 |
| `POST /warmup` | 预填客户端的系统提示词 | 客户端发起，服务端执行 |
| `POST /v1/chat/completions` | 送一次观察，换一次决策 | 双方 |
| `POST /reset` | 丢弃会话（KV cache、思考历史） | 客户端发起，服务端执行 |

其余的一切——采样、窗口大小、帧上限、思考预算——都是服务端配置，不属于请求。

`POST /warmup` 是可选的：Apple Silicon 服务端提供它，客户端收到 404 就照常
运行。

<a id="ownership"></a>

## 3. 各管各的

| 决定 | 归属 | 在哪里设置 | 客户端如何得知 |
|---|---|---|---|
| 评测模式：`reasoning` 或 `instant` | 服务端 | `--reasoning` / `--no-reasoning` | `/health` 的 `reasoning` |
| 思考门与思考预算 | 服务端 | `--force-thinking-steps`、`--thinking-budget-tokens` | `/health`（信息性） |
| 采样：temperature、top-p、分阶段 | 服务端 | `--reasoning-temperature`、`--action-top-p` 等 | `/health`（信息性） |
| 思考历史与动作帧窗口 | 服务端 | `--reasoning-history-rounds`、`--action-window-frames` | `/health` 的 `reasoning_history_rounds` |
| 接受的最大帧 | 服务端 | `--frame-size` | `/health` 的 `frame_size` |
| 单次回复的输出预算 | 服务端 | `--max-output-tokens`、`SERVER_MAX_OUTPUT_TOKENS` | `/health` 的 `max_output_tokens` |
| 动作包络校验 | 服务端 | 始终开启 | 不合格的动作不会到达客户端 |
| 截屏、注入提示 | 客户端 | `--frame-size`、`--step-interval` | — |
| 系统提示词（模型被告知什么） | 客户端 | 提示词文件、`--instruction` | — |
| 把鼠标位移变成实际移动 | 客户端 | `--mouse-granularity` | — |
| 按键与移动鼠标 | 客户端 | 协议规定 | — |
| 何时重置会话 | 客户端 | `--stall-streak`、`--stall-resets` | — |

有两条结论需要写清楚：

- **模式不能按请求协商。** 请求里可以带 `action_only`，但只能与服务端一致；
  与服务端模式矛盾的值返回 **HTTP 400**，而不是悄悄在客户端背后切换模式。
- **帧尺寸上限归服务端。** 客户端会被要求发小帧（省带宽、省 CPU），但真正
  执行上限的是服务端，因为每次回复的时间预算在服务端手里。

提示词归客户端，这会影响到第一个动作：预填约 1700 个提示词 token 要十秒左右，
比一次动作允许的时间还长。所以客户端在游戏开始前把提示词交给服务端一次
（`POST /warmup`），服务端趁游戏还没开始把它预填好。第一个动作就只需要为自己
那一帧付费。

<a id="request"></a>

## 4. 请求

```json
{
  "model": "Lumine2",
  "messages": [
    {"role": "system", "content": "<完整系统提示>"},
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}]}
  ],
  "max_tokens": 512,
  "stream": false
}
```

| 字段 | 含义 |
|---|---|
| `messages[0]` | 系统提示词。它决定用哪份提示词、哪种历史策略；换提示词等于换会话。 |
| `messages[-1]` | 当前观察：一帧画面，外加一条只对本轮有效的文字提示。 |
| `max_tokens` / `max_completion_tokens` | 是对预算的请求，不是命令；服务端会按自己的上限夹紧。 |
| `stream` | `false` 返回一条校验过的回复；`true` 返回 SSE，整轮校验通过后才发出。 |
| `model` | 仅作信息；服务端只提供它启动时加载的模型。 |
| `action_only` | 可选。必须与服务端模式一致，否则 HTTP 400。 |
| `observation_index` | 可选，放在最后一条消息上。服务端把它留在历史里，客户端就能把日志中的思考轮次与自己保存的帧对上。 |

服务端只读第一条和最后一条消息；`messages` 里更早的轮次会被忽略——历史归服务端。

<a id="response"></a>

## 5. 响应

```json
{
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "<动作包络>"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 1249, "completion_tokens": 48, "total_tokens": 1297},
  "reasoning_context": {"history": []}
}
```

- `choices[0].message.content` 是**动作包络**（见第 7 节）。它在
  `<|action_end|>` 处结束：聊天信封标记 `<|im_end|>` 不属于协议，不会发布。
- `reasoning_context` 在思考模式下必定存在，内容是服务端实际使用的稀疏前缀，
  图像用 `image_ref` 占位符代替 base64。它是客户端了解服务端保留了什么的唯一
  途径。
- `X-Evaluation-Timing` 携带服务端自己的计时，仅用于诊断，任何情况下都不能让
  请求失败。

<a id="health"></a>

## 6. `GET /health`：必需字段与信息性字段

健康检查返回两类字段。

**必需**——缺了客户端拒绝启动：

| 字段 | 类型 | 客户端为什么需要它 |
|---|---|---|
| `reasoning` | bool | 决定用哪份提示词（reasoning / instant）与哪种模式。 |
| `reasoning_history_rounds` | int ≥ 0 | 仅思考模式。提示词向模型承诺了这么多轮思考，两者必须一致。 |

**信息性**——只回报、只记录，不做断言：

`force_thinking_steps`、`action_window_frames`、`max_len`、`frame_size`、
`max_output_tokens`、`reasoning_temperature`、`reasoning_top_p`、
`action_temperature`、`action_top_p`，以及引擎、缓存与算子的状态。

只回报必需字段的服务端是合法的服务端。客户端会跟随它看不见的那部分策略。

<a id="protocol"></a>

## 7. 动作协议

一次回复的线路格式：

```text
<|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>keys<|action_sep|>…<|action_end|>
```

- `<|thought_start|>…<|thought_end|>` 可选，装着模型这一轮的计划。
- `dx dy wheel` 是**整批的鼠标位移总量**，不是每帧的值。
- 每个 `<|action_sep|>` 开始新的一帧，允许一到六帧；没有按键的帧什么都不按。
- 按键名用模型的名字（`E`、`Shift`、`Space`、`Esc` 等），由客户端映射成输入名。

**服务端校验包络，客户端解释包络。** 服务端检查：回复里恰好一个动作块、鼠标
头部是三个在允许范围内的整数、帧数符合协议、每个按键名都认识。它不拆分位移。
只有客户端会把整批位移变成实际移动，也只有客户端会真的按键。

总量怎么变成实际移动由客户端决定，因为总量本身不变：`--mouse-granularity batch`
（默认）把一步的位移一次性注入，`--mouse-granularity split` 把它摊到这一步的
六帧上。一次 15 像素的移动能扛过 Windows 的指针加速；六次 2~3 像素的移动可能被
四舍五入丢掉，而模型一步只给十几像素是常事。
`python -m lumine2_client --mouse-probe 200 0` 可以实测当前这台机器吃哪种。

客户端在注入前还会换算一次：模型是在它看到的那一帧的像素里做计划的，那一帧可能
比它截取的屏幕区域小，服务端还可能再压一次帧尺寸，显示器则按 DPI 缩放相对鼠标
输入。客户端把这些全部还原，于是模型的一个像素仍然是屏幕上的一个像素；换算比例
每次运行会打印一次。

客户端与服务端是分开安装的、无法互相 import，所以协议表存在两份。
`server/tests/test_protocol_parity.py` 负责让它们保持一致：服务端必须恰好接受
客户端能解析的回复，双方读到的按键名、上限与批大小必须相同。

<a id="invariants"></a>

## 8. 不变量

1. 客户端送观察，服务端给决策。
2. 服务端的模式就是唯一的模式；矛盾的 `action_only` 返回 400。
3. 每条发布的回复都是客户端能执行的动作包络：恰好一个动作块，鼠标头部在允许
   范围内，按键名都认识。
4. 鼠标位移总量精确守恒：模型要多少，鼠标就走多少；只有客户端决定它怎么到达游戏。
5. 思考模式的回复一定带 `reasoning_context`。
6. 服务端不会在 `<|action_end|>` 之后发布任何文字。
7. 同一时刻只有一次推理；并发请求收到 409。
8. 重置丢弃的是对话，不是客户端的长期指令：只装了预填提示词的会话会保留它，
   这样一次重置不会把整个预填又塞回下一轮。

<a id="compatibility"></a>

## 9. 兼容性

- 仍然发送 `action_only` 的客户端会被接受，只要它与服务端模式一致。
- `include_reasoning_context` 不再需要：思考模式的回复一定带着前缀。该字段
  仍然接受，但被忽略。
- `/health` 仍然回报过去回报过的所有字段；只是客户端的**要求**变了，而且变松了。
