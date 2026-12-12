<h1 align="center">客户端配置附录</h1>
<p align="center">连接、游戏配置、命令行与提示词</p>
<p align="center"><a href="CONFIGURATION.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">客户端首页</a> · <a href="INSTALL.zh-CN.md">安装指南</a></p>

[A. 连接](#connection) · [B. 游戏配置](#games) · [C. 命令行](#command-line) · [D. 运行模式](#modes) · [E. 提示词](#prompts)

<a id="connection"></a>

## A. 连接服务

默认连接同一台电脑的 `http://localhost:8000`：游戏与 Client 在 Windows 中运行，Server 在本机 WSL2 中运行。Windows 可通过 `localhost` 访问 WSL2 内的网络服务，见 [Microsoft WSL 网络说明](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-linux-networking-apps-from-windows-localhost)。

<details>
<summary>分机部署与连接排查</summary>

- **使用另一台 GPU 主机**：将 `MODEL_BASE_URL` 改为 `http://<服务端地址>:8000`，并确认客户端能访问该主机的监听端口。
- **本机连不上**：先在 WSL2 中运行 `curl -s http://localhost:8000/health`，确认服务已就绪，再在 Windows 中检查同一地址。WSL 网络设置异常时，按上方官方说明检查 localhost 转发或使用 WSL 实例地址。
- **已有配置**：`MODEL_API_URL` 优先于 `MODEL_BASE_URL`。切换部署方式时，应同步更新或清除旧的完整 API 地址。

</details>

使用 `--model-api-url URL` 可以为本次运行选择兼容的推理服务。客户端依次检查命令行参数、`MODEL_API_URL` 和 `MODEL_BASE_URL`，最后使用 `http://localhost:8000`。客户端会加载 `client/` 目录和当前工作目录的 `.env`，已有环境变量优先于 `.env`。

三种配置都接受服务根地址、`/v1` 根地址，以及完整的 `/v1/chat/completions` 或 `/chat/completions` 地址。客户端保留反向代理的路径前缀。例如，`https://example.org/lumine/v1/chat/completions` 对应 `https://example.org/lumine/health` 和 `https://example.org/lumine/reset`。旧格式 `https://example.org/lumine/chat/completions` 使用相同的健康检查和重置地址。

设置 `MODEL_API_KEY` 后，客户端为健康检查、重置和推理请求都携带 Bearer 凭据。请填写最终地址，客户端将重定向视为错误。若向非回环 HTTP 地址配置令牌，客户端会发出提示。使用 HTTPS 可以保护传输中的凭据。

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="26%" align="left">环境变量</th>
    <th width="50%" align="left">说明</th>
    <th width="24%" align="left">默认值</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>BASE_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">服务地址</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>http:/<wbr>/<wbr>localhost:8000</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>API_<wbr>URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">服务根地址或完整推理地址，优先于 <code>MODEL_<wbr>BASE_<wbr>URL</code>。</td>
      <td valign="top" style="overflow-wrap: anywhere;">无</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>NAME</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">模型名</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>Lumine2</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>API_<wbr>KEY</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">API Key</td>
      <td valign="top" style="overflow-wrap: anywhere;">无</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>MAX_<wbr>TOKENS</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">单次生成的最大 token 数</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>512</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>MODEL_<wbr>TIMEOUT</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">请求超时（秒）</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>60</code></td>
    </tr>
  </tbody>
</table>

设置 `POINTER_CONFINE=0` 可关闭在注入输入期间将鼠标指针尽力限制在所选游戏窗口内的保护（Windows 与 Linux 均支持）。

采样参数（temperature、top-p）由服务端配置。服务需要提供所选推理地址及对应的 `/health`、`/reset`，并在 `/health` 中返回上下文与思考配置。[Lumine API](../../server/docs/API.zh-CN.md)

<a id="games"></a>

## B. 游戏配置

启动时必须读取到配置文件：默认是 `client/` 目录的 `config.json`，也可以用 `--config` 指定其他路径。所有默认值都只写在配置文件里，代码中没有内置默认值。

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="30%" align="left">配置项</th>
    <th width="22%" align="left">位置</th>
    <th width="48%" align="left">说明</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>default_<wbr>instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅顶层（必填）</td>
      <td valign="top" style="overflow-wrap: anywhere;">默认任务指令，替换提示词中的 <code>&lt;instruction&gt;</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅 <code>games.&lt;游戏&gt;</code>（可选）</td>
      <td valign="top" style="overflow-wrap: anywhere;">该游戏的任务指令，覆盖 <code>default_<wbr>instruction</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>default_<wbr>handoff_<wbr>release_<wbr>keys</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅顶层（必填）</td>
      <td valign="top" style="overflow-wrap: anywhere;">默认的批次交接时先松开的按键</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>handoff_<wbr>release_<wbr>keys</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅 <code>games.&lt;游戏&gt;</code>（可选）</td>
      <td valign="top" style="overflow-wrap: anywhere;">该游戏的交接按键，整个替换 <code>default_<wbr>handoff_<wbr>release_<wbr>keys</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>process_<wbr>name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">仅 <code>games.&lt;游戏&gt;</code>（可选）</td>
      <td valign="top" style="overflow-wrap: anywhere;">游戏进程名，用于自动聚焦窗口；不写则需手动切回游戏</td>
    </tr>
  </tbody>
</table>

优先级：命令行参数（`--instruction`、`--process-name`）> `games.<游戏>` > 顶层。`games` 可以省略；它的键必须与 `prompts/games/` 下的文件名完全一致（不含 `.txt`，`_cn` / `_en` 后缀也要一致，中英文版为独立条目）。名字对不上时只打印警告，该游戏使用顶层默认值。

`process_name` 是任务管理器“详细信息”里的 exe 名，同一游戏的不同版本可能不同，例如原神国服为 `YuanShen.exe`、国际服为 `GenshinImpact.exe`。填写后游戏必须已经打开，否则启动时报错找不到窗口。在 Linux 上，Proton/Wine 游戏沿用同一个 Windows exe 名，原生游戏则填写其二进制文件名，见 [Linux 说明](INSTALL.zh-CN.md#linux)。示例：

```json
{
  "default_instruction": "推进游戏主线剧情",
  "default_handoff_release_keys": ["W", "A", "S", "D"],
  "games": {
    "genshin_impact_cn": {"instruction": "推进游戏主线剧情，逐步探索和解锁地图"},
    "cyberpunk_2077_cn": {"process_name": "Cyberpunk2077.exe"},
    "my_game_cn": {"handoff_release_keys": ["Up", "Down", "Left", "Right"]}
  }
}
```

交接按键（`default_handoff_release_keys` / `handoff_release_keys`）：一批动作执行完、下一批还在推理时，这些按键会立即松开（一般填移动键，避免角色继续走）；其他仍按住的按键最多再保持 100 ms，等下一批接手。按键名与模型动作协议相同（见 `lumine2_client/model/action_protocol.py` 的 `FORMAT_MAPPING`，不区分大小写），例如 `Up`、`Shift`、`Space`、`LB`。

交接时能否保持按键，取决于采样顺序：`--capture-order after-action`（reasoning 模式默认）下交接点上还没有下一批在推理，移动键会在每批结束时松开，角色因此会在每批之间短暂停住，这换取的是模型每一步都能看到自己上一批动作的结果；`before-action`（instant 模式默认）下下一批已经在推理中，模型回复够快时移动键可以继续保持。

配置项名写错、类型不对或按键名不支持时，启动时会直接报错。

<a id="adaptive-handoff"></a>

### 自适应移动续接

在 `config.json` 顶层将 `action_continuity.mode` 设为 `adaptive`，并在对应的 `games.<game>` 中配置 `action_profile`，即可启用。默认模式 `default` 沿用上面的批次交接按键。动作配置为空时不会自适应延长任何按键。

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `action_continuity.max_extension_ms` | `180` | 0 至 250 的整数。续接最晚在最后一片结束后的设定时限或预测动作回复时刻停止，以较早者为准。设为 0 可跳过续接等待。 |
| `action_continuity.visual_feedback` | `true` | 检查现有捕获画面是否显示持续运动，遇到场景突变或停滞时松键。开启或关闭都要求画面仍然新鲜，且前台窗口没有变化。 |
| `games.<game>.action_profile` | `{}` | 将动作协议中的按键映射为 `continuous`、`pulse`、`model_timed`、`relative_motion` 或 `unknown`。只有明确标记为 `continuous` 的键盘移动键可以续接。 |

续接只保持最后两片动作都包含且仍按住的移动键。其他输入遵循模型时序。收到停止指令、失去焦点、超时、请求失败或收到不兼容的回复时会松键。带内联思考的回复不参与动作延迟估计，收到后松开续接的移动键。

比较不同模式时，用 `action_slices_finished_monotonic` 或 `action_slices_duration_ms` 统计模型六片动作的执行时间。`action_overrun_ms` 也按六片动作计算。`action_finished_monotonic` 标记包含交接在内的工作线程返回时间。自适应续接时长和结束原因记录在 `action_continuity` 中。

自适应续接需要交接点上“下一批已经在推理中”。`--capture-order after-action` 下交接点上还没有下一批在推理，续接不会触发，日志里会记录原因（`no_pending_inference`）；`before-action` 下下一批已经在推理中，续接可以正常生效。

<a id="command-line"></a>

## C. 命令行参数

`lumine2-client`、`python run.py` 和 `python -m lumine2_client` 接受相同参数。所有参数都可省略：

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="26%" align="left">参数</th>
    <th width="50%" align="left">说明</th>
    <th width="24%" align="left">默认值</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--model-api-url URL</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">本次运行的兼容推理服务，优先于 <code>MODEL_<wbr>API_<wbr>URL</code> 和 <code>MODEL_<wbr>BASE_<wbr>URL</code>。</td>
      <td valign="top" style="overflow-wrap: anywhere;">读取环境变量或使用官方本机服务地址</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--game</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">游戏名，即 <code>prompts/<wbr>games/<wbr></code> 下的文件名（不含 <code>.txt</code>）</td>
      <td valign="top" style="overflow-wrap: anywhere;">不传时列出所有游戏供选择</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--instruction</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">任务指令，覆盖 <code>config.json</code> 中的指令</td>
      <td valign="top" style="overflow-wrap: anywhere;">使用 <code>config.json</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--process-name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">游戏进程名（如 <code>GTA5.exe</code>），用于自动聚焦窗口，覆盖 <code>config.json</code> 中的 <code>process_<wbr>name</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">使用 <code>config.json</code>；都没有时手动切回游戏</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--window-id</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">要聚焦并控制的已打开游戏窗口的句柄：Windows 上为 HWND，Linux 上为 X11 窗口 ID，可用十进制或 <code>0x</code> 十六进制。供让用户自行选择窗口的启动器使用；此时忽略 <code>config.json</code> 中的 <code>process_<wbr>name</code>。不能与 <code>--process-name</code> 同时使用</td>
      <td valign="top" style="overflow-wrap: anywhere;">按进程名查找窗口</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--start-delay</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">启动后等待多少秒再开始控制游戏</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>5</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--monitor-index</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">截图的显示器编号，从 1 开始；只有一块屏幕时不用设置</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>1</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--max-steps</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">最多推理次数，<code>0</code> 表示持续运行</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>0</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--frame-size</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">模型输入最大分辨率 <code>WxH</code>（如 <code>960x540</code>）或 <code>auto</code>（上限 <code>1920x1080</code>）；小于该尺寸的裁剪窗口不会放大。会覆盖环境变量 <code>LUMINE_FRAME_SIZE</code></td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>1280x720</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--step-interval</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">每隔多少秒抓一帧并请求一次动作（<code>0</code> 表示保持默认节奏：服务端一回复就立刻执行）。用于解谜、策略类玩法：压低观察频率、给模型更多思考时间。两帧之间游戏仍在推进，客户端会把这一真实节奏写进系统提示词</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>0</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--no-crop-window</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">截取整个显示器画面，而不是自动裁剪到当前游戏窗口客户区。仅限 Windows；Linux 始终捕获整个显示器</td>
      <td valign="top" style="overflow-wrap: anywhere;">关闭</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--dump-prompt</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">把本次运行会发送的系统提示词原样写入指定文件后退出。服务端可以用 <code>--warmup-prompt-file</code> 预填这份文件，让第一个动作不用替提示词预填买单。客户端启动时本来就会把自己的提示词交给服务端，所以只有服务端侧预热才需要它</td>
      <td valign="top" style="overflow-wrap: anywhere;">—</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--user-mouse-pause-ms</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">可选：检测到用户物理移动/点击鼠标后暂停代理 N 毫秒（忽略程序注入的 <code>SendInput</code>）；<code>0</code> 表示禁用，启用时推荐 <code>750</code>。仅限 Windows</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>0</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--mouse-<wbr>granularity</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">一步的鼠标位移如何到达游戏。<code>batch</code> 把整步位移一次性注入：游戏积分到的总量不变，而几像素的位移不会被 Windows 的指针加速四舍五入掉；<code>split</code> 把它摊到这一步的六帧，转视角更平滑，但会送出许多可能被系统丢掉的小位移。两种方式的总位移完全相同</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>batch</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--mouse-<wbr>probe</code> DX DY</td>
      <td valign="top" style="overflow-wrap: anywhere;">向前台窗口注入 DX DY 像素的鼠标位移，一次整批注入、一次摊到六帧，分别报告指针实际移动了多远，然后退出。用它区分「模型根本没要求动鼠标」「系统把位移四舍五入掉了」「游戏不认注入的鼠标」。需要游戏窗口在前台</td>
      <td valign="top" style="overflow-wrap: anywhere;">—</td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--capture-<wbr>order</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">截帧时机：<code>after-action</code> 在上一批动作执行完后截帧，模型每一步都能看到自己动作的结果，代价是每步多约 200ms；<code>before-action</code> 在动作执行前截帧，推理与动作并行，步长更短但画面比动作晚一步；<code>auto</code> 让 reasoning 用前者、instant 用后者</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>auto</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--stall-<wbr>streak</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">连续多少步“画面没变 + 完全没有输入”判定为空转，并在下一次请求里提醒模型换策略；<code>0</code> 表示关闭该保护</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>3</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--stall-<wbr>frame-<wbr>delta</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">帧差小于该值就算“画面没有变化”（0 到 1 之间，越小越严格）</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>0.002</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--stall-<wbr>resets</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">空转时最多清空模型历史与 KV cache 后重新开始的次数</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>3</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--action-<wbr>settle-ms</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">动作结束后最多等待多少毫秒，等一帧“在该动作之后截取”的画面；<code>0</code> 表示不等</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>200</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--execution-data-path</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">JSONL 日志路径</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>execution_<wbr>data/<wbr>general_<wbr>game_<wbr>async_<wbr>&lt;时间&gt;.jsonl</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--config</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">配置文件路径</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>client/<wbr></code> 目录的 <code>config.json</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>--stop-on-stdin-close</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">标准输入关闭后立即停止并松开所有按键。启动客户端的程序可用这种方式在 Windows 和 Linux 上统一停止客户端；该程序退出时客户端也会停止。需要同时指定 <code>--game</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">关闭</td>
    </tr>
  </tbody>
</table>

<a id="cadence"></a>

### 采样节奏与防呆

客户端按 **上一批动作执行完 → 截帧 → 推理 → 执行动作** 的顺序推进。截到的这一帧一定包含上一批动作的结果，模型不会读到“自己的动作还没生效”的画面。

instant 模式默认走另一套顺序：**截帧 → 推理与动作并行**。它的单步只有零点几秒到一秒，多出来的 200ms 占比明显，所以默认让推理与动作重叠：步长少约 200ms，代价是画面比动作晚一步。reasoning 模式的单步以秒计，这 200ms 可以忽略，因此默认取“动作之后截帧”。两种模式都用 `--capture-order` 强制切换。防呆检测在两种模式下都生效。

- **采样时刻**：截图本身要花时间，节拍不能因此累积漂移。`--step-interval` 以截帧时刻为基准落在固定网格上，只要一轮推理塞得进间隔，实际周期就等于设定值。
- **动作时长**：一批 6 个时间片结束在同一个批次网格上，调度抖动不会逐片累积，`action_overrun_ms` 接近 0。
- **帧间等待**：客户端会等一帧“在上一批动作之后截取”的画面（最多 `--action-settle-ms` 毫秒），避免模型读到动作之前的画面。

**防呆**：当模型连续 `--stall-streak` 步既没有点击、按键或鼠标移动，画面也没有变化（帧差小于 `--stall-frame-delta`）时，客户端判定它在空转，并在**下一次请求**的 user 消息里附上一段提醒（system prompt 不变，服务端不会冷启动）。提醒之后仍然连续空转达到两倍阈值时，客户端会清空模型历史与 KV cache 后重新开始，最多重置 `--stall-resets` 次。

执行日志里有对应字段：`frame_delta`（相邻两帧的差异）、`capture_interval_ms`（实际采样间隔）、`action_is_noop`、`stall_streak`、`stall_note`。

截图截的是整块显示器，不是单个窗口；多块屏幕时用 `--monitor-index` 选游戏所在的那块（编号顺序由 Windows 决定，通常 1 是主显示器）。在 Linux 上，Wayland 会话在屏幕共享对话框中选择显示器，`--monitor-index` 不起作用；X11 会话中主显示器编号为 1。

<a id="modes"></a>

## D. 运行模式

评测模式由服务端 `/health` 返回的 `reasoning`（服务端启动参数 `--reasoning` / `--no-reasoning`）决定，客户端不需要传模式参数：

<table width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <thead><tr>
    <th width="28%" align="left">服务端模式</th>
    <th width="22%" align="left">客户端模式</th>
    <th width="50%" align="left">提示词结尾</th>
  </tr></thead>
  <tbody>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>reasoning: true</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Reasoning</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>prompts/<wbr>modes/<wbr>reasoning.txt</code></td>
    </tr>
    <tr>
      <td valign="top" style="overflow-wrap: anywhere;"><code>reasoning: false</code></td>
      <td valign="top" style="overflow-wrap: anywhere;">Instant</td>
      <td valign="top" style="overflow-wrap: anywhere;"><code>prompts/<wbr>modes/<wbr>instant.txt</code></td>
    </tr>
  </tbody>
</table>

**Reasoning**

Adaptive Thinking：需要重新规划时输出思考与动作，其他帧只输出动作。服务端保留最近 `reasoning_history_rounds` 轮思考；默认 `force_thinking_steps` 与 `action_window_frames` 均为 `120`，连续 119 帧未思考时在第 120 帧强制思考并清空全部动作帧（锯齿式重置）；若关闭强制思考（`--force-thinking-steps -1`）或设为大于 `action_window_frames`，超出的动作帧在窗口内滑动，出现新的思考时清空。响应中必须包含 `reasoning_context`。

**Instant**

只输出动作，不保留历史思考。服务端按 `action_window_frames` 维护最近帧的滑动窗口，满了就淘汰最旧的一帧。由服务端在解码时禁止思考标记，保证只输出动作。

客户端是跟随服务端的，不是配置服务端：它发送系统提示词与当前帧，并执行回复给出的动作。两种模式下 `/health` 都需要提供 `reasoning`，Reasoning 模式还需要 `reasoning_history_rounds`——这是客户端真正会用的字段。服务端回报的其余内容（`force_thinking_steps`、`action_window_frames`、`max_len`、采样参数）只记录、不强制。缺少必需字段时会在启动时直接报错。完整分工见[客户端与服务端契约](../../server/docs/CONTRACT.zh-CN.md)。

<a id="prompts"></a>

## E. 提示词与新增游戏

系统提示词由两部分组成：

- `prompts/games/<游戏>.txt` 是两种模式共用的部分（模式说明、输出格式、按键和玩法），写到 `**运行模式**`（英文模板为 `**Operating Mode**`）之前为止。内置提示词采用 `<game>_cn.txt` / `<game>_en.txt` 命名（如 `cyberpunk_2077_cn.txt`、`genshin_impact_en.txt`、`spider_man_2_cn.txt`）。
- `prompts/modes/<模式>.txt` 是对应模式的结尾（运行模式、目标，以及 Adaptive Thinking / `reasoning` 模式的历史思考说明）。文件名以 `_en` 结尾时自动匹配英文结尾 `<模式>.en.txt`。

拼接后替换占位符：`<instruction>` 替换为任务目标，`<history_rounds>` 替换为服务端返回的 `reasoning_history_rounds`，`<obs_interval>` 替换为本次运行的真实采样间隔（默认是“一次模型回复的耗时”，`--step-interval 5` 时是 `5 秒`）。

未写 `<obs_interval>` 的提示词保持原文；客户端始终会在系统提示词末尾追加一段“本次运行的观察节奏”说明，告诉模型两帧之间游戏仍在推进，不要把画面当成静止，也不要把“再看一帧”当成廉价的等待。默认节奏下这一段尤其重要：模型拿到的是“上一轮回复之后才截取”的画面，真实间隔是秒级，而不是协议里的 200ms。

`prompts/modes/<模式>.txt` 里还有一段两种模式通用的**防呆规则**：画面连续不变时不要空等，每一步都要给出真实的键鼠输入。

**新增与自定义提示词：** 仓库自带两套通用模板：`puzzle_generic_cn.txt` / `puzzle_generic_en.txt` 面向键鼠混合的解谜游戏；`click_generic_cn.txt` / `click_generic_en.txt` 面向以鼠标点击为主的游戏（绝大多数操作是左键点击，少量拖拽或长按，右键很少用，只有画面明确要求输入文字时才打字）。两套模板都禁止输出键位表里没有的功能键（F1–F12），避免模型把时间浪费在全屏或调试快捷键上。复制后按你的游戏改写“当前进行的游戏”和“当前游戏的基础按键介绍”两节即可。新增其他游戏时，同样复制 `prompts/games/` 中已有的文件为 `prompts/games/<game>_cn.txt`（或 `_en.txt`），修改按键与玩法部分即可。推荐使 system prompt 的语言与游戏内使用的语言保持一致。你也可以自由添加或修改任意游戏的 system prompt，例如补充游戏背景知识、机制说明、注意事项或游玩策略，来引导模型行为并进一步提升其能力。
