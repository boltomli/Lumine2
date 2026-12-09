# 本机调优启动脚本：RTX 4060 Laptop（8188 MiB，SM89）走 int4 低显存路径
#
#   .\start-int4-local.ps1                       # 默认档：8192 上下文 / 6 帧 / 3 轮思考
#   .\start-int4-local.ps1 -LowVram              # 省显存档：关视觉塔 CUDA graph + 草稿缓存压到 1024
#   .\start-int4-local.ps1 -SixG                 # 6 GB 卡档：稳态压到 6144 MiB 以内（启动峰值仍差约 97 MiB）
#   .\start-int4-local.ps1 -Instant              # Instant 纯动作模式
#   .\start-int4-local.ps1 -MaxLen 16384 -ActionWindowFrames 10
#
# 调优依据与实测数据见 docs/LOCAL_TUNING_RTX4060.zh-CN.md
#
# 权重目录用 -ModelPath 指定，或设 $env:LUMINE_MODEL_DIR 指向存放 Lumine2-int4 的父目录

[CmdletBinding()]
param(
    [string]$ModelPath = $(if ($env:LUMINE_MODEL_DIR) { Join-Path $env:LUMINE_MODEL_DIR 'Lumine2-int4' } else { '' }),
    [string]$ServerHost = '127.0.0.1',
    [int]$Port = 8000,
    [int]$MaxLen = 8192,
    [int]$ActionWindowFrames = 6,
    [int]$ReasoningHistoryRounds = 3,
    [int]$MtpKvLen = 2048,
    [double]$IdleResetSecs = 3600,
    [switch]$Instant,
    [switch]$LowVram,
    [switch]$SixG
)

$ErrorActionPreference = 'Stop'

if (-not $ModelPath) {
    throw 'Point the launcher at the int4 checkpoint: -ModelPath <dir>, or set LUMINE_MODEL_DIR to the folder that holds Lumine2-int4.'
}

# ── 档位选择（必须先于环境变量赋值，否则覆盖不生效） ──────────────────────────
if ($SixG) {
    # 6 GB 卡档：整机 6144 MiB 预算 —— 上下文 5120、草稿缓存 256、视觉塔不建图
    if (-not $PSBoundParameters.ContainsKey('MaxLen')) { $MaxLen = 5120 }
    if (-not $PSBoundParameters.ContainsKey('MtpKvLen')) { $MtpKvLen = 256 }
    if (-not $PSBoundParameters.ContainsKey('ActionWindowFrames')) { $ActionWindowFrames = 4 }
    if (-not $PSBoundParameters.ContainsKey('ReasoningHistoryRounds')) { $ReasoningHistoryRounds = 2 }
    $VitGraphMaxShapes = '0'
} elseif ($LowVram) {
    # 省显存档：视觉塔走 eager（省约 430 MiB 图内存），草稿缓存压到 1024
    $VitGraphMaxShapes = '0'
    if ($MtpKvLen -gt 1024) { $MtpKvLen = 1024 }
} else {
    $VitGraphMaxShapes = '2'
}

# ── 权重与量化：FP8 常驻约 9.9 GiB，本卡放不下，只能跑 int4 产物 ───────────────
$env:WEIGHT_QUANT = 'int4'                 # W4A16 权重 + BF16 激活
# int4 走 BF16 激活，没有 FP8 投影内核：下面三个开关必须关掉
# （config.apply_defaults 遇到显式开启会直接报错退出）
$env:GRAMMAR_SPARSE_HEAD = '0'
$env:PHASE_ADAPTIVE_DRAFT = '0'
$env:MTP_ACTION_GRAMMAR = '0'
$env:PINNED_EMBED_OFFLOAD = '1'            # embed_tokens 零拷贝留在锁页主机内存，省约 546 MiB 显存
$env:EMBED_HOST_DTYPE = 'int4'             # 驻留主机内存的 embed 用 int4 精度

# ── 显存预算 ────────────────────────────────────────────────────────────────
$env:MAX_LEN = "$MaxLen"                   # KV 容量（token）。FP8 KV 约 16 KiB/token
$env:MTP_KV_LEN = "$MtpKvLen"              # 草稿缓存 16384→2048，约 470 MiB → 59 MiB
$env:KV_CACHE_DTYPE = 'fp8'                # bf16 会让 KV 占用翻倍
$env:VISION_FEATURE_CACHE = '0'            # 视觉特征缓存会额外占显存
$env:REASONING_DRAFT_VOCAB = '0'           # 整词表：复用已常驻的 lm_head，比用思考短表省约 146 MiB
$env:VIT_GRAPH_MAX_SHAPES = $VitGraphMaxShapes  # 视觉塔 CUDA 图槽位，0 = 不建图

$serverArgs = @('--idle-reset-secs', "$IdleResetSecs")
if ($Instant) {
    $serverArgs += @('--no-reasoning', '--action-window-frames', "$ActionWindowFrames")
} else {
    $serverArgs += @(
        '--reasoning',
        '--action-window-frames', "$ActionWindowFrames",
        '--reasoning-history-rounds', "$ReasoningHistoryRounds",
        '--force-thinking-steps', "$ActionWindowFrames"
    )
}

$invoke = @{
    ModelPath = $ModelPath
    ServerHost = $ServerHost
    Port = $Port
    ServerArgs = $serverArgs
}
& (Join-Path $PSScriptRoot 'start.ps1') @invoke
