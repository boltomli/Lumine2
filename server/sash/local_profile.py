"""Choose the int4 serving profile from the GPU's free VRAM.

The int4 artifact is fixed; what changes per machine is how much room is left after
the weights and whatever else is on the card, and that decides the context length,
the MTP draft cache, whether the vision tower gets CUDA graphs, and the frame size
the client should send.

Each profile carries the *measured* device demand of the whole server (weights +
KV + draft cache + activations + CUDA context), so a launcher can pick the largest
one that fits and explain itself. Numbers come from `tests/bench_int4_memory.py`
plus full-server runs on an RTX 4050 Laptop (6141 MiB, 360p) and an RTX 4060 Laptop
(8188 MiB, 720p); see docs/INT4_LOW_VRAM.zh-CN.md.

Frame size is part of the profile because it is not just bandwidth: on a 20-SM card
1280x720 costs 25-60 s per turn while 640x360 costs 0.7-2.3 s, and the difference is
in the language prefill, not the vision tower (measured: 0.47 s at 720p).

MAX_LEN is sized for a *game* prompt, not for the model's ceiling. The server's own
default prompt is ~895 tokens, but the client sends a game prompt plus the mode
ending, and a thought on top of that: measured 2419 tokens for the first request of
`client/prompts/games/cyberpunk_2077_cn.txt` in reasoning mode. A MAX_LEN below that
returns HTTP 507 on the very first request, and every retained reasoning round adds
another ~490 tokens (360p) or ~1143 tokens (720p). The profiles therefore carry room
for the prompt plus several rounds; `client_prompt_tokens` measures the real prompt.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import json

# Device demand of the running server itself, MiB: the weights, the KV cache,
# the draft cache, the activations and the CUDA context, but NOT whatever else the
# desktop already holds on the card (the launcher compares this against free VRAM,
# which is measured after the desktop's usage). Measured on an RTX 4060 Laptop
# (8188 MiB, desktop holding 232 MiB) with a real game prompt, reasoning mode and
# a thought every turn; the whole-card peaks were 6421 / 6033 / 5963 MiB.
BASE_DEMAND_MIB = {
    "720p": 6189,     # 1280x720 frames, MAX_LEN 16384, 6 thought rounds
    "360p": 5801,     # 640x360 frames, MAX_LEN 8192, 6 thought rounds
    "minimal": 5731,  # 640x360 frames, MAX_LEN 4096, 3 thought rounds
}
# The MAX_LEN each base demand above was measured at.
BASE_MAX_LEN = {"720p": 16384, "360p": 8192, "minimal": 4096}
# KV cache cost per token. Only the 8 full-attention layers of the 32-layer model keep
# a cache (8 layers x 4 kv heads x 256 head dim x 2 x fp8 = 16 KiB); measured 92 MiB
# per 6144 tokens on an RTX 4060 Laptop.
KV_MIB_PER_TOKEN = 15.3 / 1024


def _demand_mib(name: str, max_len: int) -> int:
    """Whole-server demand of a profile, with the KV cache sized by MAX_LEN."""
    return round(BASE_DEMAND_MIB[name]
                 + (max_len - BASE_MAX_LEN[name]) * KV_MIB_PER_TOKEN)
# Room a profile needs on top of its demand before it is chosen: the allocator and the
# next prefill's transients grow with the prompt, and the driver falls back to shared
# memory instead of failing when that room runs out - a prefill that takes 3 s then
# takes 40-60 s (measured; see docs/INT4_LOW_VRAM.zh-CN.md section 4.3).
MARGIN_MIB = 224

# int4 weights with embed_tokens pinned in host RAM: trunk 3711 + vision 404 + head 546.
WEIGHTS_MIB = 4661


@dataclass(frozen=True)
class Profile:
    """One serving profile: settings plus the frame size the client should send."""

    name: str
    max_len: int
    mtp_kv_len: int
    vit_graph_shapes: int
    action_window_frames: int
    reasoning_history_rounds: int
    force_thinking_steps: int
    frame_size: str
    demand_mib: int
    note: str

    def settings(self) -> dict[str, str]:
        """Environment variables this profile pins (everything else keeps its default)."""
        return {
            "WEIGHT_QUANT": "int4",
            # int4 keeps BF16 activations; these three project through FP8 rows
            "GRAMMAR_SPARSE_HEAD": "0",
            "PHASE_ADAPTIVE_DRAFT": "0",
            "MTP_ACTION_GRAMMAR": "0",
            "PINNED_EMBED_OFFLOAD": "1",
            "EMBED_HOST_DTYPE": "int4",
            "MAX_LEN": str(self.max_len),
            "MTP_KV_LEN": str(self.mtp_kv_len),
            "KV_CACHE_DTYPE": "fp8",
            "VISION_FEATURE_CACHE": "0",
            "REASONING_DRAFT_VOCAB": "0",
            "VIT_GRAPH_MAX_SHAPES": str(self.vit_graph_shapes),
            "TRIM_MEMORY_AFTER_WARMUP": "1",
        }

    def with_overrides(self, **overrides) -> "Profile":
        """Manual overrides from the launcher; `None` values are ignored.

        Raising MAX_LEN also raises the demand, because the KV cache is sized by
        MAX_LEN; a launcher that fits a profile at 2048 tokens must not claim it
        fits at 16384.
        """
        change = {key: value for key, value in overrides.items() if value is not None}
        if not change:
            return self
        if "max_len" in change and "demand_mib" not in change:
            change["demand_mib"] = _demand_mib(self.name, change["max_len"])
        return replace(self, **change)


PROFILES = {
    "720p": Profile("720p", max_len=16384, mtp_kv_len=2048, vit_graph_shapes=2,
                    action_window_frames=6, reasoning_history_rounds=6,
                    force_thinking_steps=1,
                    frame_size="1280x720", demand_mib=_demand_mib("720p", 16384),
                    note="8 GB-class card: full 1280x720 frames, room for 6 thought rounds"),
    "360p": Profile("360p", max_len=8192, mtp_kv_len=128, vit_graph_shapes=0,
                    action_window_frames=2, reasoning_history_rounds=6,
                    force_thinking_steps=1,
                    frame_size="640x360", demand_mib=_demand_mib("360p", 8192),
                    note="8 GB card with a game on it, or a 6 GB card with the game elsewhere"),
    "minimal": Profile("minimal", max_len=4096, mtp_kv_len=64, vit_graph_shapes=0,
                       action_window_frames=2, reasoning_history_rounds=3,
                       force_thinking_steps=1,
                       frame_size="640x360", demand_mib=_demand_mib("minimal", 4096),
                       note="6 GB card: smallest KV and draft cache, 3 thought rounds"),
}
ORDER = ("720p", "360p", "minimal")

# Prompt budget sanity: the client's system prompt is a game prompt plus the mode
# ending, measured at 2419 tokens for the first reasoning-mode request of
# cyberpunk_2077_cn.txt. This constant is the fallback for callers that cannot
# measure the client prompts; the launcher measures them instead.
SYSTEM_PROMPT_TOKENS = 2600
IMAGE_TOKENS = {"640x360": 220, "1280x720": 880}


def image_tokens(frame_size: str) -> int:
    if frame_size in IMAGE_TOKENS:
        return IMAGE_TOKENS[frame_size]
    width, height = (int(part) for part in frame_size.lower().split("x"))
    return max(1, (width // 32) * (height // 32))


def select_profile(free_mib: int, requested: str = "auto") -> tuple[Profile, str]:
    """Largest profile that fits `free_mib`, or the requested one.

    Returns the profile and a one-line reason, so a launcher can print why it chose it.
    """
    if requested not in ("auto", *ORDER):
        raise ValueError(f"unknown profile {requested!r}; choose auto, {', '.join(ORDER)}")
    if requested != "auto":
        profile = PROFILES[requested]
        short = profile.demand_mib + MARGIN_MIB - free_mib
        if short > 0:
            return profile, (f"requested {requested} needs {profile.demand_mib} + {MARGIN_MIB} MiB "
                             f"margin, only {free_mib} MiB free: {short} MiB short")
        return profile, f"requested {requested}"
    for name in ORDER:
        profile = PROFILES[name]
        if profile.demand_mib + MARGIN_MIB <= free_mib:
            return profile, f"auto: {name} needs {profile.demand_mib} + {MARGIN_MIB} MiB, {free_mib} MiB free"
    smallest = PROFILES[ORDER[-1]]
    return smallest, (f"auto: nothing fits ({smallest.demand_mib} + {MARGIN_MIB} MiB needed, "
                      f"{free_mib} MiB free); close GPU-holding apps or use a bigger card")


def check_prompt_budget(profile: Profile, frame_size: str | None = None,
                        output_tokens: int = 48,
                        prompt_tokens: int | None = None) -> str | None:
    """Return a warning when MAX_LEN cannot hold the system prompt plus one frame.

    `prompt_tokens` is the measured size of the system prompt the client sends; the
    conservative constant is used when it is not known.
    """
    prompt = SYSTEM_PROMPT_TOKENS if prompt_tokens is None else prompt_tokens
    tokens = prompt + image_tokens(frame_size or profile.frame_size) + output_tokens
    if profile.max_len >= tokens:
        return None
    return (f"MAX_LEN={profile.max_len} is below the ~{tokens} tokens a single frame needs "
            f"(system prompt {prompt} + image + output); the server would answer "
            f"HTTP 507")


def client_prompt_tokens(client_dir: str | Path, model_path: str | Path | None = None) -> int | None:
    """Measured size of the longest system prompt the client can send, in tokens.

    The client concatenates `prompts/games/<game>.txt` with the mode ending in
    `prompts/modes/`, so the budget has to be measured on that pair, not on the
    server's own default prompt. Returns None when the client directory or the
    tokenizer is unavailable, so the caller can fall back to the constant.
    """
    client_dir = Path(client_dir)
    games = client_dir / "prompts" / "games"
    modes = client_dir / "prompts" / "modes"
    if not games.is_dir() or not modes.is_dir():
        return None
    endings = sorted(p for p in modes.glob("*.txt")
                      if p.name.split(".")[0] in {"reasoning", "instant"})
    if not endings:
        return None
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_path) if model_path else None)
    except Exception:
        return None
    best = 0
    for game in sorted(games.glob("*.txt")):
        body = game.read_text(encoding="utf-8-sig").rstrip()
        for ending in endings:
            text = body + "\n\n" + ending.read_text(encoding="utf-8-sig").strip()
            best = max(best, len(tokenizer(text, add_special_tokens=False)["input_ids"]))
    return best


def describe(profile: Profile) -> str:
    """Human-readable summary for a launcher header."""
    return "\n".join([
        f"profile        {profile.name}  ({profile.note})",
        f"frame size     {profile.frame_size}  (~{image_tokens(profile.frame_size)} image tokens)",
        f"MAX_LEN        {profile.max_len} tokens",
        f"MTP_KV_LEN     {profile.mtp_kv_len}",
        f"action window  {profile.action_window_frames} frames, "
        f"{profile.reasoning_history_rounds} reasoning rounds, "
        f"a thought every {profile.force_thinking_steps} step(s)",
        f"vision graphs  {profile.vit_graph_shapes}",
        f"demand         {profile.demand_mib} MiB (+ {MARGIN_MIB} MiB margin)",
    ])


def validate_artifact(path: str | Path) -> dict:
    """Check that `path` is a converted int4 artifact with all of its shards."""
    path = Path(path)
    config_path = path / "config.json"
    if not config_path.is_file():
        raise ValueError(f"{path} has no config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not (config.get("sash_quantization") or config.get("quantization")):
        raise ValueError(f"{path} is not an int4 artifact (no quantization block in config.json); "
                         f"convert it with `python -m sash.quant_int4 convert`")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        missing = [shard for shard in sorted(set(weight_map.values())) if not (path / shard).is_file()]
        if missing:
            raise ValueError(f"{path} is missing shard(s): {', '.join(missing)}")
        tensors = len(weight_map)
    else:
        shards = sorted(path.glob("*.safetensors"))
        if not shards:
            raise ValueError(f"{path} has no safetensors shards")
        tensors = 0
    if not (path / "tokenizer.json").is_file():
        raise ValueError(f"{path} has no tokenizer.json")
    return {"quantization": config.get("sash_quantization") or config.get("quantization"),
            "tensors": tensors, "shards": len(list(path.glob("*.safetensors")))}

def server_python(server_dir: str | Path | None = None) -> Path:
    """Interpreter that runs the server: this checkout's venv, else the current one.

    Two machines of this branch name the venv differently (`.venv` and
    `.venv-windows`), so both are probed before falling back to `sys.executable`.
    """
    import sys

    root = Path(server_dir) if server_dir else Path(__file__).resolve().parents[1]
    current = Path(sys.executable).resolve()
    if root == current.parent.parent or root in current.parents:
        return current
    for candidate in (".venv/Scripts/python.exe", ".venv-windows/Scripts/python.exe",
                      ".venv/bin/python", ".venv-windows/bin/python"):
        path = root / candidate
        if path.is_file():
            return path
    return current
