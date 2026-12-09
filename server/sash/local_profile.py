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
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import json

# Measured device demand of the running server, MiB. Includes the CUDA context.
DEMAND_MIB = {
    "720p": 6100,     # RTX 4060 8188 MiB: 6039-6083 steady, 6241 startup peak at MAX_LEN=5120
    "360p": 4790,     # RTX 4050 6141 MiB: 5837 peak with the desktop holding 1060 MiB
    "minimal": 4700,
}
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
        """Manual overrides from the launcher; `None` values are ignored."""
        change = {key: value for key, value in overrides.items() if value is not None}
        return replace(self, **change) if change else self


PROFILES = {
    "720p": Profile("720p", max_len=8192, mtp_kv_len=2048, vit_graph_shapes=2,
                    action_window_frames=6, reasoning_history_rounds=3,
                    frame_size="1280x720", demand_mib=DEMAND_MIB["720p"],
                    note="8 GB-class card: full 1280x720 frames"),
    "360p": Profile("360p", max_len=2048, mtp_kv_len=128, vit_graph_shapes=0,
                    action_window_frames=2, reasoning_history_rounds=2,
                    frame_size="640x360", demand_mib=DEMAND_MIB["360p"],
                    note="6 GB-class card, or an 8 GB card shared with a desktop"),
    "minimal": Profile("minimal", max_len=1536, mtp_kv_len=64, vit_graph_shapes=0,
                       action_window_frames=2, reasoning_history_rounds=0,
                       frame_size="640x360", demand_mib=DEMAND_MIB["minimal"],
                       note="last resort: smallest KV and draft cache"),
}
ORDER = ("720p", "360p", "minimal")

# Prompt budget sanity: the default system prompt is ~895 tokens, and the image costs
# 220 tokens at 640x360 / 880 at 1280x720, so MAX_LEN below ~1200 cannot serve a frame.
SYSTEM_PROMPT_TOKENS = 895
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
                        output_tokens: int = 48) -> str | None:
    """Return a warning when MAX_LEN cannot hold the system prompt plus one frame."""
    tokens = SYSTEM_PROMPT_TOKENS + image_tokens(frame_size or profile.frame_size) + output_tokens
    if profile.max_len >= tokens:
        return None
    return (f"MAX_LEN={profile.max_len} is below the ~{tokens} tokens a single frame needs "
            f"(system prompt {SYSTEM_PROMPT_TOKENS} + image + output); the server would answer "
            f"HTTP 507")


def describe(profile: Profile) -> str:
    """Human-readable summary for a launcher header."""
    return "\n".join([
        f"profile        {profile.name}  ({profile.note})",
        f"frame size     {profile.frame_size}  (~{image_tokens(profile.frame_size)} image tokens)",
        f"MAX_LEN        {profile.max_len} tokens",
        f"MTP_KV_LEN     {profile.mtp_kv_len}",
        f"action window  {profile.action_window_frames} frames, "
        f"{profile.reasoning_history_rounds} reasoning rounds",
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
