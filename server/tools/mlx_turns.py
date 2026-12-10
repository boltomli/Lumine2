"""Measure a multi-turn MLX session: does the KV cache actually get reused?

Runs several turns over the same session, each with a new frame, and reports
how many tokens each turn had to prefill.  A turn that prefills only the new
frame (a few hundred tokens) instead of the whole conversation (a few thousand)
is the whole point.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from tools.mlx_session import load_session  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_PROMPT = HERE.parent / "sash" / "assets" / "default_prompt.txt"
DEFAULT_IMAGE = HERE.parent / "tests" / "test_data" / "screenshots" / "room.png"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../models/Lumine2-int4")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument("--system-prompt", default=str(DEFAULT_PROMPT))
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=32)
    args = ap.parse_args(argv)

    system = Path(args.system_prompt).read_text(encoding="utf-8")
    session = load_session(args.model, system, max_tokens=args.max_tokens)

    img = Image.open(args.image).convert("RGB").resize((640, 360), Image.BICUBIC)
    tmp = Path("/tmp/mlx_turn.jpg")
    img.save(tmp, quality=95)

    for i in range(args.turns):
        reply, stats = session.turn(image_path=str(tmp), text="给出下一步操作。")
        d = stats.as_dict()
        print(f"turn {i+1}: total {d['total_s']:6.2f}s | context {d['prompt_tokens']:6d} tok"
              f" | prefilled {d['prefilled_tokens']:5d} tok | gen {d['generated_tokens']:3d}"
              f" | peak {d['peak_memory_gib']:.2f} GiB | reused {d['reused_prefix']}"
              f"{' (reset)' if d['reset'] else ''}", flush=True)
        print(f"        -> {reply.strip()[:120]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
