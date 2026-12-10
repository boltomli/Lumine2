"""Measure steady-state latency of the int4 artifact on Apple Silicon.

The first generation on a fresh process pays Metal shader compilation, so the
first turn of each shape is reported separately from the ones after it.

Configurations: 360p and 720p frames with the server's default game prompt,
which is what a real turn looks like (system prompt + one frame + a short
instruction).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx  # noqa: E402
from PIL import Image  # noqa: E402
from mlx_vlm import generate  # noqa: E402
from mlx_vlm.prompt_utils import apply_chat_template  # noqa: E402
from mlx_vlm.utils import load_processor  # noqa: E402

from tools.mlx_load_int4 import load_int4_model  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_PROMPT = HERE.parent / "sash" / "assets" / "default_prompt.txt"
DEFAULT_IMAGE = HERE.parent / "tests" / "test_data" / "screenshots" / "room.png"
QUESTION = "当前画面是什么情况？给出下一步操作。"


def frame(path, size):
    img = Image.open(path).convert("RGB")
    return img.resize(size, Image.BICUBIC) if size else img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../models/Lumine2-int4")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument("--system-prompt", default=str(DEFAULT_PROMPT))
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32)
    args = ap.parse_args(argv)

    print(f"device: {mx.device_info()['device_name']}", flush=True)
    model, config = load_int4_model(args.model)
    processor = load_processor(Path(args.model))
    system = Path(args.system_prompt).read_text(encoding="utf-8")

    for label, size in (("360p", (640, 360)), ("720p", (1280, 720))):
        img = frame(args.image, size)
        tmp = Path(f"/tmp/frame_{label}.jpg")
        img.save(tmp, quality=95)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": QUESTION},
        ]
        templated = apply_chat_template(processor, config, messages, num_images=1)
        print(f"\n=== {label} ({size[0]}x{size[1]}) ===", flush=True)
        for turn in range(args.turns):
            t0 = time.perf_counter()
            res = generate(model, processor, prompt=templated, image=str(tmp),
                           max_tokens=args.max_tokens, temperature=0.0, verbose=False)
            dt = time.perf_counter() - t0
            text = getattr(res, "text", "") or ""
            ptok = getattr(res, "prompt_tokens", None)
            gtok = getattr(res, "generation_tokens", None)
            tps = getattr(res, "tokens_per_second", None)
            tps_s = f"{tps:.1f} tok/s" if tps else "-"
            print(f"  turn {turn+1}: {dt:6.2f} s | prompt {ptok} tok, gen {gtok} tok"
                  f" | {tps_s} | peak {mx.get_peak_memory()/2**30:.2f} GiB",
                  flush=True)
            print(f"           {text.strip()[:160]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
