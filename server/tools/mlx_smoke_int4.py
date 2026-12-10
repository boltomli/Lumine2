"""Smoke-test the int4 artifact on Apple Silicon through mlx-vlm.

Two checks, in order:

  1. text  -- a plain question, to prove the language path runs at all;
  2. image -- a game frame plus the server's default system prompt, to prove
     the vision path runs and the model still emits the action format the
     client expects (``<|action_start|> ... <|action_end|>``).

Usage:
    python tools/mlx_smoke_int4.py --model ../models/Lumine2-int4
    python tools/mlx_smoke_int4.py --model ../models/Lumine2-int4 \\
        --image tests/test_data/screenshots/room.png
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx  # noqa: E402
from mlx_vlm import generate  # noqa: E402
from mlx_vlm.prompt_utils import apply_chat_template  # noqa: E402
from mlx_vlm.utils import load_processor  # noqa: E402

from tools.mlx_load_int4 import load_int4_model  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_PROMPT = HERE.parent / "sash" / "assets" / "default_prompt.txt"
DEFAULT_IMAGE = HERE.parent / "tests" / "test_data" / "screenshots" / "room.png"

TEXT_QUESTION = "用一句话说明你现在能做什么。"
IMAGE_QUESTION = "当前画面是什么情况？给出下一步操作。"


def _mem(tag):
    print(f"    [{tag}] active {mx.get_active_memory()/2**30:.2f} GiB, "
          f"peak {mx.get_peak_memory()/2**30:.2f} GiB, "
          f"cache {mx.get_cache_memory()/2**30:.2f} GiB", flush=True)


def run(model, processor, config, messages, image=None, max_tokens=96, label=""):
    # mlx-vlm's generate() tokenises the prompt as-is, so the chat template has
    # to be applied here -- unlike its CLI, which does it for you.
    templated = apply_chat_template(
        processor, config, messages, num_images=(1 if image else 0)
    )
    t0 = time.perf_counter()
    result = generate(
        model,
        processor,
        prompt=templated,
        image=image,
        max_tokens=max_tokens,
        temperature=0.0,
        verbose=False,
    )
    dt = time.perf_counter() - t0
    text = getattr(result, "text", None)
    if text is None and isinstance(result, dict):
        text = result.get("text", "")
    prompt_tokens = getattr(result, "prompt_tokens", None)
    gen_tokens = getattr(result, "generation_tokens", None)
    tps = getattr(result, "tokens_per_second", None)
    print(f"\n--- {label} ---", flush=True)
    print(f"  wall        : {dt:.2f} s", flush=True)
    if prompt_tokens is not None:
        print(f"  prompt tok  : {prompt_tokens}", flush=True)
    if gen_tokens is not None:
        print(f"  gen tok     : {gen_tokens}", flush=True)
    if tps is not None:
        print(f"  tok/s       : {tps:.2f}", flush=True)
    print(f"  output      :\n{text}", flush=True)
    _mem(label)
    return text or ""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../models/Lumine2-int4")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument("--system-prompt", default=str(DEFAULT_PROMPT))
    ap.add_argument("--max-tokens", type=int, default=96)
    args = ap.parse_args(argv)

    print(f"device: {mx.device_info()['device_name']}", flush=True)
    model, config = load_int4_model(args.model)
    processor = load_processor(Path(args.model))
    print(f"processor: {type(processor).__name__}", flush=True)
    _mem("after load")

    results = {}

    # ---- 1. text only ----
    results["text"] = run(
        model, processor, config,
        [{"role": "user", "content": TEXT_QUESTION}],
        image=None,
        max_tokens=args.max_tokens,
        label="text-only",
    )

    # ---- 2. image + the server's game prompt ----
    image_path = Path(args.image)
    if image_path.is_file():
        system = Path(args.system_prompt).read_text(encoding="utf-8")
        results["image"] = run(
            model, processor, config,
            [{"role": "system", "content": system},
             {"role": "user", "content": IMAGE_QUESTION}],
            image=str(image_path),
            max_tokens=args.max_tokens,
            label=f"image ({image_path.name})",
        )
    else:
        print(f"\n[skip] no image at {image_path}", flush=True)

    # ---- verdict ----
    print("\n=== verdict ===", flush=True)
    ok = bool(results.get("text", "").strip())
    print(f"  text path produced output : {'OK' if ok else 'FAIL'}", flush=True)
    act = results.get("image", "")
    has_action = "<|action_start|>" in act and "<|action_end|>" in act
    print(f"  image path produced output: {'OK' if act.strip() else 'FAIL'}", flush=True)
    print(f"  action format emitted     : {'OK' if has_action else 'NO'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
