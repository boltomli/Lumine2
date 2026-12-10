"""Long-session stability and performance test for the MLX session.

Runs a hundred-odd turns against one session and watches the three things
that matter for a game agent that runs for hours:

* **memory** -- the cache must stay bounded, not grow with the conversation;
* **latency** -- a turn must not get slower as the session gets longer;
* **output** -- every reply must still be a valid action envelope.

The window policy decides what happens when the context gets too long:

``none``
    the old behaviour: throw the whole conversation away;
``slide``
    drop the oldest turns' KV rows, keep the recurrent state (what the CUDA
    server does);
``rebuild``
    roll the recurrent state back and prefill the retained turns again, so
    the model state is exactly what it would have been without the dropped
    turns.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw  # noqa: E402

from sash.protocol.action_validation import validate_action_reply  # noqa: E402
from tools.mlx_session import load_session  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_PROMPT = HERE.parent / "sash" / "assets" / "default_prompt.txt"
DEFAULT_IMAGE = HERE.parent / "tests" / "test_data" / "screenshots" / "room.png"


def make_frame(base: Image.Image, step: int) -> Image.Image:
    """A frame that visibly changes from turn to turn."""
    frame = base.copy()
    draw = ImageDraw.Draw(frame)
    x = 10 + (step * 7) % (frame.width - 40)
    draw.rectangle([x, 20, x + 24, 44], fill=(220, 60, 60))
    draw.text((10, frame.height - 24), f"frame {step}", fill=(255, 255, 255))
    return frame


def run_policy(policy, args, session_kwargs):
    system = Path(args.system_prompt).read_text(encoding="utf-8")
    base = Image.open(args.image).convert("RGB").resize(
        (args.width, args.height), Image.BICUBIC
    )
    session = load_session(
        args.model, system,
        max_tokens=args.max_tokens,
        max_context=args.max_context,
        window_policy=policy,
        window_turns=args.window_turns,
        **session_kwargs,
    )

    print(f"\n=== policy {policy} ===", flush=True)
    print(f"    max_context={args.max_context} tokens, window_turns={args.window_turns}",
          flush=True)

    latencies = []
    live_rows = []
    valid = 0
    invalid = []
    actions = []
    peak = 0.0
    t_start = time.perf_counter()

    for turn in range(1, args.turns + 1):
        frame = make_frame(base, turn)
        reply, stats = session.turn(image_path=frame, text="给出下一步操作。")
        latencies.append(stats.total_s)
        live_rows.append(stats.live_rows)
        peak = max(peak, stats.peak_memory_gib)
        try:
            validate_action_reply(reply.strip())
            valid += 1
        except Exception as exc:  # noqa: BLE001
            invalid.append((turn, str(exc), reply[:80]))
        actions.append(reply.strip())

        if turn % args.every == 0 or turn == 1:
            window = stats.window_action or "-"
            print(f"    turn {turn:4d} | {stats.total_s:6.2f}s | live {stats.live_rows:6d} rows"
                  f" | ctx {stats.prompt_tokens:7d} tok | prefill {stats.prefilled_tokens:5d}"
                  f" | {window:8s} evicted {stats.evicted_rows:5d}"
                  f" | peak {stats.peak_memory_gib:.2f} GiB", flush=True)
        if args.dump:
            body = reply.strip()
            print(f"        [{turn:4d}] gen={stats.generated_tokens:3d} "
                  f"seps={body.count('<|action_sep|>')} "
                  f"{'OK ' if not invalid or invalid[-1][0] != turn else 'BAD'} "
                  f"{body[:110]!r}", flush=True)

    total = time.perf_counter() - t_start
    first = statistics.mean(latencies[:5])
    last = statistics.mean(latencies[-5:])
    print(f"    --- {args.turns} turns in {total:.1f}s", flush=True)
    print(f"    latency   first5 {first:.2f}s  last5 {last:.2f}s  "
          f"median {statistics.median(latencies):.2f}s  max {max(latencies):.2f}s", flush=True)
    print(f"    live rows min {min(live_rows)}  max {max(live_rows)}  "
          f"last {live_rows[-1]}", flush=True)
    print(f"    peak memory {peak:.2f} GiB", flush=True)
    print(f"    valid action envelopes: {valid}/{args.turns}", flush=True)
    if invalid:
        for turn, exc, raw in invalid[:5]:
            print(f"      turn {turn}: {exc} | {raw!r}", flush=True)

    unique = len(set(actions))
    print(f"    distinct replies: {unique}/{len(actions)}", flush=True)

    return {
        "policy": policy,
        "latency_first5": first,
        "latency_last5": last,
        "latency_max": max(latencies),
        "live_max": max(live_rows),
        "peak_gib": peak,
        "valid": valid,
        "turns": args.turns,
        "distinct": unique,
        "total_s": total,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../models/Lumine2-int4")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument("--system-prompt", default=str(DEFAULT_PROMPT))
    ap.add_argument("--turns", type=int, default=120)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--max-context", type=int, default=3000)
    ap.add_argument("--window-turns", type=int, default=4)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--policies", default="slide,rebuild")
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args(argv)

    results = []
    for policy in args.policies.split(","):
        policy = policy.strip()
        if not policy:
            continue
        results.append(run_policy(policy, args, {}))

    print("\n=== summary ===")
    header = f"{'policy':10s} {'lat first5':>11s} {'lat last5':>10s} {'lat max':>8s}" \
             f" {'live max':>9s} {'peak GiB':>9s} {'valid':>8s} {'distinct':>9s}"
    print(header)
    for r in results:
        print(f"{r['policy']:10s} {r['latency_first5']:11.2f} {r['latency_last5']:10.2f}"
              f" {r['latency_max']:8.2f} {r['live_max']:9d} {r['peak_gib']:9.2f}"
              f" {r['valid']:4d}/{r['turns']:<3d} {r['distinct']:6d}/{r['turns']:<3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
