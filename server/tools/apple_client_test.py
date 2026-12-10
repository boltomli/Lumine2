"""End-to-end test through the game's own HTTP client.

Uses ``lumine2_client.model.client.ModelClient`` -- the exact class the game
client uses -- so the request body, the response shape and the reasoning
context handling are the client's, not a re-implementation of them.  The mode
is the server's: the client reads it from /health via check_server_config().
"""

from __future__ import annotations

import base64
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path("/Volumes/MOVESPEED/songl/Lumine2")
sys.path.insert(0, str(ROOT / "client"))

from lumine2_client.model.client import ModelClient  # noqa: E402

SHOTS = ROOT / "server/tests/test_data/screenshots"
ENDPOINT = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8079"


def frame_part(name):
    raw = (SHOTS / name).read_bytes()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(raw).decode()}}


def main():
    log_path = Path(tempfile.gettempdir()) / "apple_client_server_config.jsonl"
    client = ModelClient(api_url=ENDPOINT, model="Lumine2", max_tokens=256, timeout=300.0)
    client.check_server_config(log_path=log_path)
    print(f"client mode: {client.mode}")

    # The client sends the system prompt with the placeholders already filled
    # (see client/lumine2_client/cli.py build_system_prompt).
    system = (ROOT / "client/prompts/games/puzzle_generic_cn.txt").read_text(encoding="utf-8")
    system = system.replace("<obs_interval>", "200ms").replace("<instruction>", "找出房间里的钥匙。")

    turns = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    times = []
    for i in range(turns):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": [frame_part("room.png" if i % 2 == 0 else "corridor.png")]}]
        t0 = time.perf_counter()
        reply = client.complete(messages, observation_index=i)
        dt = time.perf_counter() - t0
        times.append(dt)
        print(f"\nturn {i+1}: {dt:.2f}s")
        print(f"  reply: {reply}")
        if client.reasoning_history:
            ctx = client.last_reasoning_context
            print(f"  ctx  : {None if ctx is None else {k: v for k, v in ctx.items() if k != 'history'}}")
    print("\nall client round-trips OK")
    if len(times) > 1:
        steady = sorted(times[1:])
        print(f"latency: first {times[0]:.2f}s, steady median {steady[len(steady) // 2]:.2f}s, "
              f"max {max(steady):.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
