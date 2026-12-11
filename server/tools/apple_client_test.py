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

from lumine2_client.cli import (  # noqa: E402
    build_system_prompt,
    cadence_note,
    load_prompt,
    prompt_language,
    sample_interval_text,
)
from lumine2_client.model.client import ModelClient  # noqa: E402

SHOTS = ROOT / "server/tests/test_data/screenshots"
ENDPOINT = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8079"
GAME = "puzzle_generic_cn"
INSTRUCTION = "找出房间里的钥匙。"


def frame_part(name, resize=None):
    raw = (SHOTS / name).read_bytes()
    if resize is not None:
        from io import BytesIO

        from PIL import Image

        image = Image.open(BytesIO(raw)).convert("RGB").resize(resize, Image.BICUBIC)
        out = BytesIO()
        image.save(out, format="JPEG", quality=90)
        raw = out.getvalue()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(raw).decode()}}


def main():
    log_path = Path(tempfile.gettempdir()) / "apple_client_server_config.jsonl"
    client = ModelClient(api_url=ENDPOINT, model="Lumine2", max_tokens=256, timeout=300.0)
    server_config = client.check_server_config(log_path=log_path)
    print(f"client mode: {client.mode}")

    # The same system prompt the game client sends: the game prompt joined with
    # the ending for the mode the server runs, the runtime placeholders filled
    # and the cadence note appended (client/lumine2_client/cli.py).
    step_interval = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    language = prompt_language(GAME)
    template = load_prompt(GAME, client.mode)
    system = build_system_prompt(
        template,
        INSTRUCTION,
        server_config.get("reasoning_history_rounds"),
        sample_interval_text(step_interval, language),
    )
    note = cadence_note(step_interval, language)
    if note:
        system += "\n\n" + note
    # The real client hands its prompt to the server before the first action,
    # so the prefill does not land inside that action.
    if client.warmup(system):
        print("system prompt prefilled on the server")

    turns = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    frame_size = sys.argv[3] if len(sys.argv) > 3 else ""
    resize = None
    if frame_size and "x" in frame_size:
        width, height = (int(part) for part in frame_size.lower().split("x", 1))
        resize = (width, height)
    times = []
    prefill = []
    decode = []
    empty_thoughts = 0
    moved_turns = 0
    key_turns = 0
    for i in range(turns):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": [frame_part("room.png" if i % 2 == 0 else "corridor.png", resize)]}]
        t0 = time.perf_counter()
        reply = client.complete(messages, observation_index=i)
        dt = time.perf_counter() - t0
        times.append(dt)
        timing = client.last_request_timing or {}
        server = timing.get("server_timing") or {}
        if server.get("prefill_s") is not None:
            prefill.append(server["prefill_s"])
            decode.append(server.get("decode_s", 0.0))
        head = reply.split("<|action_start|>")[0]
        thought = head.replace("<|thought_start|>", "").replace("<|thought_end|>", "").strip()
        closed = "<|thought_end|>" in head
        if not thought:
            empty_thoughts += 1
        body = reply.split("<|action_start|>")[-1].split("<|action_end|>")[0]
        parts = body.split("<|action_sep|>")
        mouse = parts[0].split()
        moved = len(mouse) == 3 and any(float(v) for v in mouse)
        keys = any(part.strip() for part in parts[1:])
        if moved:
            moved_turns += 1
        if keys:
            key_turns += 1
        print(f"\nturn {i+1}: {dt:.2f}s  prefill {server.get('prefill_s', 0):.2f}s  "
              f"decode {server.get('decode_s', 0):.2f}s  gen {server.get('generated_tokens', 0)}  "
              f"live_rows {server.get('live_rows', 0)}  evicted {server.get('evicted_rows', 0)}")
        print(f"  thought({len(thought)} chars, closed={closed}): {thought[:60]}")
        print(f"  action: mouse={parts[0]!r} keys={parts[1:]}")
    print("\nall client round-trips OK")
    if len(times) > 1:
        steady = sorted(times[1:])
        print(f"latency: first {times[0]:.2f}s, steady median {steady[len(steady) // 2]:.2f}s, "
              f"max {max(steady):.2f}s")
    if prefill:
        print(f"prefill median {sorted(prefill)[len(prefill) // 2]:.2f}s, "
              f"decode median {sorted(decode)[len(decode) // 2]:.2f}s")
    print(f"empty thoughts: {empty_thoughts}/{turns}")
    print(f"moved the mouse: {moved_turns}/{turns}, pressed keys: {key_turns}/{turns}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
