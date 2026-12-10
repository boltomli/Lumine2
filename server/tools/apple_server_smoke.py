"""Drive the Apple server the way the game client does.

Mirrors client/lumine2_client/model/client.py: the same system prompt with
<instruction> filled in, the same frame as a base64 data url, the same
``action_only`` / ``include_reasoning_context`` flags.
"""

from __future__ import annotations

import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/Volumes/MOVESPEED/songl/Lumine2")
SERVER = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8077"
SHOTS = ROOT / "server/tests/test_data/screenshots"


def post(path, body):
    request = urllib.request.Request(
        SERVER + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as resp:
        return json.loads(resp.read())


def system_prompt(instruction, thinking_mode):
    text = (ROOT / "server/sash/assets/default_prompt.txt").read_text(encoding="utf-8")
    return text.replace("<thinking_mode>", thinking_mode).replace("<instruction>", instruction)


def frame_url(name):
    raw = (SHOTS / name).read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode()


def run(mode):
    action_only = mode == "instant"
    body = {
        "model": "Lumine2",
        "messages": [
            {"role": "system", "content": system_prompt(
                "找出房间里的钥匙。", "Instant" if action_only else "Adaptive Thinking")},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": frame_url("room.png")}},
            ]},
        ],
        "max_tokens": 256,
        "stream": False,
    }
    if action_only:
        body["action_only"] = True
    else:
        body["include_reasoning_context"] = True

    t0 = time.perf_counter()
    resp = post("/v1/chat/completions", body)
    dt = time.perf_counter() - t0
    content = resp["choices"][0]["message"]["content"]
    print(f"\n=== mode={mode}  {dt:.2f}s ===")
    print(f"  usage          : {resp['usage']}")
    print(f"  content        : {content}")
    print(f"  timing         : {resp.get('x_timing')}")
    if "reasoning_context" in resp:
        rc = resp["reasoning_context"]
        print(f"  reasoning ctx  : {len(rc['history'])} round(s), "
              f"action_frames_before_current={rc['action_frames_before_current']}")
    return resp


def main():
    print("--- health ---")
    with urllib.request.urlopen(SERVER + "/health", timeout=30) as r:
        print(json.dumps(json.loads(r.read()), indent=2)[:600])

    for mode in ("instant", "reasoning"):
        for i in range(2):
            resp = run(mode)
            if i == 0:
                print("  (second turn below reuses the KV cache)")
    print("\n--- health after ---")
    with urllib.request.urlopen(SERVER + "/health", timeout=30) as r:
        print(json.dumps(json.loads(r.read()), indent=2)[:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
