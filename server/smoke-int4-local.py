#!/usr/bin/env python3
"""Server-only smoke test for the int4 path: start the server, send frames, read actions.

Launches `sash.server` with the int4 low-VRAM profile, waits for `/health`, then sends
one screenshot per turn over `/v1/chat/completions` and prints the action block, the
per-turn timing the server logs, and peak `nvidia-smi` usage. No game client involved.

    python smoke-int4-local.py --model C:\\models\\Lumine2-int4
    python smoke-int4-local.py --model ... --frame 640x360 --turns 3
    python smoke-int4-local.py --model ... --max-len 2048 --mtp-kv 128 --no-warmup

The bundled `screenshots/room.png` is PNG while the server decodes JPEG, so frames are
re-encoded at the requested size and quality 95 (what the client sends).

Profile notes (RTX 4050 Laptop, 6141 MiB, desktop using ~1 GiB): 640x360 frames fit and
answer in 0.7-2.2 s; 1280x720 runs out of the ~230 MiB of headroom left after the weights
and falls back to shared memory, which costs 25-45 s per turn. Use 720p only on >=8 GB.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

SERVER = Path(__file__).resolve().parent
def _venv_python() -> Path:
    """The interpreter that runs the server: this checkout's venv, else the current one."""
    inside = Path(sys.executable).resolve()
    if inside.parent.parent == SERVER or SERVER in inside.parents:
        return inside
    for candidate in (".venv/Scripts/python.exe", ".venv-windows/Scripts/python.exe",
                      ".venv/bin/python", ".venv-windows/bin/python"):
        path = SERVER / candidate
        if path.is_file():
            return path
    return inside


PYTHON = _venv_python()
SCREENSHOT = SERVER / "tests" / "test_data" / "screenshots" / "room.png"


def vram_mib() -> tuple[int, int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True)
        used, total = (int(part) for part in out.stdout.strip().split(","))
        return used, total
    except Exception:
        return 0, 0


def jpeg_frame(path: Path, size: str, quality: int) -> str:
    from PIL import Image
    width, height = (int(value) for value in size.lower().split("x"))
    buffer = io.BytesIO()
    Image.open(path).convert("RGB").resize((width, height), Image.BILINEAR).save(
        buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode()


def wait_ready(url: str, proc: subprocess.Popen, timeout: float):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return None
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as response:
                return json.load(response)
        except Exception:
            time.sleep(3)
    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="int4 artifact directory (MODEL_PATH)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--frame", default="640x360", help="WxH sent to the server (client 16:9 size)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality of the sent frame")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=2048, help="KV capacity in tokens")
    parser.add_argument("--mtp-kv", type=int, default=128, help="MTP draft cache entries")
    parser.add_argument("--action-window", type=int, default=2, help="action frames per request")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--reasoning", action="store_true", help="adaptive thinking instead of instant")
    parser.add_argument("--no-warmup", action="store_true",
                        help="skip the engine warmup: start fast, pay Triton JIT on the first request")
    parser.add_argument("--screenshot", default=str(SCREENSHOT))
    parser.add_argument("--instruction", default="目标：在房间里四处观察，准备前进。")
    parser.add_argument("--log", default=str(SERVER / "server.jsonl"))
    args = parser.parse_args(argv)

    if not PYTHON.is_file():
        parser.error(f"no venv interpreter at {PYTHON}")
    url = f"http://{args.host}:{args.port}"
    jsonl = Path(args.log)
    if jsonl.exists():
        jsonl.unlink()
    console_log = SERVER / "server.int4.log"

    env = dict(os.environ)
    env.update({
        "MODEL_PATH": args.model,
        "WEIGHT_QUANT": "int4",
        # int4 keeps BF16 activations, so the three FP8 projection features are off
        "GRAMMAR_SPARSE_HEAD": "0",
        "PHASE_ADAPTIVE_DRAFT": "0",
        "MTP_ACTION_GRAMMAR": "0",
        "PINNED_EMBED_OFFLOAD": "1",
        "EMBED_HOST_DTYPE": "int4",
        "MAX_LEN": str(args.max_len),
        "MTP_KV_LEN": str(args.mtp_kv),
        "KV_CACHE_DTYPE": "fp8",
        "VISION_FEATURE_CACHE": "0",
        "REASONING_DRAFT_VOCAB": "0",
        "VIT_GRAPH_MAX_SHAPES": "0",
        "TRIM_MEMORY_AFTER_WARMUP": "1",
        "SKIP_ENGINE_WARMUP": "1" if args.no_warmup else "0",
        "PYTHONUTF8": "1",
    })
    command = [str(PYTHON), "-m", "sash.server", "--host", args.host, "--port", str(args.port),
               "--idle-reset-secs", "3600", "--action-window-frames", str(args.action_window),
               "--reasoning" if args.reasoning else "--no-reasoning"]

    peak = 0
    stop = threading.Event()

    def sample():
        nonlocal peak
        while not stop.is_set():
            used, _ = vram_mib()
            peak = max(peak, used)
            stop.wait(2.0)

    log = console_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(command, cwd=str(SERVER), env=env, stdout=log, stderr=subprocess.STDOUT)
    threading.Thread(target=sample, daemon=True).start()
    print(f"started pid={proc.pid}, console log {console_log}", flush=True)
    try:
        started = time.time()
        health = wait_ready(url, proc, timeout=1200)
        if health is None:
            print("server did not become ready; see the console log")
            return 2
        used, total = vram_mib()
        print(f"ready in {time.time() - started:.1f} s, vram {used} MiB / {total} MiB", flush=True)

        system = (SERVER / "sash" / "assets" / "default_prompt.txt").read_text(encoding="utf-8")
        image = jpeg_frame(Path(args.screenshot), args.frame, args.quality)
        history = [{"role": "system", "content": system}]
        for turn in range(1, args.turns + 1):
            history.append({"role": "user", "content": [
                {"type": "text", "text": f"{args.instruction}（第 {turn} 帧）"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}}]})
            body = json.dumps({"messages": history, "max_tokens": args.max_tokens}).encode()
            request = urllib.request.Request(f"{url}/v1/chat/completions", data=body,
                                             headers={"Content-Type": "application/json"})
            turn_started = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=1800) as response:
                    payload = json.load(response)
            except urllib.error.HTTPError as exc:
                print(f"turn {turn}: HTTP {exc.code} {exc.read().decode('utf-8', 'replace')[:300]}")
                return 3
            reply = payload["choices"][0]["message"]["content"]
            print(f"\nturn {turn}: {time.perf_counter() - turn_started:.2f} s, "
                  f"vram {vram_mib()[0]} MiB, usage={payload.get('usage')}")
            print(reply.strip())
            history.append({"role": "assistant", "content": reply})
    finally:
        stop.set()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

    if jsonl.exists():
        print("\nserver-side timings:")
        for line in jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except Exception:
                continue
            if record.get("event") != "request":
                continue
            print(f"  prompt={record.get('n_prefill_tok')} tok (cached {record.get('n_cached')}), "
                  f"generated={record.get('n_generated')} tok, "
                  f"prefill={record.get('prefill_ms', 0):.0f} ms, "
                  f"decode={record.get('decode_ms', 0):.0f} ms, "
                  f"total={record.get('total_ms', 0):.0f} ms")
    used, total = vram_mib()
    print(f"\npeak nvidia-smi {peak} MiB / {total} MiB (after stop {used} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
