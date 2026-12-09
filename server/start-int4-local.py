#!/usr/bin/env python3
"""Start the int4 server with a profile chosen from this machine's free VRAM.

    python start-int4-local.py --model c:/models/Lumine2-int4          # auto profile
    python start-int4-local.py --model ... --profile 720p              # force a profile
    python start-int4-local.py --model ... --dry-run                   # print, do not start
    python start-int4-local.py --list                                  # profile table

Auto mode measures free VRAM (via `nvidia-smi`) and takes the largest profile whose
measured demand plus a safety margin fits, so the same command works on a 6 GB laptop
and an 8 GB one. Anything on the command line overrides the profile, and extra server
arguments can follow `--`.

The profile decides MAX_LEN, the MTP draft cache, the vision CUDA-graph slots, the
action window and the frame size the client should send; the launcher prints all of
it and then runs `python -m sash.server` from the same venv that `start.sh` / `start.ps1`
use. Setting the environment variables by hand and calling `python -m sash.server`
directly is equivalent (see docs/INT4_LOW_VRAM.zh-CN.md).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

SERVER = Path(__file__).resolve().parent
if str(SERVER) not in sys.path:
    sys.path.insert(0, str(SERVER))

from sash import local_profile as profiles  # noqa: E402


def gpu_memory() -> tuple[int, int]:
    """(free MiB, total MiB) of the first GPU, or (0, 0) when it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20)
        free, total = (int(part) for part in out.stdout.splitlines()[0].split(","))
        return free, total
    except Exception:
        try:
            import torch
            free, total = torch.cuda.mem_get_info()
            return int(free / 2**20), int(total / 2**20)
        except Exception:
            return 0, 0


def default_model() -> Path | None:
    root = os.environ.get("LUMINE_MODEL_DIR")
    candidates = []
    if root:
        candidates.append(Path(root) / "Lumine2-int4")
    candidates.append(SERVER.parent / "models" / "Lumine2-int4")
    return next((path for path in candidates if (path / "config.json").is_file()), None)


def print_profiles(free_mib: int | None = None) -> None:
    header = f"{'profile':8s} {'MAX_LEN':>8s} {'MTP_KV':>7s} {'frame':>10s} {'demand':>7s}"
    print(header)
    for name in profiles.ORDER:
        profile = profiles.PROFILES[name]
        mark = ""
        if free_mib is not None and profile.demand_mib + profiles.MARGIN_MIB <= free_mib:
            mark = "  <- fits now"
        print(f"{name:8s} {profile.max_len:8d} {profile.mtp_kv_len:7d} {profile.frame_size:>10s} "
              f"{profile.demand_mib:6d}M{mark}")
    print(f"\nmargin {profiles.MARGIN_MIB} MiB; demand is the measured whole-server footprint.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Anything after `--` is passed to sash.server unchanged.")
    parser.add_argument("--model", help="int4 artifact directory (default: $LUMINE_MODEL_DIR/Lumine2-int4)")
    parser.add_argument("--profile", default="auto",
                        choices=("auto", *profiles.ORDER), help="auto (default) picks by free VRAM")
    parser.add_argument("--frame", help="override the profile's frame size, e.g. 1280x720")
    parser.add_argument("--max-len", type=int, help="override MAX_LEN (KV capacity in tokens)")
    parser.add_argument("--mtp-kv", type=int, help="override MTP_KV_LEN (draft cache entries)")
    parser.add_argument("--vit-graphs", type=int, help="override VIT_GRAPH_MAX_SHAPES")
    parser.add_argument("--action-window", type=int, help="override ACTION_WINDOW_FRAMES")
    parser.add_argument("--rounds", type=int, help="override REASONING_HISTORY_ROUNDS")
    parser.add_argument("--force-thinking", type=int, help="override FORCE_THINKING_STEPS")
    parser.add_argument("--client-dir", default=str(SERVER.parent / "client"),
                        help="client directory whose game prompts set the prompt budget")
    parser.add_argument("--no-warmup", action="store_true",
                        help="skip the engine warmup: start in ~20 s, first request pays Triton JIT")
    parser.add_argument("--instant", action="store_true", help="instant (action-only) mode")
    parser.add_argument("--reasoning", action="store_true", help="adaptive thinking mode (default)")
    parser.add_argument("--host", default=os.environ.get("SERVER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--dry-run", action="store_true", help="print the resolved profile and exit")
    parser.add_argument("--list", action="store_true", help="print the profile table and exit")
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]

    free_mib, total_mib = gpu_memory()
    if args.list:
        print_profiles(free_mib or None)
        return 0
    if not total_mib:
        print("warning: could not read GPU memory; using the requested profile as-is", file=sys.stderr)

    model = Path(args.model) if args.model else default_model()
    if model is None:
        parser.error("no int4 artifact: pass --model <dir> or set LUMINE_MODEL_DIR")
    try:
        artifact = profiles.validate_artifact(model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    profile, reason = profiles.select_profile(free_mib, args.profile)
    profile = profile.with_overrides(
        max_len=args.max_len, mtp_kv_len=args.mtp_kv, vit_graph_shapes=args.vit_graphs,
        action_window_frames=args.action_window, frame_size=args.frame,
        reasoning_history_rounds=args.rounds, force_thinking_steps=args.force_thinking)
    prompt_tokens = profiles.client_prompt_tokens(args.client_dir, model)
    warning = profiles.check_prompt_budget(profile, args.frame, prompt_tokens=prompt_tokens)

    print(f"model    {model}  ({artifact['shards']} shards, {artifact['tensors']} tensors)")
    print(f"gpu      {total_mib - free_mib:5d} MiB used, {free_mib} MiB free of {total_mib} MiB")
    print(f"choice   {reason}")
    if prompt_tokens:
        print(f"prompt   {prompt_tokens} tokens (measured from {args.client_dir}/prompts)")
    print(profiles.describe(profile))
    if warning:
        print(f"warning  {warning}")
    print(f"client   send {profile.frame_size} frames "
          f"(client: --frame-size {profile.frame_size})")

    env = dict(os.environ)
    env.update(profile.settings())
    env["MODEL_PATH"] = str(model)
    if args.no_warmup:
        env["SKIP_ENGINE_WARMUP"] = "1"

    reasoning = args.reasoning or not args.instant
    server_args = ["--host", str(args.host), "--port", str(args.port),
                   "--action-window-frames", str(profile.action_window_frames),
                   "--idle-reset-secs", "3600",
                   "--reasoning" if reasoning else "--no-reasoning"]
    if reasoning:
        # --reasoning-history-rounds and --force-thinking-steps are rejected in
        # instant mode by the server itself
        server_args += ["--reasoning-history-rounds", str(profile.reasoning_history_rounds),
                        "--force-thinking-steps", str(profile.force_thinking_steps)]
    server_args += extra

    # Invoke the server the same way start.ps1 / start.sh ultimately do. Delegating to
    # them would re-parse host/port (PowerShell binds `--port` to `-Port` and fails),
    # and this launcher already validated the artifact the scripts would check.
    launcher = [str(profiles.server_python(SERVER)), "-m", "sash.server"] + server_args
    if args.dry_run:
        print("\nenvironment:")
        for key in sorted(set(profile.settings()) | {"MODEL_PATH", "SKIP_ENGINE_WARMUP"}):
            if key in env:
                print(f"  {key}={env[key]}")
        print("\ncommand:\n  " + " ".join(launcher))
        return 0

    print("\nstarting:", " ".join(launcher), flush=True)
    try:
        return subprocess.call(launcher, env=env, cwd=str(SERVER))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
