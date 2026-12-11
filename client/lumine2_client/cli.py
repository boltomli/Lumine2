"""Command line, prompt loading, and startup for the evaluation loop."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import threading

from lumine2_client.config import CONFIG_PATH, apply_config
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.model.action_protocol import ACTION_FPS, OBS_FPS
from lumine2_client.model.frame_size import DEFAULT_FRAME_SIZE, parse_frame_size
from lumine2_client.model.interruptible import InterruptibleModel
from lumine2_client.paths import PROMPT_ROOT


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Manually open a game and run real-time evaluation. Press Ctrl+F12 to stop.")
    parser.add_argument("--instruction",
                        help="Task instruction; overrides games.<game>.instruction and "
                             "default_instruction in config.json")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--process-name",
                        help="Running game executable name, e.g. GTA5.exe (used to focus the game window); "
                             "overrides games.<game>.process_name in config.json")
    target.add_argument("--window-id", type=window_id,
                        help="Handle of the open game window to focus and control: an HWND on Windows, "
                             "an X11 window id on Linux (decimal or 0x hex); process_name in "
                             "config.json is ignored")
    parser.add_argument("--game", help="Prompt name in prompts/games/; omit to choose interactively")
    parser.add_argument("--dump-prompt", metavar="PATH",
                        help="Write the exact system prompt this run would send to PATH and exit. "
                             "Give that file to the server's --warmup-prompt-file and it can "
                             "prefill the prefix before the first action instead of inside it")
    parser.add_argument("--mouse-granularity", choices=("batch", "split"), default="batch",
                        help="How the mouse displacement of a step reaches the game. 'batch' "
                             "injects the whole displacement once, at the start of the step: the "
                             "game integrates the same total, and a movement of a few pixels is "
                             "not lost to Windows' pointer acceleration (default: %(default)s). "
                             "'split' spreads it over the six frames of the step, which turns "
                             "the view more smoothly but sends many tiny movements the system "
                             "may round away")
    parser.add_argument("--mouse-probe", nargs=2, type=int, metavar=("DX", "DY"),
                        help="Inject DX DY pixels of mouse movement into the focused window, "
                             "once as a single movement and once split over six frames, report "
                             "how far the pointer actually moved each time, and exit. Use it to "
                             "tell 'the model did not ask' from 'the system rounded the "
                             "movement away' from 'the game ignored the injection'")
    parser.add_argument("--start-delay", type=float, default=5,
                        help="Seconds before focusing/controlling the game (default: %(default)s)")
    parser.add_argument("--monitor-index", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 runs until Ctrl+F12")
    parser.add_argument("--frame-size", default=None,
                        help="Max model input resolution WxH (e.g. 1280x720, 960x540, 864x480, 640x360, or auto; capped at 1920x1080; overrides LUMINE_FRAME_SIZE, default: 1280x720)")
    parser.add_argument("--step-interval", type=float, default=0.0,
                        help="Capture one frame and request one action every N seconds; "
                             "0 keeps the default pace (act as soon as the server replies). "
                             "Use 5 for a deliberate, puzzle-style agent.")
    parser.add_argument("--capture-order", choices=("auto", "after-action", "before-action"),
                        default="auto",
                        help="When the next frame is captured. 'after-action' takes it once the "
                             "previous action has run, so the model always sees the result of its "
                             "own action, at the cost of about 200 ms per step. 'before-action' "
                             "takes it before the action runs, so the inference overlaps the "
                             "action: the step is shorter, but the picture lags one step. "
                             "'auto' uses 'after-action' for reasoning mode and 'before-action' "
                             "for instant mode (default: %(default)s)")
    parser.add_argument("--stall-streak", type=int, default=3,
                        help="Consecutive idle steps (no input at all and an unchanged frame) "
                             "that trigger the anti-stall reminder in the next request; "
                             "0 disables the guard (default: %(default)s)")
    parser.add_argument("--stall-frame-delta", type=float, default=0.002,
                        help="Frame change below which the screen counts as unchanged, "
                             "0..1 (default: %(default)s)")
    parser.add_argument("--stall-resets", type=int, default=3,
                        help="How often a stalled agent may have its model history cleared "
                             "before the client stops resetting it (default: %(default)s)")
    parser.add_argument("--action-settle-ms", type=float, default=200,
                        help="How long the client waits for a frame that was captured after "
                             "the last action, so the model never reads the screen from "
                             "before its own action; 0 disables the wait "
                             "(default: %(default)s)")
    parser.add_argument("--no-crop-window", action="store_true",
                        help="Capture the full monitor instead of cropping to the focused game window")
    parser.add_argument("--user-mouse-pause-ms", type=float, default=0.0,
                        help="Pause agent for N ms after physical user mouse input (0 disables; try 750 when enabling; default: %(default)s)")
    parser.add_argument("--execution-data-path", type=Path)
    parser.add_argument("--config", type=Path,
                        help=f"JSON config file (default: {CONFIG_PATH.name} in the client directory)")
    parser.add_argument("--model-api-url", metavar="URL",
                        help="Use a compatible model service for this run; overrides MODEL_API_URL and MODEL_BASE_URL")
    parser.add_argument("--stop-on-stdin-close", action="store_true",
                        help="Stop as soon as standard input closes, so that a program which started "
                             "the client (a launcher) can stop it on any system; requires --game")
    args = parser.parse_args(argv)
    if args.stop_on_stdin_close:
        try:
            args.stop_descriptor = sys.stdin.fileno()
        except (AttributeError, OSError, ValueError):
            parser.error("--stop-on-stdin-close needs an open standard input")
        if args.game is None:
            parser.error("--stop-on-stdin-close needs --game")
    if args.model_api_url is not None:
        from lumine2_client.model.client import normalize_endpoint

        try:
            args.model_api_url = normalize_endpoint(args.model_api_url)
        except ValueError as exc:
            parser.error(f"--model-api-url: {exc}")
    if args.process_name is not None:
        args.process_name = args.process_name.strip()
        if not args.process_name:
            parser.error("--process-name must not be empty")
    if args.instruction is not None and not args.instruction.strip():
        parser.error("--instruction must not be empty")
    if not 0 <= args.start_delay < float("inf"):
        parser.error("--start-delay must be finite and >= 0")
    if not 0 <= args.user_mouse_pause_ms < float("inf"):
        parser.error("--user-mouse-pause-ms must be finite and >= 0")
    if not 0 <= args.step_interval < float("inf"):
        parser.error("--step-interval must be finite and >= 0")
    if args.stall_streak < 0:
        parser.error("--stall-streak must be >= 0")
    if not 0 < args.stall_frame_delta <= 1:
        parser.error("--stall-frame-delta must be > 0 and <= 1")
    if args.stall_resets < 0:
        parser.error("--stall-resets must be >= 0")
    if not 0 <= args.action_settle_ms < float("inf"):
        parser.error("--action-settle-ms must be finite and >= 0")
    if args.monitor_index < 1 or args.max_steps < 0:
        parser.error("--monitor-index must be >= 1 and --max-steps must be >= 0")
    args.frame_size = args.frame_size or os.environ.get("LUMINE_FRAME_SIZE") or DEFAULT_FRAME_SIZE
    try:
        parse_frame_size(args.frame_size)
    except ValueError as exc:
        parser.error(f"--frame-size: {exc}")
    return args


def window_id(text):
    """Parse a window handle given in decimal or 0x hexadecimal notation."""
    try:
        value = int(text, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a window id: {text!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError("a window id must be positive")
    return value


def stop_when_closed(descriptor, stop_event):
    """Set the stop event once the input behind this file descriptor ends.

    The process that started the client holds the other end. It stops the
    client by closing it, and the client also stops if that process dies.
    The descriptor is read directly: a daemon thread left waiting inside
    sys.stdin would abort the interpreter when the client exits on its own.
    """
    def watch():
        try:
            while os.read(descriptor, 4096):
                pass
        except OSError:
            pass  # a broken input is a closed one
        stop_event.set()

    threading.Thread(target=watch, name="general-game-stop-stream", daemon=True).start()


# prompts/games/<game>.txt holds everything up to the mode section and is shared by
# both modes; prompts/modes/<mode>[.en].txt supplies the mode-specific ending.
# Games whose name ends in "_en" (or "-en") use the English mode endings.
GAME_ROOT = PROMPT_ROOT / "games"
MODE_ROOT = PROMPT_ROOT / "modes"


def prompt_language(game):
    """Prompt language: "en" for games named "*_en" (or "*-en"), otherwise "zh"."""
    return "en" if game.endswith(("_en", "-en")) else "zh"


def list_games():
    """Prompt names in prompts/games/, which are also the game names in config.json."""
    return sorted((path.stem for path in GAME_ROOT.glob("*.txt")), key=str.casefold)


def select_game(args, games):
    """Resolve --game, or ask for it, before connecting to the model server."""
    if not games:
        raise ValueError(f"No game prompts found in {GAME_ROOT}")
    if args.game is None:
        print(f"Select a game prompt ({GAME_ROOT}):", flush=True)
        for index, game in enumerate(games, 1):
            print(f"  {index}. {game}")
        while True:
            try:
                choice = input("Enter a game number or full game name: ").strip()
            except EOFError as exc:
                raise ValueError("Cannot choose interactively; pass --game with a prompt name.") from exc
            if choice in games:
                args.game = choice
                break
            if choice.isdecimal() and 1 <= int(choice) <= len(games):
                args.game = games[int(choice) - 1]
                break
            print("Invalid choice; enter a number or full game name from the list.", flush=True)
    if args.game not in games:
        raise ValueError(f"No prompt for game {args.game!r}; omit --game to list and choose one.")
    return args.game


def load_prompt(game, mode):
    """Join the shared game prompt with the ending for the server-selected mode."""
    game_path = GAME_ROOT / f"{game}.txt"
    suffix = "" if prompt_language(game) == "zh" else f".{prompt_language(game)}"
    mode_path = MODE_ROOT / f"{mode}{suffix}.txt"
    body = game_path.read_text(encoding="utf-8-sig").rstrip()
    if not body:
        raise ValueError(f"Empty system prompt: {game_path}")
    ending = mode_path.read_text(encoding="utf-8-sig").strip()
    print(f"Using game prompt ({mode} mode): {game_path} + {mode_path.name}", flush=True)
    return body + "\n\n" + ending


OBS_INTERVAL_IDLE_CN = "一次模型回复的耗时"
OBS_INTERVAL_IDLE_EN = "one model reply"


def sample_interval_text(step_interval, language="zh"):
    """How the sampling interval is written in the system prompt.

    A paced run states its exact interval. An unpaced run takes one frame per
    model reply, so the prompt says that instead of the protocol's nominal
    200 ms, which no longer describes what the model receives. Telling the
    model the real interval keeps it from reading a long gap as a frozen
    screen and waiting for the next frame.
    """
    if not step_interval or step_interval <= 0:
        return OBS_INTERVAL_IDLE_CN if language == "zh" else OBS_INTERVAL_IDLE_EN
    return f"{step_interval:g}秒" if language == "zh" else f"{step_interval:g} seconds"


def cadence_summary(step_interval, language="zh"):
    """One console line describing the sampling cadence of this run."""
    if not step_interval or step_interval <= 0:
        return "one frame per model reply (the game keeps running between two frames)"
    return (f"one frame every {sample_interval_text(step_interval, language)} "
            "(the game keeps running between two frames)")


CADENCE_NOTE_EN = (
    "[Runtime cadence] Frames are really sampled every {interval}, while each action still "
    "covers only 200 ms (6 slices of 33 ms). The game keeps running between two frames: "
    "enemies, NPCs and mechanisms may have moved or triggered. Judge the situation from the "
    "current frame only, and do not assume the screen is continuous."
)
CADENCE_NOTE_CN = (
    "【本次运行的观察节奏】画面实际每隔 {interval} 采样一次，而每步动作仍然只覆盖 200ms"
    "（6 个 33ms 时间片）。两帧之间游戏仍在推进：敌人、NPC、机关都可能已经移动或触发。"
    "请只根据当前画面判断局势，不要假设画面是连续的。"
)
CADENCE_IDLE_NOTE_EN = (
    "[Runtime cadence] Frames are not sampled continuously: one frame is taken after each "
    "model reply, so consecutive frames are one model reply apart (usually seconds, up to "
    "tens of seconds). The game keeps running between two frames: enemies, NPCs and "
    "mechanisms may have moved or triggered. Judge the situation from the current frame "
    "only, and do not treat waiting for one more frame as a cheap wait."
)
CADENCE_IDLE_NOTE_CN = (
    "【本次运行的观察节奏】画面并不是连续采样：每一帧都在上一轮模型推理结束后才截取，"
    "因此相邻两帧之间相隔一次模型回复（通常是数秒，最多几十秒）。"
    "两帧之间游戏仍在推进：敌人、NPC、机关都可能已经移动或触发。"
    "请只根据当前画面判断局势，不要把“再看一帧”当成廉价的等待。"
)


def cadence_note(step_interval, language="zh"):
    """Extra system prompt lines describing the sampling cadence of this run.

    Both paced and unpaced runs get a note: an unpaced run is the one whose
    real interval differs most from the protocol's nominal 200 ms.
    """
    if not step_interval or step_interval <= 0:
        return CADENCE_IDLE_NOTE_CN if language == "zh" else CADENCE_IDLE_NOTE_EN
    template = CADENCE_NOTE_CN if language == "zh" else CADENCE_NOTE_EN
    return template.format(interval=sample_interval_text(step_interval, language))


def build_system_prompt(template, instruction, history_rounds=None, obs_interval=None):
    """Fill the runtime placeholders of a complete system prompt template."""
    if "<instruction>" not in template:
        raise ValueError("System prompt template is missing the <instruction> placeholder")
    if "<history_rounds>" in template:
        if history_rounds is None:
            raise ValueError("Template contains <history_rounds>, but the server did not report reasoning_history_rounds")
        template = template.replace("<history_rounds>", str(history_rounds))
    if "<obs_interval>" in template:
        # Without an explicit interval the prompt keeps the protocol's nominal one.
        template = template.replace("<obs_interval>", obs_interval or "200ms")
    return template.replace("<instruction>", instruction)


def run_evaluation(run_loop, argv=None):
    args = parse_args(argv)
    if args.mouse_probe is not None:
        # The probe answers one question on its own: does an injected mouse
        # movement reach the game?  It needs neither a game prompt nor the
        # model server, only the focused window.
        from lumine2_client.env.mouse_probe import format_report, probe

        try:
            report = probe(args.mouse_probe[0], args.mouse_probe[1])
        except RuntimeError as exc:
            print(f"The mouse probe cannot run here: {exc}", flush=True)
            return
        print(format_report(report), flush=True)
        return
    games = list_games()
    select_game(args, games)
    apply_config(args, games)
    print(f"Instruction: {args.instruction}", flush=True)
    print(f"Keys released at batch handoff: {', '.join(sorted(args.handoff_release_keys)) or '(none)'}", flush=True)
    from lumine2_client.model.client import make_model_client
    from lumine2_client.model.frame_size import effective_frame_size, set_server_frame_size
    from lumine2_client.model.inference import set_target_frame_size
    resolved_size = set_target_frame_size(args.frame_size)
    size_label = f"{resolved_size[0]}x{resolved_size[1]}" if resolved_size else "auto (capped at 1920x1080)"
    # Window cropping is implemented for Windows only; Linux captures the monitor.
    crop_to_window = not args.no_crop_window and sys.platform == "win32"
    print(f"Capture: {'game window crop' if crop_to_window else 'full monitor'} -> model input {size_label}", flush=True)
    save_path = args.execution_data_path or Path(
        f"execution_data/general_game_async_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Execution log: {save_path.resolve()}", flush=True)
    print("Press Ctrl+F12 to stop at any time (Ctrl+C also works).", flush=True)
    try:
        with StopController() as stop, make_model_client(endpoint=args.model_api_url) as client:
            if args.stop_on_stdin_close:
                stop_when_closed(args.stop_descriptor, stop.event)
            server_config = stop.call(client.check_server_config, log_path=save_path)
            # The server caps the frame it accepts, so the model never sees a
            # larger one.  Sending that size keeps the pixels the model plans
            # the mouse in and the pixels the input layer moves in the same
            # frame.
            server_frame = set_server_frame_size(server_config.get("frame_size"))
            if server_frame:
                effective = effective_frame_size()
                print(f"Server frame cap: {server_config['frame_size']} -> model input "
                      f"{effective[0]}x{effective[1]}", flush=True)
            prompt = load_prompt(args.game, client.mode)
            system_prompt = build_system_prompt(
                prompt, args.instruction, server_config.get("reasoning_history_rounds"),
                obs_interval=sample_interval_text(args.step_interval, prompt_language(args.game)))
            note = cadence_note(args.step_interval, prompt_language(args.game))
            if note:
                system_prompt += "\n\n" + note
                print(f"Cadence: {cadence_summary(args.step_interval, prompt_language(args.game))}.",
                      flush=True)
            if args.dump_prompt:
                # The prompt belongs to the client; the server may prefill it.
                # Handing it over as a file lets the server warm the prefix up
                # before the first action, instead of inside it.
                dump_path = Path(args.dump_prompt)
                dump_path.parent.mkdir(parents=True, exist_ok=True)
                dump_path.write_text(system_prompt, encoding="utf-8")
                print(f"System prompt written to {dump_path.resolve()}", flush=True)
                return
            # The server prefills the prompt before the first action, so the
            # prefill does not land inside that action.
            if client.warmup(system_prompt):
                print("System prompt prefilled on the server.", flush=True)
            model = InterruptibleModel(client, stop)
            # The capture stack is only needed for the game itself; --dump-prompt
            # stops before it, so exporting a prompt needs no capture stack.
            from lumine2_client.env.game_env import CAPTURE_BEFORE_COUNTDOWN, GeneralGameEnv

            # Reset before the countdown so server setup cannot consume switch time.
            model.reset()

            def open_game():
                return GeneralGameEnv(obs_fps=OBS_FPS, action_fps=ACTION_FPS,
                                      monitor_index=args.monitor_index, stop_event=stop.event,
                                      process_name=args.process_name, window_id=args.window_id,
                                      crop_to_window=crop_to_window)

            # Linux asks for screen-sharing consent, which must not eat into the
            # countdown or cover the game; Windows starts capture afterwards.
            game = open_game() if CAPTURE_BEFORE_COUNTDOWN else None
            try:
                if args.window_id is not None:
                    print(f"Model ready; focusing game window {args.window_id:#x} in {args.start_delay:g}s.", flush=True)
                elif args.process_name:
                    print(f"Model ready; focusing game process {args.process_name} in {args.start_delay:g}s.", flush=True)
                else:
                    print(f"Model ready; switch to the open game within {args.start_delay:g}s.", flush=True)
                stop.wait(args.start_delay)
                if game is None:
                    game = open_game()
                with save_path.open("a", encoding="utf-8") as fout:
                    run_loop(game, model, args, fout, system_prompt=system_prompt)
            finally:
                if game is not None:
                    game.close()
    except KeyboardInterrupt:
        print("Stopped. Model-controlled keys and mouse buttons released.", flush=True)
