"""Serve the int4 artifact on Apple Silicon over the OpenAI-compatible API.

This is the Mac counterpart of ``sash.server``: same endpoints, same request
and response shapes, same session semantics -- the game client cannot tell
which one it is talking to.

    python tools/apple_server.py --model ../models/Lumine2-int4 --port 8000

What it reuses from the CUDA server:

* ``sash.protocol.action_validation`` -- reply validation;
* ``sash.protocol.action_only``      -- the action-only decoding policy;
* ``sash.protocol.reasoning_history`` -- the thinking history;
* ``sash.special_tokens``             -- the token ids the policy needs.

What it cannot reuse: the CUDA engine itself.  The turn runs through
``tools.mlx_session``, which keeps one KV cache per session and prefills only
the new frame.

The puzzle profile -- a decision every five seconds, and a thought on every
one of them:

    python tools/apple_server.py --model ../models/Lumine2-int4 --port 8081 \\
        --warmup-prompt-file ../client/prompts/games/puzzle_generic_cn.txt \\
        --warmup-instruction "找出房间里的钥匙。"

``--force-thinking-steps 1`` opens a thought on every turn,
``--thinking-budget-tokens`` caps how long a thought may run, and the window
keeps sixteen turns -- enough for the model to remember what it already
tried -- so the context stays small enough for an action to fit into five
seconds.  The warmup prefills the system prompt while the server starts,
which takes the slow first prefill off the first action.

The frame size is the other half of the budget, and the server owns it: a
1280x720 frame is about 900 tokens of vision and prefills them in six seconds
on an M4, so the server downscales anything larger than ``--frame-size``
(640x360 by default) and keeps an action inside five seconds.  The game
client is asked for small frames too, but it is not the one that enforces the
cap -- that is the same trade the CUDA server's 360p int4 profile makes.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import io
import json
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from mlx_vlm.sample_utils import apply_top_p  # noqa: E402
from PIL import Image  # noqa: E402

from sash.protocol.action_only import (  # noqa: E402
    FORBIDDEN_IDS,
    FORBIDDEN_MARKERS,
    PROTOCOL_VERSION,
    ZERO_MASS_LOGIT,
    resolve_action_only,
)
from sash.protocol.action_validation import validate_action_reply  # noqa: E402
from sash.protocol.reasoning_history import ReasoningHistory  # noqa: E402
from sash.special_tokens import (  # noqa: E402
    ACTION_END_ID,
    ACTION_START_ID,
    IM_END,
    IM_END_ID,
    THOUGHT_END_ID,
    THOUGHT_START,
    THOUGHT_START_ID,
)
from sash.frame_size import parse_frame_size  # noqa: E402
from tools.mlx_session import MLXSession  # noqa: E402

# The action block's separator.  sash.special_tokens does not carry an id for
# it -- it is not a stop token and nothing compares it by id -- but the
# tokenizer maps it to this one, and the gate needs it.
ACTION_SEP_ID = 248079

MODEL_NAME = "Lumine2"
IDLE_RESET_SECS = 10.0
ACTION_WINDOW_FRAMES = 6
REASONING_HISTORY_ROUNDS = 15

# Every bit of model work runs on this one thread.  MLX ties an array to the
# stream it was created on, and a stream belongs to the thread that made it,
# so a cache built on one thread cannot be read from another.  One worker
# also means one inference at a time without a second lock.
INFERENCE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="apple-inference")


class State:
    model = None
    processor = None
    config = None
    session: MLXSession | None = None
    reasoning: ReasoningHistory | None = None
    system_prompt: str | None = None
    last_request_ts = 0.0
    total_turns = 0
    last_stats = None
    # Server-owned policy, mirrored by the CUDA server's startup flags.
    reasoning_mode = True
    force_thinking_steps = 0
    steps_since_thinking = 0
    thinking_budget_tokens = 0
    action_window_frames = ACTION_WINDOW_FRAMES
    reasoning_history_rounds = REASONING_HISTORY_ROUNDS
    max_len = 24_000
    max_output_tokens = 256
    window_policy = "rebuild"
    window_turns = 6
    frame_size = (640, 360)
    reasoning_temperature = 1.0
    reasoning_top_p = 1.0
    action_temperature = 1.0
    action_top_p = 1.0
    lock = threading.Lock()      # one inference at a time (409 for the rest)
    session_lock = threading.Lock()


STATE = State()


# ── request helpers ──────────────────────────────────────────────────────────
def _decode_image_url(part: dict):
    """Turn an OpenAI image_url part into a PIL image."""
    raw = part.get("image_url")
    url = raw.get("url", "") if isinstance(raw, dict) else (raw or "")
    if not isinstance(url, str) or not url:
        raise ValueError("image_url part has no url")
    if url.startswith("data:"):
        head, _, payload = url.partition(",")
        if not payload:
            raise ValueError("malformed data url")
        if ";base64" in head:
            data = base64.b64decode(payload)
        else:
            data = payload.encode()
    else:
        raise ValueError("only data: image urls are supported")
    return Image.open(io.BytesIO(data)).convert("RGB")


def _fit_frame(image, box):
    """Fit a frame into ``box`` (width, height), keeping its aspect ratio.

    The frame is the largest part of a turn: a 1280x720 frame is about 900
    tokens of vision, and prefilling them costs six seconds on an M4, while
    640x360 costs under two.  The client is asked for a small frame, but the
    server enforces the cap anyway -- it is the one that owns the per-action
    time budget, and it cannot let a caller decide that.
    """
    if box is None:
        return image
    max_w, max_h = box
    width, height = image.size
    scale = min(1.0, max_w / max(width, 1), max_h / max(height, 1))
    if scale >= 1.0:
        return image
    new_w = max(32, int(round(width * scale)))
    new_h = max(32, int(round(height * scale)))
    return image.resize((new_w, new_h), Image.BICUBIC)


def _split_messages(messages):
    """Return (system_text, user_content_parts) from the request messages."""
    system = None
    user_parts = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            system = message.get("content")
        elif role == "user":
            content = message.get("content")
            if isinstance(content, str):
                user_parts.append({"type": "text", "text": content})
            elif isinstance(content, list):
                user_parts.extend(p for p in content if isinstance(p, dict))
    if system is None:
        raise ValueError("the request has no system message")
    if not isinstance(system, str):
        raise ValueError("the system message must be a string")
    return system, user_parts


def _fill_prompt(system_text: str, action_only: bool) -> str:
    """Fill the runtime placeholders the CUDA server also fills."""
    mode = "Instant" if action_only else "Adaptive Thinking"
    if "<thinking_mode>" in system_text:
        system_text = system_text.replace("<thinking_mode>", mode)
    return system_text


def _action_only_processor():
    """Mask the thinking markers out of the target distribution.

    The CUDA server does the same thing inside its captured graph
    (``sash.protocol.action_only.mask_reasoning_logits``); this is the MLX
    equivalent, applied after the temperature transform.
    """
    ids = mx.array(list(FORBIDDEN_IDS))

    def _mask(tokens, logits):
        logits[:, ids] = ZERO_MASS_LOGIT
        return logits

    return _mask


def _only_token(logits, token_id):
    """Hard-select one token and mask the rest out."""
    out = mx.full(logits.shape, ZERO_MASS_LOGIT, dtype=logits.dtype)
    out[:, token_id] = 0.0
    return out


# The tokens that end the reasoning phase (sash/kernels/phase_temperature.py).
PHASE_END_IDS = (THOUGHT_END_ID, ACTION_START_ID, ACTION_END_ID, IM_END_ID)


class _ActionStart:
    """Open the action block with its header, like the CUDA server does.

    The CUDA server hard-selects <|action_start|> as the first token of an
    action-only turn (``_sample_first_token``); the envelope is then always
    well formed, whatever the model would have opened the turn with.
    """

    def __init__(self):
        self.step = 0

    def __call__(self, tokens, logits):
        step = self.step
        self.step += 1
        if step == 0:
            return _only_token(logits, ACTION_START_ID)
        return logits


class _Phase:
    """Which sampling phase a turn is in.

    The CUDA server does not sample a whole turn with one setting: the
    thought is sampled with the reasoning settings and the action with the
    action settings.  The phase starts at <|thought_start|> and ends at
    <|thought_end|>, <|action_start|>, <|action_end|> or <|im_end|> -- the
    same rule as ``sash.kernels.phase_temperature.phase_after_token``.
    """

    def __init__(self):
        self.in_reasoning = False

    def after(self, token):
        """Move the phase on with the token that was just sampled."""
        self.in_reasoning = (
            (self.in_reasoning or token == THOUGHT_START_ID)
            and token not in PHASE_END_IDS
        )
        return self.in_reasoning


class _PhaseSampler:
    """Sample with the settings of the phase the turn is in.

    The temperature comes first and the nucleus filter runs on the tempered
    distribution, the way the CUDA server does it ("Filter AFTER
    temperature scaling").  Greedy decoding would pin the model to its
    argmax, which is how an agent ends up replaying the same empty action
    over and over: the thought says it will press a key, the action says
    nothing happened.
    """

    def __init__(self, phase, reasoning_temperature, reasoning_top_p,
                 action_temperature, action_top_p):
        self.phase = phase
        self.reasoning_temperature = float(reasoning_temperature)
        self.reasoning_top_p = float(reasoning_top_p)
        self.action_temperature = float(action_temperature)
        self.action_top_p = float(action_top_p)

    def __call__(self, logprobs):
        if self.phase.in_reasoning:
            temp, top_p = self.reasoning_temperature, self.reasoning_top_p
        else:
            temp, top_p = self.action_temperature, self.action_top_p
        if temp <= 0:
            return mx.argmax(logprobs, axis=-1)
        scaled = logprobs * (1.0 / temp)
        if 0 < top_p < 1.0:
            scaled = apply_top_p(scaled, top_p)
        return mx.random.categorical(scaled)


class _ThinkingGate:
    """Force the opening token and cap the thought length.

    The CUDA server does both inside its captured graph: ``force_thinking``
    hard-selects <|thought_start|> as the first token of a turn, and the
    thinking budget closes the thought once it has used up its tokens, so a
    turn cannot outgrow its time budget.  The MLX path gets the same effect
    from the logits processors, which see every generated token.

    The budget matters for the action rate: a thought is worth a few hundred
    milliseconds per token on an M4, so an unbounded thought would blow the
    per-action budget the game needs.

    The gate also keeps the envelope well formed: the action block may not
    open inside a thought.  When the model wants to act, the thought is
    closed first, so a reply is
    ``<|thought_start|>...<|thought_end|><|action_start|>...``.
    """

    def __init__(self, phase, force_start, budget):
        self.phase = phase
        self.force_start = force_start
        self.budget = int(budget)
        self.step = 0
        self.in_thinking = False
        self.thought_tokens = 0

    def __call__(self, tokens, logits):
        step = self.step
        self.step += 1
        if step == 0:
            if self.force_start:
                return _only_token(logits, THOUGHT_START_ID)
            return logits
        last = int(tokens[-1])
        self.phase.after(last)
        if last == THOUGHT_END_ID:
            self.in_thinking = False
            return logits
        if last == THOUGHT_START_ID:
            # The thought opens here, but the model has not written any of it
            # yet: it may already want to act, so the checks below still run.
            self.in_thinking = True
            self.thought_tokens = 0
        elif not self.in_thinking:
            return logits
        self.thought_tokens += 1
        if self.budget > 0 and self.thought_tokens >= self.budget:
            # The budget is spent: the thought has to end here.
            return _only_token(logits, THOUGHT_END_ID)
        # The action block's own separators do not belong inside a thought.
        # Masking them is what the CUDA server's grammar does, and it is what
        # keeps a thought from turning into an action body without its header
        # ("0 0 0<|action_sep|>..."), which the client cannot parse.
        logits[:, ACTION_SEP_ID] = ZERO_MASS_LOGIT
        logits[:, ACTION_END_ID] = ZERO_MASS_LOGIT
        # The action block may not *open* inside a thought either: a reply with
        # two action blocks is not an envelope the client can execute.  The
        # CUDA server's grammar forbids the same transition in its thought
        # state.  Whether the model wants to act is decided before the header
        # is masked, because a masked token is exactly the one the model
        # cannot pick -- the decision has to be made on the unmasked logits.
        wants_action = int(mx.argmax(logits, axis=-1)) == ACTION_START_ID
        logits[:, ACTION_START_ID] = ZERO_MASS_LOGIT
        if wants_action:
            # The model is done thinking and wants to act.  Close the thought
            # first: the action block may not open inside one, and a thought
            # that is never closed is not a thought the client can read.
            return _only_token(logits, THOUGHT_END_ID)
        return logits


def _should_force_thinking():
    """Force turn N when the preceding N-1 turns did not start thinking."""
    return (
        STATE.force_thinking_steps > 0
        and STATE.steps_since_thinking >= STATE.force_thinking_steps - 1
    )


def _record_thinking_result(started_thinking: bool):
    if started_thinking:
        STATE.steps_since_thinking = 0
    else:
        STATE.steps_since_thinking += 1


def _sanitize_history(history):
    """Strip raw image payloads down to image_ref placeholders."""
    out = []
    for turn_idx, pair in enumerate(history):
        sanitized = []
        for message in pair:
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        raw = part.get("image_url")
                        url = raw.get("url", "") if isinstance(raw, dict) else (raw or "")
                        parts.append({"type": "image_ref", "turn": turn_idx,
                                      "bytes": len(url) if isinstance(url, str) else 0})
                    else:
                        parts.append(copy.deepcopy(part))
                sanitized.append({**message, "content": parts})
            else:
                sanitized.append(dict(message))
        out.append(sanitized)
    return out


# ── app ──────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    from mlx_vlm.utils import load_processor

    from tools.mlx_load_int4 import load_int4_model

    args = app.state.args
    print(f"[apple-server] loading {args.model}", flush=True)
    model, config = load_int4_model(args.model, verbose=True)
    STATE.model = model
    STATE.config = config
    STATE.processor = load_processor(Path(args.model))
    STATE.reasoning_mode = args.reasoning
    STATE.force_thinking_steps = args.force_thinking_steps
    STATE.thinking_budget_tokens = args.thinking_budget_tokens
    STATE.steps_since_thinking = 0
    STATE.action_window_frames = args.action_window_frames
    STATE.reasoning_history_rounds = args.reasoning_history_rounds
    STATE.max_len = args.max_len
    STATE.max_output_tokens = args.max_output_tokens
    STATE.window_policy = args.window
    STATE.window_turns = args.window_turns
    STATE.reasoning = ReasoningHistory(history_rounds=args.reasoning_history_rounds)
    STATE.frame_size = args.frame_size
    STATE.reasoning_temperature = args.reasoning_temperature
    STATE.reasoning_top_p = args.reasoning_top_p
    STATE.action_temperature = args.action_temperature
    STATE.action_top_p = args.action_top_p
    print(f"[apple-server] ready on {args.host}:{args.port} "
          f"({'reasoning' if args.reasoning else 'instant'} mode)", flush=True)
    if args.warmup_prompt_file:
        INFERENCE.submit(_warmup, args)
    yield


def _warmup(args):
    """Prefill the system prompt before the first request arrives.

    The game's system prompt is around 1100 tokens.  Prefilling them takes
    the model several seconds, which would land on the first action -- the
    one action the game waits longest for.  Warming the prefix up in the
    background moves that cost off the critical path: the first request
    then only prefills its frame.

    The prompt has to be the one the game client sends, placeholders
    included; a client that sends something else simply gets a fresh
    session, exactly as before.
    """
    try:
        system = Path(args.warmup_prompt_file).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"[apple-server] warmup failed to read the prompt: {exc}", flush=True)
        return
    if "<instruction>" in system:
        if not args.warmup_instruction:
            print("[apple-server] warmup skipped: the prompt has an <instruction> "
                  "placeholder but no --warmup-instruction was given", flush=True)
            return
        system = system.replace("<instruction>", args.warmup_instruction)
    if "<history_rounds>" in system:
        system = system.replace("<history_rounds>", str(args.reasoning_history_rounds))
    if "<obs_interval>" in system:
        system = system.replace("<obs_interval>", "200ms")
    system = _fill_prompt(system, action_only=False)
    _warmup_prompt(system)


def _warmup_prompt(system):
    """Prefill a system prompt on the inference thread.

    The prompt belongs to the client -- it decides what the model is told --
    but prefilling it is the one thing the server can do *before* the first
    action, so that the prefill does not land inside that action.
    """
    t0 = time.perf_counter()
    try:
        with STATE.session_lock:
            if (STATE.session is not None and STATE.system_prompt == system
                    and STATE.session.turns == 0 and STATE.session.system_prefilled):
                return  # already warm, and there is no conversation to forget
            session = MLXSession(
                model=STATE.model,
                processor=STATE.processor,
                config=STATE.config,
                system_prompt=system,
                max_tokens=256,
                temperature=0.0,
                max_context=STATE.max_len,
                window_policy=STATE.window_policy,
                window_turns=STATE.window_turns,
            )
            session.warmup()
            STATE.session = session
            STATE.system_prompt = system
            STATE.reasoning = ReasoningHistory(
                history_rounds=STATE.reasoning.history_rounds if STATE.reasoning
                else REASONING_HISTORY_ROUNDS
            )
    except Exception as exc:  # a failed warmup must not stop the server
        print(f"[apple-server] warmup failed: {exc}", flush=True)
        return
    print(f"[apple-server] warmup done in {time.perf_counter() - t0:.1f}s "
          f"({session.live_rows} rows)", flush=True)


app = FastAPI(title="Lumine 2 (Apple Silicon / int4)", lifespan=lifespan)


@app.get("/health")
def health():
    session = STATE.session
    body = {
        "status": "ok",
        "engine": "mlx-int4",
        "backend": "apple-silicon",
        "device": mx.device_info().get("device_name", "unknown"),
        "model": MODEL_NAME,
        "busy": STATE.lock.locked(),
        "action_only_supported": True,
        "action_only_protocol_version": PROTOCOL_VERSION,
        "action_only_forbidden_markers": list(FORBIDDEN_MARKERS),
        "action_only_streaming_supported": False,
        # The mode is server-owned; the client reads it from here.
        "reasoning": STATE.reasoning_mode,
        "force_thinking_steps": STATE.force_thinking_steps,
        "thinking_budget_tokens": STATE.thinking_budget_tokens,
        "action_window_frames": STATE.action_window_frames,
        "max_len": STATE.max_len,
        "reasoning_history_rounds": STATE.reasoning.history_rounds if STATE.reasoning else 0,
        "reasoning_rounds": len(STATE.reasoning.reasoning) if STATE.reasoning else 0,
        "action_frames": STATE.reasoning.action_frames if STATE.reasoning else 0,
        "weights_active_gib": round(mx.get_active_memory() / 2**30, 3),
        "weights_peak_gib": round(mx.get_peak_memory() / 2**30, 3),
        "session": {
            "turns": session.turns if session else 0,
            "context_tokens": session.context_tokens if session else 0,
            "live_rows": session.live_rows if session else 0,
            "total_turns": STATE.total_turns,
        },
        "window_policy": STATE.window_policy,
        "window_turns": STATE.window_turns,
        "frame_size": (f"{STATE.frame_size[0]}x{STATE.frame_size[1]}"
                       if STATE.frame_size else "none"),
        "max_output_tokens": STATE.max_output_tokens,
        "last_turn": STATE.last_stats.as_dict() if STATE.last_stats else None,
    }
    if STATE.reasoning_mode:
        body["reasoning_temperature"] = STATE.reasoning_temperature
        body["reasoning_top_p"] = STATE.reasoning_top_p
    body["action_temperature"] = STATE.action_temperature
    body["action_top_p"] = STATE.action_top_p
    return body


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [
        {"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "lumine"},
    ]}


@app.post("/reset")
async def reset():
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(INFERENCE, _reset)
    return {"status": "reset"}


@app.post("/warmup")
async def warmup(body: dict):
    """Prefill the client's system prompt.

    The prompt is the client's: it decides what the model is told.  The server
    owns the model, and prefilling the prompt is what it can do before the
    first action so that the prefill does not land inside that action.  The
    client sends its prompt once, before the game starts.
    """
    system = body.get("system")
    if not isinstance(system, str) or not system.strip():
        raise HTTPException(status_code=400, detail="system must be a non-empty string")
    if not STATE.model:
        raise HTTPException(status_code=503, detail="the model is still loading")
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(INFERENCE, _warmup_prompt, system)
    session = STATE.session
    return {"status": "ok", "rows": session.live_rows if session else 0}


def _reset():
    """Forget the conversation.

    A reset drops the frames and the thoughts, not the client's standing
    instruction: a session that still holds nothing but the prefilled system
    prompt has no conversation to forget, and dropping the prefix would put
    the whole prefill back into the next turn -- the one turn that has to fit
    into the same budget as the ones after it.
    """
    with STATE.session_lock:
        session = STATE.session
        keep_prefix = (session is not None and session.turns == 0
                       and session.system_prefilled)
        if session is not None and not keep_prefix:
            session.reset()
        if STATE.reasoning:
            STATE.reasoning = ReasoningHistory(history_rounds=STATE.reasoning.history_rounds)
        if not keep_prefix:
            STATE.system_prompt = None
        STATE.steps_since_thinking = 0


@app.post("/v1/chat/completions")
async def chat_completions(body: dict):
    if not STATE.model:
        raise HTTPException(status_code=503, detail="the model is still loading")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise HTTPException(status_code=400, detail="messages must be a non-empty list")

    try:
        # The server owns the mode; a request may not contradict it.
        action_only = resolve_action_only(body, server_reasoning=STATE.reasoning_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw_max_tokens = body.get("max_completion_tokens")
    if raw_max_tokens is None:
        raw_max_tokens = body.get("max_tokens")
    try:
        max_tokens = 512 if raw_max_tokens is None else int(raw_max_tokens)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="max_tokens must be a positive integer") from exc
    if max_tokens < 1:
        raise HTTPException(status_code=400, detail="max_tokens must be >= 1")
    # The request asks for a budget; the server decides how much of it it spends.
    if STATE.max_output_tokens > 0:
        max_tokens = min(max_tokens, STATE.max_output_tokens)
    # The retained prefix is the client's only view of what the server kept, so
    # a reasoning-mode turn always returns it.
    include_context = STATE.reasoning_mode

    try:
        system_text, user_parts = _split_messages(messages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    system_text = _fill_prompt(system_text, action_only)

    image = None
    text = ""
    for part in user_parts:
        if part.get("type") == "image_url":
            try:
                image = _decode_image_url(part)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"bad image: {exc}") from exc
        elif part.get("type") == "text":
            text += part.get("text", "")
    # One inference at a time; the CUDA server answers 409 for the others.
    if not STATE.lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Model inference slot is busy")
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            INFERENCE, _run_turn, system_text, image, text, max_tokens, action_only, include_context,
        )
    finally:
        STATE.lock.release()


def _run_turn(system_text, image, text, max_tokens, action_only, include_context):
    started = time.perf_counter()

    # The frame cap belongs here, not in the client: the server is what owns
    # the per-action time budget, and the vision tokens of a full-HD frame
    # would blow it.
    if image is not None:
        image = _fit_frame(image, STATE.frame_size)

    # A changed system prompt invalidates the cached prefix.
    with STATE.session_lock:
        if STATE.session is None or STATE.system_prompt != system_text:
            STATE.session = MLXSession(
                model=STATE.model,
                processor=STATE.processor,
                config=STATE.config,
                system_prompt=system_text,
                max_tokens=max_tokens,
                # The phase sampler below does the sampling; this is only the
                # fallback for a turn without one.
                temperature=1.0,
                max_context=STATE.max_len,
                window_policy=STATE.window_policy,
                window_turns=STATE.window_turns,
            )
            STATE.system_prompt = system_text
            STATE.reasoning = ReasoningHistory(
                history_rounds=STATE.reasoning.history_rounds if STATE.reasoning else REASONING_HISTORY_ROUNDS
            )
        session = STATE.session

    processors = []
    phase = _Phase()
    if action_only:
        # The instant mode never thinks, so the thought markers are masked out
        # and the action block is opened right away, like the CUDA server's
        # action_only policy does.
        processors.append(_action_only_processor())
        processors.append(_ActionStart())
    else:
        processors.append(_ThinkingGate(
            phase=phase,
            force_start=_should_force_thinking(),
            budget=STATE.thinking_budget_tokens,
        ))
    sampler = _PhaseSampler(
        phase,
        STATE.reasoning_temperature, STATE.reasoning_top_p,
        STATE.action_temperature, STATE.action_top_p,
    )
    reply, stats = session.turn(
        image_path=image,
        text=text,
        max_tokens=max_tokens,
        logits_processors=processors,
        sampler=sampler,
    )
    reply = reply.strip()
    # <|im_end|> is the chat envelope, not part of the action protocol: the
    # client parses the envelope and rejects anything behind <|action_end|>.
    reply = reply.removesuffix(IM_END)
    _record_thinking_result(reply.startswith(THOUGHT_START))

    # Validate the envelope the client is about to parse.
    try:
        validate_action_reply(reply)
    except ValueError as exc:
        print(f"[apple-server] invalid reply: {exc}\n  raw: {reply!r}", flush=True)
        raise HTTPException(status_code=500,
                            detail=f"invalid action reply: {exc}; raw={reply!r}") from exc

    user_message = {"role": "user", "content": [
        *([{"type": "image_url", "image_url": {"url": "<image>"}}] if image is not None else []),
        *([{"type": "text", "text": text}] if text else []),
    ]}
    STATE.reasoning.append_turn(user_message, reply)

    STATE.total_turns += 1
    STATE.last_request_ts = time.time()
    STATE.last_stats = stats

    response = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body_model(),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": reply},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": stats.prompt_tokens,
            "completion_tokens": stats.generated_tokens,
            "total_tokens": stats.prompt_tokens + stats.generated_tokens,
        },
    }
    if include_context:
        response["reasoning_context"] = {
            "history": _sanitize_history(STATE.reasoning.reasoning),
            "reasoning_history_rounds": STATE.reasoning.history_rounds,
            "action_frames_before_current": STATE.reasoning.action_frames,
            "action_window_frames": ACTION_WINDOW_FRAMES,
        }
    response["x_timing"] = {
        **stats.as_dict(),
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    # The CUDA server reports the same numbers in this header, and the game
    # client reads them (see client/lumine2_client/model/client.py).
    payload = JSONResponse(response)
    payload.headers["X-Evaluation-Timing"] = json.dumps(
        {**stats.as_dict(), "server_total_ms": response["x_timing"]["total_ms"]},
        separators=(",", ":"),
    )
    return payload


def body_model():
    return MODEL_NAME


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../models/Lumine2-int4")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reasoning", dest="reasoning", action="store_true", default=True,
                    help="thinking mode (the CUDA server's default)")
    ap.add_argument("--no-reasoning", dest="reasoning", action="store_false",
                    help="instant mode: actions only")
    ap.add_argument("--reasoning-history-rounds", type=int, default=REASONING_HISTORY_ROUNDS)
    ap.add_argument("--action-window-frames", type=int, default=ACTION_WINDOW_FRAMES)
    ap.add_argument("--force-thinking-steps", type=int, default=1,
                    help="force a thought when the preceding N-1 turns did not "
                         "think; 1 thinks every turn, <= 0 lets the model choose")
    ap.add_argument("--thinking-budget-tokens", type=int, default=32,
                    help="cap a thought at this many tokens (0: no cap); the "
                         "per-action time budget is what this protects")
    ap.add_argument("--max-len", type=int, default=8192,
                    help="the KV capacity in tokens; the game's action window "
                         "(6 frames) plus the reasoning history fit well inside it")
    ap.add_argument("--max-output-tokens", type=int, default=256,
                    help="the server's own cap on one reply; a request may ask for "
                         "less, never for more (0 disables the cap)")
    ap.add_argument("--window", default="slide", choices=["none", "slide", "rebuild"],
                    help="what happens when the window outgrows --window-turns: "
                         "none resets the session, slide drops the oldest turns' "
                         "KV rows and keeps the recurrent state, rebuild rolls the "
                         "recurrent state back and prefills the retained turns")
    ap.add_argument("--window-turns", type=int, default=16,
                    help="how many turns the window keeps")
    ap.add_argument("--warmup-prompt-file", default="",
                    help="the game client's system prompt template; the server "
                         "prefills it at startup so the first action is not "
                         "slower than the ones after it")
    ap.add_argument("--warmup-instruction", default="",
                    help="the task instruction the game client sends, for the "
                         "<instruction> placeholder of the warmup prompt")
    ap.add_argument("--frame-size", type=parse_frame_size, default=(640, 360),
                    help="the largest frame the server accepts, as WxH; it "
                         "downscales anything larger, because a 1280x720 frame "
                         "costs about six seconds of prefill on an M4 while "
                         "640x360 costs under two (0 disables the cap)")
    ap.add_argument("--reasoning-temperature", type=float, default=1.0,
                    help="sampling temperature inside a thought")
    ap.add_argument("--reasoning-top-p", type=float, default=0.95,
                    help="nucleus threshold inside a thought")
    ap.add_argument("--action-temperature", type=float, default=1.0,
                    help="sampling temperature for the action block")
    ap.add_argument("--action-top-p", type=float, default=0.99,
                    help="nucleus threshold for the action block")
    args = ap.parse_args(argv)

    import uvicorn
    app.state.args = args
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
