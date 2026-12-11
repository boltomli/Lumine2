<h1 align="center">Client and Server Contract</h1>
<p align="center">Who observes, who decides, who presses the keys</p>
<p align="center"><strong>English</strong> · <a href="CONTRACT.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Server</a> · <a href="API.md">API</a> · <a href="CONFIGURATION.md">Configuration</a> · <a href="APPLE_SILICON.md">Apple Silicon</a></p>

This document is the contract between the game client (`client/`) and the model
server (`server/`, CUDA or Apple Silicon). It says which side owns which
decision, so that neither side has to guess.

<a id="the-split"></a>

## 1. The Split in One Line

> **The client observes and executes; the server decides.**

The client owns the game: it captures the screen, sends what it sees, and
presses the keys the server named. The server owns the model: it decides
whether to think, how to sample, how much of the past to keep, how big a frame
it accepts, and what a well-formed answer looks like.

The rule that follows from that: **a policy that changes what the model does
is configured on the server.** The client reads it from `GET /health` and
follows it. The client never re-encodes a policy the server already owns, and
the server never asks the client to do something it can do itself.

<a id="routes"></a>

## 2. Four Routes

| Route | Purpose | Owner |
|---|---|---|
| `GET /health` | Report the server's policy | Server |
| `POST /warmup` | Prefill the client's system prompt | Client asks, server does |
| `POST /v1/chat/completions` | Send one observation, get one decision | Both |
| `POST /reset` | Drop the conversation (KV cache, thought history) | Client asks, server does |

Everything else -- sampling, window sizes, frame caps, thinking budgets -- is
server configuration, not part of the request.

`POST /warmup` is optional: it exists on the Apple Silicon server, and a
client that gets a 404 simply carries on.

<a id="ownership"></a>

## 3. Who Owns What

| Decision | Owner | Where it is set | How the client learns it |
|---|---|---|---|
| Evaluation mode: `reasoning` or `instant` | Server | `--reasoning` / `--no-reasoning` | `/health` → `reasoning` |
| Thinking gate and thought budget | Server | `--force-thinking-steps`, `--thinking-budget-tokens` | `/health` (informational) |
| Sampling: temperature, top-p, per phase | Server | `--reasoning-temperature`, `--action-top-p`, … | `/health` (informational) |
| Thought history and action-frame window | Server | `--reasoning-history-rounds`, `--action-window-frames` | `/health` → `reasoning_history_rounds` |
| Largest accepted frame | Server | `--frame-size` | `/health` → `frame_size` |
| Output budget of one reply | Server | `--max-output-tokens`, `SERVER_MAX_OUTPUT_TOKENS` | `/health` → `max_output_tokens` |
| Action envelope validation | Server | always on | a malformed reply never reaches the client |
| Screen capture, note injection | Client | `--frame-size`, `--step-interval` | — |
| The system prompt (what the model is told) | Client | the prompt files, `--instruction` | — |
| Turning the mouse totals into movements | Client | `--mouse-granularity` | — |
| Pressing keys and moving the mouse | Client | the protocol | — |
| When to reset the session | Client | `--stall-streak`, `--stall-resets` | — |

Two consequences worth stating explicitly:

- **The mode is not negotiable per request.** A request may carry
  `action_only`, but only to agree with the server. A contradicting value is
  rejected with **HTTP 400** rather than quietly switching modes behind the
  client's back.
- **The frame size is the server's cap.** The client is asked for small frames
  (it saves bandwidth and CPU), but the server enforces the cap, because the
  server is what owns the per-reply time budget.

The prompt is the client's, and that has a consequence for the first action:
prefilling ~1700 prompt tokens costs about ten seconds, which is more than a
whole action may take. The client therefore hands its prompt to the server
once, before the game starts (`POST /warmup`), and the server prefills it
while the game is not yet running. The first action then only pays for its
own frame.

<a id="request"></a>

## 4. The Request

```json
{
  "model": "Lumine2",
  "messages": [
    {"role": "system", "content": "<the complete system prompt>"},
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}]}
  ],
  "max_tokens": 512,
  "stream": false
}
```

| Field | Meaning |
|---|---|
| `messages[0]` | The system prompt. It selects the prompt for the mode and the history policy; changing it starts a new session. |
| `messages[-1]` | The current observation: one frame, plus an optional text note for this turn only. |
| `max_tokens` / `max_completion_tokens` | A request for a budget, not a command. The server clamps it to its own cap. |
| `stream` | `false` returns one validated reply; `true` returns SSE after the whole turn has been validated. |
| `model` | Informational; the server serves the model it was started with. |
| `action_only` | Optional. Must agree with the server's mode, otherwise HTTP 400. |
| `observation_index` | Optional, on the last message. The server keeps it in its history so a logged thought round can be matched with the frames the client saved. |

The server reads the first and the last message; earlier turns in `messages`
are ignored, because the server owns the history.

<a id="response"></a>

## 5. The Response

```json
{
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "<the action envelope>"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 1249, "completion_tokens": 48, "total_tokens": 1297},
  "reasoning_context": {"history": []}
}
```

- `choices[0].message.content` is the **action envelope** (section 7). It ends
  at `<|action_end|>`: the chat envelope token `<|im_end|>` is not part of the
  protocol and is not published.
- `reasoning_context` is present in `reasoning` mode and holds the sparse
  prefix the server actually used, with `image_ref` placeholders instead of
  base64 frames. It is the client's only view of what the server kept.
- `X-Evaluation-Timing` carries the server's own timings; it is diagnostic and
  must never break a request.

<a id="health"></a>

## 6. `GET /health`: Required and Informational

The health report carries two kinds of field.

**Required** -- the client refuses to start without them:

| Field | Type | Why the client needs it |
|---|---|---|
| `reasoning` | bool | Selects the prompt (reasoning / instant) and the mode. |
| `reasoning_history_rounds` | int ≥ 0 | Reasoning mode only. The prompt promises this many thought rounds to the model, so the two must agree. |

**Informational** -- reported, logged, never asserted:

`force_thinking_steps`, `action_window_frames`, `max_len`, `frame_size`,
`max_output_tokens`, `reasoning_temperature`, `reasoning_top_p`,
`action_temperature`, `action_top_p`, and the engine, cache and kernel status.

A server that reports only the required fields is a valid server. The client
follows the policy it cannot see.

<a id="protocol"></a>

## 7. The Action Protocol

The wire format of one reply:

```text
<|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>keys<|action_sep|>…<|action_end|>
```

- `<|thought_start|>…<|thought_end|>` is optional. It carries the model's plan
  for this turn.
- `dx dy wheel` are the **batch totals** of the mouse movement over the whole
  batch, not per-frame values.
- Every `<|action_sep|>` starts another frame; one to six frames are allowed.
  A frame without keys presses nothing.
- The keys are the model's names (`E`, `Shift`, `Space`, `Esc`, …). The
  client maps them to input names.

**The server validates the envelope; the client interprets it.** The server
checks that a reply has exactly one action block, that the mouse header holds
three integers inside the allowed range, that the frame count is within the
protocol and that every key name is known. It does not split the movement.
The client is the only side that turns the batch totals into movements, and
the only side that presses anything.

How the totals become movements is the client's choice, because the totals
themselves do not change: `--mouse-granularity batch` (the default) injects
the whole displacement of a step once, and `--mouse-granularity split` spreads
it over the six frames of the step. One movement of fifteen pixels survives
Windows' pointer acceleration; six movements of two or three pixels can be
rounded away, and a model that asks for fifteen pixels a step is common.
`python -m lumine2_client --mouse-probe 200 0` measures which way the system
in front of the operator behaves.

The client also converts the numbers before it injects them. The model plans
in the pixels of the frame it saw, the frame may be smaller than the screen
crop it came from, the server may cap the frame size, and the display scales
relative mouse input by its DPI. The client undoes all of it, so one model
pixel stays one pixel on the screen, and it prints the scale once per run.

Because the client and the server are installed separately and cannot import
each other, the protocol tables exist twice. `server/tests/test_protocol_parity.py`
is what keeps them honest: the server has to accept exactly the replies the
client can parse, and both have to read the same key names, the same limits
and the same batch size.

<a id="invariants"></a>

## 8. The Invariants

1. The client sends an observation; the server returns a decision.
2. The server's mode is the only mode. A contradicting `action_only` is a 400.
3. Every published reply is an envelope the client can execute: exactly one
   action block, the mouse header within range, every key name known.
4. The mouse totals are preserved exactly: what the model asked for is what
   the mouse does. Only the client decides how the total reaches the game.
5. A reasoning-mode reply always carries `reasoning_context`.
6. The server never publishes text behind `<|action_end|>`.
7. One inference at a time; a concurrent request gets a 409.
8. A reset forgets the conversation, not the client's standing instruction:
   a session that still holds nothing but the prefilled prompt keeps it, so a
   reset does not put the whole prefill back into the next turn.

<a id="compatibility"></a>

## 9. Compatibility

- A client that still sends `action_only` is accepted as long as it agrees
  with the server's mode.
- `include_reasoning_context` is no longer needed: a reasoning-mode reply
  always carries the prefix. The field is accepted and ignored.
- `/health` keeps reporting every field it used to report. Only the client's
  *requirements* changed, and they got weaker.
