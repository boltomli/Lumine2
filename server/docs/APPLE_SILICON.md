<h1 align="center">Lumine 2 on Apple Silicon (int4 / MLX)</h1>

<p align="center"><strong>English</strong> · <a href="APPLE_SILICON.zh-CN.md">简体中文</a> · <a href="INSTALL.md">Install guide</a></p>

This page describes the Mac server under `server/tools/`: how it runs the int4 weights on Apple Silicon, what a turn does end to end, how many milliseconds each parameter costs, and where to look when the agent watches instead of acting.

---

## 1. What a turn does

```
  game client lumine2_client
        │  system prompt (the puzzle template) + one frame (data:image/jpeg) + max_tokens
        ▼
  POST /v1/chat/completions
        ▼
  apple_server._run_turn
        │
        ├─ ① decode the image → fit it into --frame-size (the server enforces this)
        │
        ├─ ② the session: MLXSession.turn()
        │      ├─ incremental mRoPE positions (RopeTracker, O(1) per turn)
        │      ├─ the window: SlidingKVCache keeps the last N turns, drops whole turns
        │      ├─ prefill: only the new frame (~225 vision tokens at 640x360)
        │      └─ decode: the thinking gate (_ThinkingGate) + dual-phase sampling (_PhaseSampler)
        │
        ├─ ③ validate the action envelope (sash.protocol.action_validation)
        ▼
  reply  <|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>keys…<|action_end|>
        ▼
  the client parses it into six action slices
```

The same system prompt is prefilled **once**. The session keeps its KV cache across requests, so every turn after the first only adds one frame plus the previous answer. That is why turn 2 is much faster than turn 1.

### Warmup

The system prompt is around 1250 tokens and takes six to seven seconds to prefill on an M4 -- more than a whole turn is allowed to take. The client therefore hands its prompt to the server **before the game starts** (`POST /warmup`), and the server prefills it while the game is not yet running. The first request then only has to prefill its frame (12.1s -> 4.5s).

Two ways to get a warm prefix, and they need the same thing: the prompt has to be the one the client sends, byte for byte.

- `POST /warmup` (what the game client does): the client sends the prompt it built, the server prefills it. This is the way that needs no files.
- `--warmup-prompt-file` (what the server does at startup): the file has to hold the finished prompt. `python -m lumine2_client --dump-prompt /tmp/prompt.txt` writes exactly that file, placeholders filled and the cadence note appended.

A prompt that does not match is not a warmup: the session is rebuilt on the first request and the prefill lands inside that action again.

`POST /reset` forgets the conversation, not the standing instruction: a session that still holds nothing but the prefilled prompt keeps it, so the client can reset at startup without paying for the prefill twice.

---

## 2. Where the five seconds go

Measured on an M4 / 16 GB (puzzle prompt, 640x360):

| Stage | Cost | Decided by |
|---|---|---|
| prefill the frame | 1.8s (640x360) / 6.4s (1280x720) | `--frame-size` |
| decode thought + action | 52 ms/token | `--thinking-budget-tokens` |
| rows a turn adds | about 340 rows (640x360) | the frame size |
| a bigger cache makes every token cost more | 51 ms/token at 1.5k rows, 52 ms at 4.6k rows | `--window-turns` |

So roughly:

```
a turn ≈ 1.8s (prefill) + (thought tokens + action tokens) × 52ms
```

A 1280x720 frame is about 900 vision tokens, and prefilling them takes 6.4 seconds -- that one item blows the budget. It is the same trade the CUDA 360p / 720p int4 profiles make.

---

## 3. Server flags

```bash
cd server
python tools/apple_server.py --model ../models/Lumine2-int4 --port 8081 \
    --warmup-prompt-file ../client/prompts/games/puzzle_generic_cn.txt \
    --warmup-instruction "找出房间里的钥匙。"
```

That command already uses the puzzle-profile defaults. The rest:

| Flag | Default | What it does |
|---|---|---|
| `--frame-size` | `640x360` | The largest frame the server accepts; **anything bigger is downscaled**. The frame is the most expensive part of a turn |
| `--force-thinking-steps` | `1` | Think on every turn. 1 = every turn; N = force one after N-1 turns without a thought; <= 0 lets the model decide |
| `--thinking-budget-tokens` | `32` | Cap on the thought length in tokens; this is the gate that protects the per-turn time |
| `--window` | `slide` | What happens when the window outgrows its turns: `none` resets the session, `slide` drops the oldest turns' rows and keeps the recurrent state, `rebuild` rolls the recurrent state back and prefills the retained turns |
| `--window-turns` | `16` | How many turns the window keeps. More turns means more of the agent's trial-and-error notes survive |
| `--max-len` | `8192` | The KV capacity in tokens; it has to hold the system prompt plus the window |
| `--max-output-tokens` | `256` | The server's own cap on one reply; a request may ask for less, never for more |
| `--reasoning-temperature` / `--reasoning-top-p` | `1.0` / `0.95` | Sampling inside a thought |
| `--action-temperature` / `--action-top-p` | `1.0` / `0.99` | Sampling of the action block |
| `--no-reasoning` | off | Instant mode: actions only, no thought |
| `--warmup-prompt-file` / `--warmup-instruction` | empty | The system prompt to prefill at startup |

`/health` reports every setting that is in effect, and the client reads the mode from there. The mode, the sampling and the frame cap belong to the server; the client sends an observation and executes the action. The full split is in the [client and server contract](CONTRACT.md).

---

## 4. Client flags

```bash
cd client
python -m lumine2_client --game puzzle \
    --model-api-url http://192.168.3.103:8081 \
    --frame-size 640x360 --step-interval 5
```

| Flag | Meaning |
|---|---|
| `--frame-size` | The frame the client sends. The server downscales it again, but **downscaling on the client saves bandwidth**; without it the client sends 1280x720 |
| `--step-interval` | How many seconds between one captured frame and one requested action. 0 means "act as soon as the server replies". Five suits a puzzle game and matches the server's per-turn budget |
| `--max-steps` | How many steps to run |

The client also has a **stall guard**: three frames without any change plus three steps without any input and it calls the agent stuck, injects a note, and clears the server context after at most three times. So "the agent does nothing" shows up as "it keeps starting over".

---

## 5. Sampling: a thought and an action are not one temperature

The CUDA server does not sample a whole turn with one setting: the thought uses the reasoning temperature and top-p, the action uses the action ones (see `sash/kernels/phase_temperature.py`). The phase starts at `<|thought_start|>` and ends at `<|thought_end|>`, `<|action_start|>`, `<|action_end|>` or `<|im_end|>`. The Mac side implements the same rule.

**Greedy decoding makes an agent stand still**: every step takes the argmax, so the model replays the same action forever. Measured over forty turns, not one carried a key press, while the thoughts said "I will press E to pick it up" eleven times -- it said it would act and did not. The empty action leaves the screen unchanged, the client's stall guard clears the context, and the agent starts over, which is what "it only watches and then stops acting" looks like from the outside.

The thinking gate (`_ThinkingGate`) also guarantees two things:

* the action block may not open inside a thought -- when the model wants to act, `<|thought_end|>` is forced first, and the header is masked for as long as the thought lasts;
* the action block's separators are masked inside a thought (the equivalent of the CUDA action grammar), otherwise a reply can turn into an action body without its header, which the client cannot parse.

Masking the header is not just about the separators: without it the model can open a **second** action block inside a thought, and a reply with two action blocks is not an envelope the client can execute -- the turn would end in an error instead of an action. The mask is applied after the "does the model want to act?" decision, because a masked token is exactly the one the model can no longer pick.

---

## 6. The window and the session

* `slide`: after every turn the oldest turn's KV rows are dropped and the **recurrent state is kept** (GDN). Same semantics as the CUDA `evict_turn_span`, O(1) per turn, and the cheapest.
* `rebuild`: the recurrent state is rolled back as well and the retained turns are prefilled again. The cleanest state, but the rebuild turn takes seconds.
* `none`: nothing is dropped and the session resets when the cache fills. The fullest context, and it gets slower and slower.

Evicted rows **keep their absolute positions** (there is no reverse RoPE rotation), so the phase of the retained rows and their distance to the new query stay correct.

---

## 7. Troubleshooting

| Symptom | Look at |
|---|---|
| The agent watches and never clicks | `reasoning_temperature` / `action_temperature` in `/health`; they have to be 1.0 -- greedy decoding is the root cause of this symptom |
| The same action repeats | The sampling flags above, and whether the thought is always cut off by `--thinking-budget-tokens` |
| A turn takes more than five seconds | `prefill_s` vs `decode_s` in `x_timing`: a large prefill means the frame is too big (`--frame-size`), a large decode means the thought is too long (`--thinking-budget-tokens`) |
| The first turn is slow | The warmup did not match: the prompt has to be the one the client sends. `POST /warmup` does that by itself; with `--warmup-prompt-file` the file has to hold the finished prompt |
| The reply cannot be parsed | The `invalid reply` line in the server log; usually an unclosed thought or an action block without its header |
| The server answers 500 | The raw reply in `[apple-server] invalid reply` in the log |

`x_timing` appears both in the response body and in the `X-Evaluation-Timing` header (the same field name the CUDA server uses).

---

## 8. Known limits

* **The frame size is a hard constraint.** Only 640x360 fits the five-second budget, so the model sees less than the game's native resolution. Seeing more means ten seconds per turn.
* **A 16-turn window is about 80 seconds of memory.** Past that it is latency, not memory, that runs out: the cache grows by only ~100 MiB, but every token gets more expensive.
* **Real-time behaviour**: a five-second turn against a game that runs at 200 ms per frame means the agent really does decide once every five seconds. That is the speed of int4 on a Mac, not a protocol problem.
