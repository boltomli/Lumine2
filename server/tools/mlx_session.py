"""A SASH-style session over the MLX int4 model.

The CUDA server keeps the SASH memory (the last seconds of frames plus the
thinking history) in one KV cache and prefills only what is new.  This module
does the same on Apple Silicon, where Qwen3.5's two cache halves need
different treatment:

* the 8 full-attention layers keep a KV cache whose oldest rows can simply be
  dropped -- RoPE is relative, so a retained key keeps the phase it was
  computed with (``tools.mlx_cache.SlidingKVCache``);
* the 24 linear-attention (GDN) layers keep a *recurrent* state that cannot be
  rewound by dropping rows -- it can only be restored from a snapshot
  (``tools.mlx_cache.snapshot_recurrent_state``).

Two window policies follow from that:

``slide``
    Drop the oldest turns' rows and keep the recurrent state, which then holds
    a compressed summary of the evicted frames.  This is what the CUDA server
    does (``sash.engine.evict_turn_span``: "GDN recurrent/conv state is
    preserved, as in sliding") and it costs nothing.

``rebuild``
    Roll the recurrent state back to the start of the conversation and prefill
    the retained turns again, so the model state is exactly what it would have
    been if the dropped turns had never happened.  This is the CUDA server's
    reasoning-compaction pattern.

The difference matters more than it looks.  The recurrent state and the
attention window have to describe roughly the same history: the linear
attention layers keep a summary of *every* token they have seen, while the full
attention layers only see the rows that are still in the cache.  With
``slide`` the summary runs ahead of the window -- one evicted turn per turn,
and more if the window is only trimmed when it overflows -- and the model
starts to contradict itself: on a long session it degrades from a well-formed
action envelope to a malformed one.  With ``rebuild`` the two always agree,
because the recurrent state is rolled back with the window.

Measured over 120 turns (see ``tools/mlx_long_session.py``): ``rebuild`` keeps
every reply well formed, ``slide`` starts to break around turn 40 on a
repetitive workload.

Both policies keep the absolute token positions, so the retained keys keep the
RoPE phase they were computed with and the new queries keep their distance to
them.

A turn therefore works like this:

1. render the whole conversation with the model's chat template;
2. keep only the text appended since the previous turn;
3. preprocess *only the new frame* -- older frames are already in the cache;
4. compute the mRoPE positions incrementally (mlx-vlm's own ``get_rope_index``
   walks the whole token sequence in Python, which is far too slow for a
   session that runs for hours);
5. prefill just those tokens against the existing cache and decode.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx  # noqa: E402

from mlx_vlm.utils import prepare_inputs  # noqa: E402

# The CUDA server stops a turn on these two ids: the action envelope's end,
# or the chat template's turn end.  They live in sash.special_tokens so that the
# server and this Apple tool cannot drift apart.
from sash.special_tokens import STOP_IDS  # noqa: E402
from tools.mlx_cache import (  # noqa: E402
    SlidingKVCache,
    WindowController,
    make_window_cache,
    recurrent_state_bytes,
)

DEFAULT_MAX_TOKENS = 64
# How many cached tokens the session keeps before the window starts sliding.
DEFAULT_MAX_CONTEXT = 24_000

WINDOW_NONE = "none"
WINDOW_SLIDE = "slide"
WINDOW_REBUILD = "rebuild"
WINDOW_POLICIES = (WINDOW_NONE, WINDOW_SLIDE, WINDOW_REBUILD)


@dataclass
class TurnStats:
    prompt_tokens: int = 0
    prefilled_tokens: int = 0
    generated_tokens: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    total_s: float = 0.0
    peak_memory_gib: float = 0.0
    reused_prefix: bool = False
    reset: bool = False
    window_action: str = ""
    evicted_rows: int = 0
    live_rows: int = 0
    rebuild_s: float = 0.0

    def as_dict(self):
        return {
            "prompt_tokens": self.prompt_tokens,
            "prefilled_tokens": self.prefilled_tokens,
            "generated_tokens": self.generated_tokens,
            "prefill_s": round(self.prefill_s, 3),
            "decode_s": round(self.decode_s, 3),
            "total_s": round(self.total_s, 3),
            "peak_memory_gib": round(self.peak_memory_gib, 2),
            "reused_prefix": self.reused_prefix,
            "reset": self.reset,
            "window_action": self.window_action,
            "evicted_rows": self.evicted_rows,
            "live_rows": self.live_rows,
            "rebuild_s": round(self.rebuild_s, 3),
        }


@dataclass
class TurnRecord:
    """What one turn added to the cache."""

    start: int                                  # the absolute row index of the turn
    rows: int                                   # how many rows it added
    pinned: int = 0                             # leading rows that must stay
    suffix: str = ""                            # the rendered text it appended
    image: object = None                        # the frame it carried
    user_message: object = None                 # the message it appended
    suffix_ids: list = field(default_factory=list)
    grids: list = field(default_factory=list)
    generated: list = field(default_factory=list)


class RopeTracker:
    """The mRoPE positions of a conversation, computed incrementally.

    mlx-vlm's ``get_rope_index`` walks the whole token sequence in Python and
    searches it for every image, which is O(n) per turn and O(n * images) over
    a session.  The scheme itself is simple: a text run gets consecutive
    positions and an image gets its spatial positions, after which the cursor
    advances by the grid's largest side.
    """

    def __init__(self, image_token_id, merge_size):
        self.image_token_id = int(image_token_id)
        self.merge_size = int(merge_size)
        self.cursor = 0      # the next free position
        self.total = 0       # the token count

    def reset(self):
        self.cursor = 0
        self.total = 0

    def extend(self, ids, grids):
        """Append a chunk; returns (positions (3, 1, len), rope delta (1, 1))."""
        n = len(ids)
        runs = []
        i = 0
        token = self.image_token_id
        while i < n:
            if ids[i] == token:
                j = i
                while j < n and ids[j] == token:
                    j += 1
                runs.append((i, j))
                i = j
            else:
                i += 1

        parts = []
        cursor = self.cursor
        st = 0
        gi = 0
        for start, end in runs:
            text_len = start - st
            if text_len:
                parts.append(self._text(text_len, cursor))
            t, h, w = (int(v) for v in grids[gi])
            lg_t = t
            lg_h = h // self.merge_size
            lg_w = w // self.merge_size
            t_index = mx.broadcast_to(
                mx.arange(lg_t).reshape(lg_t, 1), (lg_t, lg_h * lg_w)).flatten()
            h_index = mx.broadcast_to(
                mx.arange(lg_h).reshape(1, lg_h, 1), (lg_t, lg_h, lg_w)).flatten()
            w_index = mx.broadcast_to(
                mx.arange(lg_w).reshape(1, 1, lg_w), (lg_t, lg_h, lg_w)).flatten()
            parts.append(mx.stack([t_index, h_index, w_index]) + text_len + cursor)
            cursor += text_len + max(lg_t, lg_h, lg_w)
            st = end
            gi += 1
        text_len = n - st
        if text_len:
            parts.append(self._text(text_len, cursor))
            cursor += text_len

        positions = mx.concatenate(parts, axis=1).reshape(3, 1, n)
        self.cursor = cursor
        self.total += n
        # mlx-vlm's delta: max_position + 1 - token_count.
        delta = cursor - self.total
        return positions, mx.array([[delta]], dtype=mx.int32)

    @staticmethod
    def _text(length, cursor):
        idx = mx.arange(length, dtype=mx.int32).reshape(1, length)
        return mx.broadcast_to(idx, (3, length)) + cursor


@dataclass
class MLXSession:
    """One conversation: a KV cache plus the token ids that cache holds."""

    model: object
    processor: object
    config: object
    system_prompt: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = 0.0
    max_context: int = DEFAULT_MAX_CONTEXT
    window_policy: str = WINDOW_REBUILD
    window_turns: int = 6
    image_token_index: int | None = None

    cache: list = field(default_factory=list, init=False)
    controller: WindowController | None = field(default=None, init=False)
    cached_ids: list = field(default_factory=list, init=False)
    rendered: str = field(default_factory=str, init=False)
    messages: list = field(default_factory=list, init=False)
    turns: int = field(default_factory=int, init=False)
    stats: TurnStats = field(default_factory=TurnStats, init=False)

    # The whole conversation, as the model saw it: every prompt token plus
    # every generated token.
    all_ids: list = field(default_factory=list, init=False)
    # One (t, h, w) grid row per image, in conversation order.
    all_grids: list = field(default_factory=list, init=False)
    # The mRoPE positions of the conversation, (3, 1, len(all_ids)).
    positions: object = field(default=None, init=False)
    rope: RopeTracker | None = field(default=None, init=False)
    # One record per turn, so the window knows what to drop.
    turn_records: list = field(default_factory=list, init=False)
    # The rows of the system prompt; they are never evicted.
    pinned_rows: int = field(default_factory=int, init=False)
    # The system prompt's token ids, kept apart from the turns so that a
    # rebuild can put it back.
    system_ids: list = field(default_factory=list, init=False)
    # True when the system prompt was prefilled on its own, so it is not part
    # of any turn's rows.
    system_prefilled: bool = field(default_factory=bool, init=False)

    def __post_init__(self):
        if self.image_token_index is None:
            self.image_token_index = getattr(self.model.config, "image_token_index", None)
        if self.window_policy not in WINDOW_POLICIES:
            raise ValueError(f"unknown window policy {self.window_policy!r}")
        self.reset()

    # ── cache lifecycle ─────────────────────────────────────────────────────
    def reset(self):
        """Drop the cache and start a fresh conversation."""
        self.cache = make_window_cache(self.model)
        self.controller = WindowController(self.cache)
        self.cached_ids = []
        self.rendered = ""
        self.turns = 0
        self.all_ids = []
        self.all_grids = []
        self.positions = None
        self.turn_records = []
        self.pinned_rows = 0
        self.system_ids = []
        self.system_prefilled = False
        merge = getattr(self.model.config, "vision_config", None)
        merge_size = getattr(merge, "spatial_merge_size", 2) if merge else 2
        image_token = getattr(self.model.config, "image_token_id", None)
        if image_token is None:
            image_token = getattr(self.model.config, "image_token_index", 0)
        self.rope = RopeTracker(image_token, merge_size)
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def warmup(self, system_prompt=None):
        """Prefill the system prompt on its own.

        The game's system prompt is around 1100 tokens, and prefilling them
        takes the model several seconds -- more than a whole action is
        allowed to take.  Doing it before the first request arrives keeps
        the first action inside the same budget as the ones after it.

        The rows stay pinned, so the window never evicts them.  Returns True
        when the prompt was prefilled.
        """
        if self.turn_records or self.cached_ids:
            return False
        text = system_prompt if system_prompt is not None else self.system_prompt
        # The chat template needs a user message, so one is rendered with a
        # marker in it and the prefix in front of the marker is what gets
        # prefilled: the system prompt plus the header of the user turn.
        marker = "\x00warmup\x00"
        rendered = self.processor.apply_chat_template(
            [{"role": "system", "content": text},
             {"role": "user", "content": marker}],
            tokenize=False, add_generation_prompt=False,
        )
        cut = rendered.find(marker)
        if cut < 0:
            return False
        prefix = rendered[:cut]
        inputs = prepare_inputs(
            self.processor,
            images=None,
            prompts=prefix,
            image_token_index=self.image_token_index,
            add_special_tokens=False,
            return_tensors="mlx",
        )
        ids = [int(t) for t in inputs["input_ids"].reshape(-1)]
        if not ids:
            return False
        self._prefill_ids(ids, None, [])
        self.cached_ids = list(ids)
        self.all_ids = list(ids)
        self.rendered = prefix
        self.pinned_rows = len(ids)
        self.system_ids = list(ids)
        self.system_prefilled = True
        self.controller.pinned_rows = len(ids)
        return True

    @property
    def context_tokens(self):
        """The conversation's length, including the generated tokens."""
        return len(self.all_ids)

    @property
    def live_rows(self):
        """The rows the cache still holds."""
        return self.controller.live_rows if self.controller else 0

    # ── one turn ────────────────────────────────────────────────────────────
    def turn(self, image_path=None, text="", max_tokens=None, temperature=None,
             logits_processors=None, sampler=None):
        """Run one turn: one frame (optional) and one instruction.

        ``image_path`` may be a path or an already-decoded PIL image.
        Returns ``(reply, TurnStats)``.
        """
        t_start = time.perf_counter()
        stats = TurnStats()

        content = []
        if image_path is not None:
            content.append({"type": "image"})
        if text:
            content.append({"type": "text", "text": text})
        user_message = {"role": "user", "content": content}
        self.messages.append(user_message)

        rendered = self.processor.apply_chat_template(
            self.messages, tokenize=False, add_generation_prompt=True
        )
        # Everything appended since the previous turn; the earlier part is
        # already in the cache.
        suffix = rendered[len(self.rendered):]
        if not suffix:
            raise RuntimeError("the chat template produced no new text for this turn")

        images = [image_path] if image_path is not None else None
        inputs = prepare_inputs(
            self.processor,
            images=images,
            prompts=suffix,
            image_token_index=self.image_token_index,
            add_special_tokens=False,
            return_tensors="mlx",
        )
        ids = inputs["input_ids"]
        pixel_values = inputs.get("pixel_values")
        mask = inputs.get("attention_mask")
        grid = inputs.get("image_grid_thw")
        # Everything the processor produced besides the three fields
        # generate_step takes positionally (image_grid_thw, and the
        # video/audio variants) has to travel as keyword arguments.
        extra = {k: v for k, v in inputs.items()
                 if k not in ("input_ids", "pixel_values", "attention_mask")}

        suffix_ids = [int(t) for t in ids.reshape(-1)]
        grids = [list(row) for row in grid.tolist()] if grid is not None else []

        # Make room before prefilling: the window may have to slide.
        self._make_room(len(suffix_ids), stats, user_message)

        # The positions of the whole conversation, plus a lookahead for the
        # tokens that are about to be generated.  The model slices them by the
        # cache offset, so the decode steps need the slots after the prompt.
        lookahead = (max_tokens or self.max_tokens) + 2
        position_ids, rope_delta = self._positions_for(suffix_ids, grids, lookahead)

        self.all_ids.extend(suffix_ids)
        self.all_grids.extend(grids)

        stats.prompt_tokens = len(self.all_ids)
        stats.prefilled_tokens = len(suffix_ids)
        stats.reused_prefix = len(self.cached_ids) > 0

        t0 = time.perf_counter()
        from mlx_vlm.generate.ar import generate_step

        # mlx-vlm's generate() checks the stopping criteria itself; driving
        # generate_step directly means doing it here.
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        criteria = getattr(tokenizer, "stopping_criteria", None)
        if criteria is not None:
            criteria.reset(getattr(self.model.config, "eos_token_id", None))
            criteria.add_eos_token_ids(list(STOP_IDS))

        generated = []
        gen = generate_step(
            ids,
            self.model,
            pixel_values,
            mask,
            max_tokens=max_tokens or self.max_tokens,
            temperature=self.temperature if temperature is None else temperature,
            prompt_cache=self.cache,
            position_ids=position_ids,
            rope_deltas=rope_delta,
            logits_processors=logits_processors,
            sampler=sampler,
            **extra,
        )
        # The first token only arrives once the prompt has been prefilled, so
        # the two costs -- prefilling the new frame and decoding the answer --
        # can be told apart.  The per-action budget needs both: the prefill
        # grows with the window, the decode with the length of the thought.
        first_yield = None
        for token, _ in gen:
            if first_yield is None:
                first_yield = time.perf_counter()
                stats.prefill_s = first_yield - t0
            generated.append(token)
            if criteria is not None and criteria(token):
                break
        mx.eval(self.model.parameters())

        total_s = time.perf_counter() - t0
        if first_yield is None:
            stats.prefill_s = total_s
        stats.decode_s = total_s - stats.prefill_s
        stats.generated_tokens = len(generated)
        stats.total_s = time.perf_counter() - t_start
        stats.peak_memory_gib = mx.get_peak_memory() / 2**30
        stats.live_rows = self.live_rows

        reply = self._decode(generated)
        self.cached_ids = list(self.cached_ids) + suffix_ids + [int(t) for t in generated]
        self.all_ids.extend(int(t) for t in generated)
        # The generated tokens are part of the conversation as well.  Their
        # positions have to go into the track, or the next turn's positions
        # would be short by exactly the number of tokens that were generated.
        if generated:
            gen_positions, _ = self.rope.extend([int(t) for t in generated], [])
            self.positions = mx.concatenate([self.positions, gen_positions], axis=2)
        # The rendered text has to match the messages that are actually in the
        # cache: after a rebuild the dropped turns are gone from both.
        self.rendered = self.processor.apply_chat_template(
            self.messages, tokenize=False, add_generation_prompt=True
        )
        self.messages.append({"role": "assistant", "content": reply})
        self.turn_records.append(TurnRecord(
            start=self.controller.offset - len(suffix_ids) - len(generated),
            rows=len(suffix_ids) + len(generated),
            pinned=self._pinned_for(suffix_ids, len(self.turn_records)),
            suffix=suffix,
            image=image_path,
            user_message={"role": "user", "content": content},
            suffix_ids=suffix_ids,
            grids=grids,
            generated=[int(t) for t in generated],
        ))
        self.turns += 1
        self.stats = stats
        # The window slides one turn at a time, the way the client's action
        # window does.
        trimmed = self._trim_window()
        if trimmed:
            stats.window_action = "slide"
            stats.evicted_rows += trimmed
            stats.live_rows = self.live_rows
        return reply, stats

    # ── the window ──────────────────────────────────────────────────────────
    def _positions_for(self, suffix_ids, grids, lookahead):
        """The mRoPE positions of the conversation, plus a decode lookahead.

        The model slices the positions by the cache offset, so the slots after
        the prompt have to be there for the decode steps: those are the
        positions of the tokens that are about to be generated.
        """
        chunk, delta = self.rope.extend(list(suffix_ids), grids)
        self.positions = (
            chunk if self.positions is None
            else mx.concatenate([self.positions, chunk], axis=2)
        )
        tail = mx.broadcast_to(
            (self.rope.cursor + mx.arange(lookahead, dtype=mx.int32)).reshape(1, -1),
            (3, 1, lookahead),
        )
        return mx.concatenate([self.positions, tail], axis=2), delta

    def _pinned_for(self, suffix_ids, index):
        """How many of a turn's rows are the system prompt."""
        if index != 0:
            return 0
        if self.system_prefilled:
            # The system prompt was prefilled on its own, so it is not part
            # of any turn's rows.
            return 0
        if self.pinned_rows:
            return self.pinned_rows
        # The first turn's suffix starts with the system prompt.  Find where it
        # ends by comparing it with the system prompt on its own.
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        try:
            alone = self.processor.apply_chat_template(
                [{"role": "system", "content": self.system_prompt}],
                tokenize=False, add_generation_prompt=False,
            )
            prefix_ids = tokenizer.encode(alone, add_special_tokens=False)
        except Exception:
            prefix_ids = []
        pinned = 0
        for a, b in zip(prefix_ids, suffix_ids):
            if a != b:
                break
            pinned += 1
        self.pinned_rows = pinned
        self.system_ids = list(suffix_ids[:pinned])
        if self.controller is not None:
            self.controller.pinned_rows = pinned
        return pinned

    def _make_room(self, incoming_tokens, stats, pending_message=None):
        """Apply the window policy before a turn is prefilled."""
        policy = self.window_policy
        if policy == WINDOW_NONE:
            if len(self.cached_ids) >= self.max_context:
                self.reset()
                stats.reset = True
            return
        if policy == WINDOW_REBUILD:
            if self.live_rows + incoming_tokens <= self.max_context:
                return
            self._rebuild_window(stats, pending_message)
            return
        # slide: only the hard limit is enforced here; the window itself is
        # trimmed to window_turns turns after the turn.
        if self.live_rows + incoming_tokens <= self.max_context:
            return
        evicted = self._slide_window(incoming_tokens, self.window_turns)
        stats.window_action = "slide"
        stats.evicted_rows = evicted

    def _live_turns(self):
        """How many turns still have rows in the cache.

        The system prompt is pinned: once the first turn's own rows have been
        evicted, what is left of that record is the pinned prefix, not a
        turn.  Counting it would shrink the window by one.
        """
        return sum(1 for r in self.turn_records if r.rows > r.pinned)

    def _slide_window(self, incoming_tokens, keep_turns):
        """Drop the oldest turns' rows, keeping the recurrent state.

        This is the CUDA server's sliding behaviour: the recurrent state keeps
        its compressed summary of the evicted frames.  The client drops one
        frame every turn, so the server evicts one turn every turn too -- that
        keeps the recurrent state and the attention window describing roughly
        the same history.  Evicting only when the cache is full would let the
        recurrent state run ahead of the window, and the model starts to
        contradict itself.
        """
        budget = self.max_context - incoming_tokens
        evicted = 0
        for record in self.turn_records:
            if (self._live_turns() <= keep_turns
                    and self.controller.live_rows <= budget):
                break
            # The system prompt stays; everything else may go.
            drop = record.rows - record.pinned
            if drop <= 0:
                continue
            first = record.start + record.pinned
            evicted += self.controller.evict(first, drop)
            record.rows -= drop        # only the pinned prefix is left
            record.image = None        # the frame is out of the window
        return evicted

    def _trim_window(self):
        """Keep the window at window_turns turns (the sliding policy)."""
        if self.window_policy != WINDOW_SLIDE:
            return 0
        return self._slide_window(0, self.window_turns)

    def _rebuild_window(self, stats, pending_message=None):
        """Throw the cache away and prefill the retained turns again.

        The recurrent state goes back to the start of the conversation, so the
        model state is exactly what it would have been if the dropped turns had
        never happened.  The retained turns are prefilled again, images
        included, which is what makes the result exact rather than approximate.
        """
        keep = max(1, self.window_turns)
        retained = self.turn_records[-keep:]
        dropped = self.turn_records[:-keep] if keep < len(self.turn_records) else []

        system_ids = list(self.system_ids)

        # Start over.
        self.cache = make_window_cache(self.model)
        self.controller = WindowController(self.cache, pinned_rows=len(system_ids))
        self.cached_ids = []
        self.all_ids = []
        self.all_grids = []
        self.positions = None
        self.rope.reset()
        self.rendered = ""
        self.messages = [{"role": "system", "content": self.system_prompt}]

        t0 = time.perf_counter()
        if system_ids:
            self._prefill_ids(system_ids, None, [])
        offset = len(system_ids)
        for record in retained:
            ids = list(record.suffix_ids) + list(record.generated)
            self._prefill_ids(ids, record.image, record.grids, record.suffix)
            self.cached_ids.extend(ids)
            self.all_ids.extend(ids)
            # The absolute row indices restart with the rebuilt cache.
            record.start = offset
            record.pinned = 0
            offset += len(ids)
            self.messages.append(record.user_message)
            self.messages.append({"role": "assistant", "content": self._decode(record.generated)})
        self.turn_records = retained
        # The rendered text has to match what the cache holds, or the next
        # turn's suffix would include the dropped turns again.
        self.rendered = self.processor.apply_chat_template(
            self.messages, tokenize=False, add_generation_prompt=True
        )
        if pending_message is not None:
            self.messages.append(pending_message)
        stats.window_action = "rebuild"
        stats.evicted_rows = sum(r.rows for r in dropped)
        stats.rebuild_s = time.perf_counter() - t0

    def _prefill_ids(self, ids, image, grids, suffix=None):
        """Prefill a list of token ids, with an optional frame."""
        extra = {}
        pixel_values = None
        if image is not None:
            inputs = prepare_inputs(
                self.processor,
                images=[image],
                prompts=suffix if suffix is not None else "",
                image_token_index=self.image_token_index,
                add_special_tokens=False,
                return_tensors="mlx",
            )
            pixel_values = inputs.get("pixel_values")
            grid = inputs.get("image_grid_thw")
            extra = {k: v for k, v in inputs.items()
                     if k not in ("input_ids", "pixel_values", "attention_mask")}
            if grid is not None:
                grids = [list(row) for row in grid.tolist()]
        chunk, _ = self.rope.extend(list(ids), grids or [])
        self.positions = (
            chunk if self.positions is None
            else mx.concatenate([self.positions, chunk], axis=2)
        )
        out = self.model.language_model(
            mx.array([list(ids)], dtype=mx.int32),
            cache=self.cache,
            position_ids=self.positions,
            rope_deltas=mx.array([[self.rope.cursor - self.rope.total]], dtype=mx.int32),
            pixel_values=pixel_values,
            **extra,
        )
        mx.eval(out.logits)

    # ── helpers ─────────────────────────────────────────────────────────────
    def _decode(self, token_ids):
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        try:
            return tokenizer.decode(token_ids)
        except Exception:
            return "".join(chr(int(t)) for t in token_ids)

    def memory_report(self):
        """What the cache is holding right now."""
        return {
            "live_rows": self.live_rows,
            "offset": self.controller.offset if self.controller else 0,
            "recurrent_mib": round(recurrent_state_bytes(self.cache) / 2**20, 1),
            "kv_mib": round(sum(
                e.nbytes for e in self.cache if isinstance(e, SlidingKVCache)
            ) / 2**20, 1),
        }


def load_session(model_path, system_prompt, **kwargs):
    """Load the int4 model and return a ready session."""
    from mlx_vlm.utils import load_processor

    from tools.mlx_load_int4 import load_int4_model

    model, config = load_int4_model(model_path, verbose=False)
    processor = load_processor(Path(model_path))
    return MLXSession(model=model, processor=processor, config=config,
                      system_prompt=system_prompt, **kwargs)
