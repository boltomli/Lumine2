"""Caches that let a Qwen3.5 session slide its window.

Qwen3.5 is a hybrid model, so a sliding window has two halves:

* the 8 full-attention layers keep a KV cache, whose oldest rows can simply be
  dropped -- RoPE is relative, so a retained key keeps the phase it was
  computed with and the new queries keep their distance to it;
* the 24 linear-attention (GDN) layers keep a *recurrent* state of fixed size.
  A recurrent state cannot be rewound by dropping rows, it can only be
  restored from a snapshot taken earlier.

Two window policies follow from that, and the CUDA server has both:

``slide``
    Drop the oldest rows and keep the recurrent state, which then holds a
    compressed summary of the evicted frames.  This is what
    ``sash.engine.evict_turn_span`` does ("GDN recurrent/conv state is
    preserved, as in sliding"), and it costs nothing.

``rebuild``
    Roll the recurrent state back to a snapshot and prefill the retained
    window again, so the model state is *exactly* what it would have been if
    the evicted turns had never happened.  This is the CUDA server's
    reasoning-compaction pattern (``snapshot_reasoning_state`` /
    ``restore_reasoning_state`` followed by a re-prefill).

``SlidingKVCache`` keeps ``offset`` counting *absolute* tokens.  That matters:
the retained rows keep the phase they were computed with, and the new queries
continue at the absolute count, so every retained key keeps its true distance
to the new queries.  Decrementing the offset instead would silently shift every
retained key's phase by the evicted amount.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache, _BaseCache

__all__ = [
    "SlidingKVCache",
    "WindowController",
    "WindowCheckpoint",
    "make_window_cache",
    "snapshot_recurrent_state",
    "restore_recurrent_state",
    "recurrent_state_bytes",
    "is_recurrent",
]


class SlidingKVCache(_BaseCache):
    """A full-attention KV cache whose oldest rows can be evicted.

    ``offset`` counts the absolute tokens ever written, ``base`` is the
    absolute index of buffer row 0 and ``head`` the buffer index of the first
    live row.  The live rows are ``buffer[head : head + live]`` and
    ``live == offset - base - head``.

    The absolute index of a buffer row is only contiguous while nothing has
    been removed from the middle; ``evict_span`` shifts the surviving rows
    left and leaves their absolute indices alone, which is what keeps their
    RoPE phase -- and therefore their distance to the new queries -- correct.
    """

    step = 256

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0      # absolute tokens written
        self.base = 0        # absolute index of buffer row 0
        self.head = 0        # buffer index of the first live row

    # ── geometry ────────────────────────────────────────────────────────────
    @property
    def live(self) -> int:
        """Number of rows still in the cache."""
        return self.offset - self.base - self.head

    def size(self) -> int:
        return self.live

    def empty(self) -> bool:
        return self.keys is None or self.live == 0

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes

    # ── the cache protocol ──────────────────────────────────────────────────
    def update_and_fetch(self, keys, values):
        n = keys.shape[2]
        start = self.offset - self.base
        if self.keys is None or (start + n) > self.keys.shape[2]:
            self._grow(start + n, keys.shape, values.shape, keys.dtype, values.dtype)
        self.keys[..., start : start + n, :] = keys
        self.values[..., start : start + n, :] = values
        self.offset += n
        end = start + n
        return self.keys[..., self.head:end, :], self.values[..., self.head:end, :]

    def _grow(self, needed, k_shape, v_shape, k_dtype, v_dtype):
        live = self.live
        capacity = max(needed, live + self.step)
        capacity = ((capacity + self.step - 1) // self.step) * self.step
        new_k = mx.zeros((k_shape[0], k_shape[1], capacity, k_shape[3]), k_dtype)
        new_v = mx.zeros((v_shape[0], v_shape[1], capacity, v_shape[3]), v_dtype)
        if self.keys is not None and live > 0:
            new_k[..., :live, :] = self.keys[..., self.head : self.head + live, :]
            new_v[..., :live, :] = self.values[..., self.head : self.head + live, :]
        self.keys, self.values = new_k, new_v
        self.base += self.head
        self.head = 0

    # ── eviction ────────────────────────────────────────────────────────────
    def evict_front(self, n: int) -> int:
        """Drop the oldest ``n`` rows.  Returns how many were dropped."""
        n = min(n, self.live)
        if n <= 0:
            return 0
        self.head += n
        # Reclaim the dead prefix.  Slicing is a view, so this costs nothing.
        if self.head >= self.step:
            self.keys = self.keys[..., self.head :, :]
            self.values = self.values[..., self.head :, :]
            self.base += self.head
            self.head = 0
        return n

    def evict_back(self, n: int) -> int:
        """Drop the newest ``n`` rows (used to roll back to a checkpoint)."""
        n = min(n, self.live)
        if n <= 0:
            return 0
        self.offset -= n
        return n

    def evict_span(self, first: int, last: int) -> int:
        """Drop the rows with absolute indices in ``[first, last)``.

        The rows after the removed span move left; their absolute indices -- and
        therefore their RoPE phase -- stay the same, so the distance between a
        retained key and a later query is unchanged.
        """
        first_abs = self.base + self.head
        first = max(int(first), first_abs)
        last = min(int(last), self.offset)
        if last <= first:
            return 0
        count = last - first
        live = self.live
        buf_start = self.head + (first - first_abs)
        buf_end = self.head + live
        tail_k = mx.contiguous(self.keys[..., buf_start + count : buf_end, :])
        tail_v = mx.contiguous(self.values[..., buf_start + count : buf_end, :])
        self.keys[..., buf_start : buf_end - count, :] = tail_k
        self.values[..., buf_start : buf_end - count, :] = tail_v
        self.offset -= count
        return count

    def trim(self, n: int) -> int:
        """mlx-vlm's trim() drops rows from the end; keep that meaning."""
        return self.evict_back(n)

    def is_trimmable(self) -> bool:
        return True

    def is_speculating(self) -> bool:
        return False

    def history_capacity(self):
        return 0

    def make_mask(self, N, return_array=False, window_size=None):
        """Same contract as mlx-vlm's KVCache: a causal mask over the cache."""
        if N == 1:
            return None
        return "causal"

    @property
    def state(self):
        if self.keys is None:
            return None, None
        live = self.live
        return (self.keys[..., self.head : self.head + live, :],
                self.values[..., self.head : self.head + live, :])

    @state.setter
    def state(self, v):
        self.keys, self.values = v
        self.offset = 0 if self.keys is None else self.keys.shape[2]
        self.base = 0
        self.head = 0

    def __repr__(self):
        return (f"SlidingKVCache(live={self.live}, offset={self.offset}, "
                f"head={self.head}, base={self.base})")


# ── GDN (linear attention) state ─────────────────────────────────────────────
def is_recurrent(entry) -> bool:
    """True for a linear-attention layer's cache entry."""
    return isinstance(entry, ArraysCache)


def _entry_metadata(entry):
    """The bits of an ArraysCache that are not the recurrent state itself."""
    return (
        getattr(entry, "_lengths", None),
        getattr(entry, "_lengths_advance", 0),
        getattr(entry, "_left_padding", None),
        getattr(entry, "_left_padding_advance", 0),
    )


def snapshot_recurrent_state(cache):
    """Capture every linear-attention layer's recurrent state.

    The states are immutable MLX arrays, so the snapshot only holds
    references -- no copy is made, but the old arrays stay alive until the
    snapshot is dropped.
    """
    out = []
    for index, entry in enumerate(cache):
        if is_recurrent(entry):
            out.append((index, list(entry.cache), _entry_metadata(entry)))
    return out


def restore_recurrent_state(cache, snapshot) -> int:
    """Put the recurrent states back, exactly as they were at the snapshot."""
    for index, states, metadata in snapshot:
        entry = cache[index]
        entry.cache = list(states)
        lengths, lengths_advance, left_padding, left_padding_advance = metadata
        entry._lengths = lengths
        entry._lengths_advance = lengths_advance
        entry._left_padding = left_padding
        entry._left_padding_advance = left_padding_advance
    return len(snapshot)


def recurrent_state_bytes(cache) -> int:
    """How much memory the recurrent states occupy."""
    total = 0
    for entry in cache:
        if is_recurrent(entry):
            for state in entry.cache:
                if isinstance(state, mx.array):
                    total += state.nbytes
    return total


# ── the window ───────────────────────────────────────────────────────────────
def make_window_cache(model) -> list:
    """The model's own cache layout, with sliding caches in the attention slots."""
    cache = model.language_model.make_cache()
    for i, layer in enumerate(model.language_model.layers):
        if not layer.is_linear:
            cache[i] = SlidingKVCache()
    return cache


@dataclass
class WindowCheckpoint:
    """A point the window can be rolled back to."""

    offset: int                       # absolute token count at the checkpoint
    live_rows: int                    # live KV rows at the checkpoint
    states: list = field(default_factory=list)   # the GDN snapshot


class WindowController:
    """Owns a cache list and the bookkeeping a sliding window needs.

    ``pinned_rows`` is the number of leading rows that are never evicted --
    the system prompt, which the CUDA server also preserves
    (``evict_oldest_turn`` starts at ``system_prefix_len``).
    """

    def __init__(self, cache, pinned_rows: int = 0):
        self.cache = cache
        self.pinned_rows = int(pinned_rows)

    # ── geometry ────────────────────────────────────────────────────────────
    @property
    def offset(self) -> int:
        """Absolute token count in the cache."""
        for entry in self.cache:
            if isinstance(entry, SlidingKVCache):
                return entry.offset
        return 0

    @property
    def live_rows(self) -> int:
        for entry in self.cache:
            if isinstance(entry, SlidingKVCache):
                return entry.live
        return 0

    def recurrent_bytes(self) -> int:
        return recurrent_state_bytes(self.cache)

    # ── sliding ─────────────────────────────────────────────────────────────
    def slide(self, count: int) -> int:
        """Evict ``count`` rows right after the pinned prefix, keeping the GDN state.

        This is the CUDA server's sliding behaviour: the recurrent state keeps
        its compressed summary of the evicted frames.
        """
        return self.evict(self.pinned_rows, count)

    def evict(self, first: int, count: int) -> int:
        """Evict ``count`` rows starting at the absolute index ``first``.

        The pinned prefix is never evicted.  The rows after the removed span
        move left in the buffer but keep their absolute indices, so their RoPE
        phase -- and their distance to the new queries -- stays correct.
        """
        evicted = 0
        for entry in self.cache:
            if isinstance(entry, SlidingKVCache):
                start = max(int(first), entry.base + entry.head + self.pinned_rows)
                evicted = max(evicted, entry.evict_span(start, start + count))
        return evicted

    # ── checkpoints ─────────────────────────────────────────────────────────
    def checkpoint(self) -> WindowCheckpoint:
        """Snapshot the GDN state together with the cache's position."""
        return WindowCheckpoint(
            offset=self.offset,
            live_rows=self.live_rows,
            states=snapshot_recurrent_state(self.cache),
        )

    def rollback(self, checkpoint: WindowCheckpoint) -> int:
        """Roll the cache back to a checkpoint.

        The KV rows after the checkpoint are dropped and the recurrent states
        are restored, so the model state is the one it had at the checkpoint.
        The tokens after it have to be prefilled again to be meaningful.
        """
        dropped = 0
        for entry in self.cache:
            if isinstance(entry, SlidingKVCache):
                dropped = max(dropped, entry.evict_back(entry.live - checkpoint.live_rows))
        restore_recurrent_state(self.cache, checkpoint.states)
        return dropped
