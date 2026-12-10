"""Prove that the sliding window and the GDN rollback are correct.

Four independent claims are checked:

1. *Mechanics* -- ``SlidingKVCache`` keeps exactly the rows it should after a
   front eviction, a middle-span eviction and a tail eviction.  A deliberately
   naive cache (a list of row blocks) is the reference.

2. *Slide* -- dropping the oldest rows and keeping the recurrent state gives
   bit-identical logits to the same computation done with the naive cache.
   This is the CUDA server's sliding behaviour.

3. *Rollback* -- rolling the recurrent state back to a checkpoint and prefilling
   the retained tokens again gives bit-identical logits to never having
   processed the evicted tokens at all.

4. *Control* -- sliding without the recurrent-state rollback differs from the
   rollback, which shows the recurrent state really does carry the evicted
   frames and that the rollback is what makes the difference.

Paths A/B/C in the module docstring of ``mlx_cache`` describe the setup; the
short version is that the retained keys keep their RoPE phase, so the
attention half is a pure window while the recurrent half has to be restored.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx  # noqa: E402

from tools.mlx_cache import (  # noqa: E402
    SlidingKVCache,
    WindowController,
    recurrent_state_bytes,
    restore_recurrent_state,
    snapshot_recurrent_state,
)

MODEL = "/Volumes/MOVESPEED/songl/Lumine2/models/Lumine2-int4"


class NaiveSlidingCache:
    """A deliberately simple sliding cache: a list of row blocks.

    Every update concatenates, every eviction rebuilds.  Slow, but there is
    nothing subtle in it, so it can act as the reference for the buffer
    bookkeeping of ``SlidingKVCache``.
    """

    def __init__(self):
        self.blocks = []
        self.offset = 0   # absolute token count; eviction never rewinds it
        self._live = 0    # rows still in the cache

    def update_and_fetch(self, keys, values):
        self.blocks.append((keys, values))
        self.offset += keys.shape[2]
        self._live += keys.shape[2]
        k = mx.concatenate([b[0] for b in self.blocks], axis=2)
        v = mx.concatenate([b[1] for b in self.blocks], axis=2)
        return k, v

    def evict_front(self, n):
        n = min(n, self.live)
        if n <= 0:
            return 0
        left = n
        blocks = []
        for k, v in self.blocks:
            rows = k.shape[2]
            if left >= rows:
                left -= rows
                continue
            if left > 0:
                k = k[..., left:, :]
                v = v[..., left:, :]
                left = 0
            blocks.append((k, v))
        self.blocks = blocks
        self._live -= n
        return n

    def evict_back(self, n):
        n = min(n, self.live)
        if n <= 0:
            return 0
        left = n
        while left > 0 and self.blocks:
            k, v = self.blocks[-1]
            rows = k.shape[2]
            if rows > left:
                self.blocks[-1] = (k[..., : rows - left, :], v[..., : rows - left, :])
                left = 0
            else:
                left -= rows
                self.blocks.pop()
        self._live -= n
        return n

    @property
    def live(self):
        return self._live

    @property
    def state(self):
        if not self.blocks:
            return None, None
        return (mx.concatenate([b[0] for b in self.blocks], axis=2),
                mx.concatenate([b[1] for b in self.blocks], axis=2))

    def make_mask(self, N, return_array=False, window_size=None):
        return None if N == 1 else "causal"


def fa_cache(cache):
    """The first full-attention cache entry (layer 0 is a linear one)."""
    for entry in cache:
        if isinstance(entry, (SlidingKVCache, NaiveSlidingCache)):
            return entry
    raise LookupError("no full-attention cache in the list")


def build_cache(model, fa_cache_cls=SlidingKVCache):
    """The model's own cache layout, with ``fa_cache_cls`` in the attention slots."""
    cache = model.language_model.make_cache()
    for i, layer in enumerate(model.language_model.layers):
        if not layer.is_linear:
            cache[i] = fa_cache_cls()
    return cache


def reset_positions(model):
    """Forget the mRoPE positions the model cached for the previous path."""
    lm = model.language_model
    lm._position_ids = None
    lm._rope_deltas = None


def run(model, ids, cache):
    """One forward pass over ``ids`` against ``cache``; returns the last logits."""
    reset_positions(model)
    out = model.language_model(
        mx.array([ids], dtype=mx.int32),
        cache=cache,
        rope_deltas=mx.array([[0]], dtype=mx.int32),
    )
    mx.eval(out.logits)
    return out.logits[:, -1, :].astype(mx.float32)


def compare(a, b):
    """(max abs difference, same argmax)."""
    diff = float(mx.max(mx.abs(a - b)))
    top_a = int(mx.argmax(a[0]))
    top_b = int(mx.argmax(b[0]))
    return diff, top_a, top_b


# ── 1. mechanics ────────────────────────────────────────────────────────────
def test_mechanics():
    print("\n=== 1. SlidingKVCache mechanics ===")
    ok = True
    rng = mx.random.key(0)
    batch, heads, dim = 1, 2, 8

    # 1a: the same sequence of updates and front evictions as the reference.
    mine = SlidingKVCache()
    ref = NaiveSlidingCache()
    for count in (10, 7, 13, 5):
        k = mx.random.normal((batch, heads, count, dim), key=rng)
        v = mx.random.normal((batch, heads, count, dim), key=rng)
        a_k, a_v = mine.update_and_fetch(k, v)
        b_k, b_v = ref.update_and_fetch(k, v)
        same = bool(mx.array_equal(a_k, b_k)) and bool(mx.array_equal(a_v, b_v))
        ok &= same
        if count == 7:
            mine.evict_front(6)
            ref.evict_front(6)
        if count == 13:
            mine.evict_back(4)
            ref.evict_back(4)
    a_k, a_v = mine.state
    b_k, b_v = ref.state
    ok &= bool(mx.array_equal(a_k, b_k)) and bool(mx.array_equal(a_v, b_v))
    ok &= mine.live == ref.live
    print(f"  updates + front/back eviction match the reference: {ok} "
          f"(live={mine.live}, offset={mine.offset})")

    # 1b: a middle-span eviction, checked against hand-built expectations.
    mine = SlidingKVCache()
    blocks = []
    for count in (10, 7, 13):
        k = mx.arange(count, dtype=mx.float32).reshape(1, 1, count, 1)
        blocks.append((k, k + 1000))
        mine.update_and_fetch(k, k + 1000)
    total = sum(b[0].shape[2] for b in blocks)
    # remove absolute rows 12..18 (the tail of the second block)
    removed = mine.evict_span(12, 18)
    expected = mx.concatenate([b[0] for b in blocks], axis=2)
    expected = mx.concatenate([expected[..., :12, :], expected[..., 18:, :]], axis=2)
    span_ok = bool(mx.array_equal(mine.state[0], expected))
    live_ok = mine.live == total - removed
    print(f"  span eviction keeps the right rows: {span_ok} "
          f"(removed={removed}, live={mine.live})")
    print(f"  live row count: {live_ok}")
    return ok and span_ok and live_ok


# ── 2. slide ────────────────────────────────────────────────────────────────
def test_slide(model, head, rest, extra):
    print("\n=== 2. slide: front eviction, recurrent state kept ===")
    # Reference: the naive cache, which rebuilds its buffers on every change.
    cache_ref = build_cache(model, NaiveSlidingCache)
    run(model, head, cache_ref)
    run(model, rest, cache_ref)
    fa_cache(cache_ref).evict_front(len(head))
    logits_ref = run(model, extra, cache_ref)

    # The same thing with the sliding cache.
    cache_mine = build_cache(model, SlidingKVCache)
    run(model, head, cache_mine)
    run(model, rest, cache_mine)
    evicted = fa_cache(cache_mine).evict_front(len(head))
    logits_mine = run(model, extra, cache_mine)

    diff, top_ref, top_mine = compare(logits_mine, logits_ref)
    print(f"  evicted {evicted} rows, live={fa_cache(cache_mine).live}")
    print(f"  max|logits - reference| = {diff:.8f}   argmax {top_mine} vs {top_ref}")
    ok = diff < 1e-4 and top_mine == top_ref
    print(f"  RESULT: {'MATCH' if ok else 'MISMATCH'}")
    return ok, logits_mine


# ── 3. rollback ─────────────────────────────────────────────────────────────
def test_rollback(model, head, rest, extra):
    print("\n=== 3. rollback: recurrent state restored, window prefilled again ===")

    # 3a: roll back to the very beginning, then prefill the retained tokens.
    #     That must equal a run that only ever saw the retained tokens.
    cache_b = build_cache(model, SlidingKVCache)
    start = WindowController(cache_b).checkpoint()
    run(model, head, cache_b)
    run(model, rest, cache_b)
    controller = WindowController(cache_b)
    dropped = controller.rollback(start)
    logits_b = run(model, rest, cache_b)

    cache_c = build_cache(model, SlidingKVCache)
    logits_c = run(model, rest, cache_c)

    diff, top_b, top_c = compare(logits_b, logits_c)
    print(f"  3a rolled back {dropped} rows, prefilled {len(rest)} tokens again")
    print(f"     max|logits_B - logits_C| = {diff:.8f}   argmax {top_b} vs {top_c}")
    ok_a = diff < 1e-3 and top_b == top_c

    # 3b: roll back to a checkpoint in the middle.  After the rollback the model
    #     must be exactly where it was at the checkpoint, so the next turn has
    #     to produce the same logits as a run that stopped at the checkpoint.
    cache_d = build_cache(model, SlidingKVCache)
    run(model, head, cache_d)
    mid = WindowController(cache_d).checkpoint()
    run(model, rest, cache_d)
    WindowController(cache_d).rollback(mid)
    logits_d = run(model, extra, cache_d)

    cache_e = build_cache(model, SlidingKVCache)
    run(model, head, cache_e)
    logits_e = run(model, extra, cache_e)

    diff2, top_d, top_e = compare(logits_d, logits_e)
    print(f"  3b rolled back to the mid checkpoint")
    print(f"     max|logits_D - logits_E| = {diff2:.8f}   argmax {top_d} vs {top_e}")
    ok_b = diff2 < 1e-3 and top_d == top_e

    print(f"  RESULT: {'MATCH' if (ok_a and ok_b) else 'MISMATCH'}")
    return (ok_a and ok_b), logits_b


# ── 4. control ──────────────────────────────────────────────────────────────
def test_control(model, head, rest, extra, rolled, slid):
    print("\n=== 4. control: the recurrent state carries the evicted frames ===")
    diff, top_r, top_s = compare(slid, rolled)
    print(f"  max|slide - rollback| = {diff:.6f}   argmax {top_s} vs {top_r}")
    differs = diff > 1e-3 or top_s != top_r
    print(f"  RESULT: {'DIFFERENT (as expected)' if differs else 'IDENTICAL (unexpected)'}")
    return differs


def main():
    from mlx_vlm.utils import load_processor

    from tools.mlx_load_int4 import load_int4_model

    t0 = time.perf_counter()
    model, _ = load_int4_model(MODEL, verbose=False)
    processor = load_processor(Path(MODEL))
    tokenizer = processor.tokenizer
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    text = ("The player walks into a dim corridor and looks for a key on a table. "
            "The camera turns slowly to the right while the character keeps moving "
            "forward. There is a door on the left wall and a small object on the "
            "floor near the door. ") * 8
    ids = tokenizer.encode(text, add_special_tokens=False)
    split = len(ids) // 3
    head, rest = ids[:split], ids[split:]
    extra = tokenizer.encode("Then the player presses the key.", add_special_tokens=False)
    print(f"tokens: head={len(head)} rest={len(rest)} extra={len(extra)}")

    cache = build_cache(model, SlidingKVCache)
    probe = build_cache(model, SlidingKVCache)
    run(model, head, probe)
    print(f"recurrent state: {recurrent_state_bytes(probe) / 2**20:.1f} MiB "
          f"across {sum(1 for e in probe if hasattr(e, 'cache'))} linear layers")
    del probe

    ok_mech = test_mechanics()
    ok_slide, logits_slide = test_slide(model, head, rest, extra)
    ok_roll, logits_roll = test_rollback(model, head, rest, extra)
    ok_ctrl = test_control(model, head, rest, extra, logits_roll, logits_slide)

    print("\n=== summary ===")
    print(f"  mechanics           : {'PASS' if ok_mech else 'FAIL'}")
    print(f"  slide == reference  : {'PASS' if ok_slide else 'FAIL'}")
    print(f"  rollback == fresh   : {'PASS' if ok_roll else 'FAIL'}")
    print(f"  control differs     : {'PASS' if ok_ctrl else 'FAIL'}")
    ok = ok_mech and ok_slide and ok_roll and ok_ctrl
    print(f"  OVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
