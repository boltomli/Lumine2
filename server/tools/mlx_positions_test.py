"""Check that the session's mRoPE positions are the model's own positions.

The session computes the positions incrementally, because mlx-vlm's
``get_rope_index`` walks the whole token sequence in Python and is far too
slow for a long session.  Four things have to line up:

A. the incremental tracker must produce the same positions as
   ``get_rope_index`` -- including the grid-derived positions of a frame;
B. the decode step's position must be the one the model would have computed
   for itself (``cache_offset + rope_delta``).  The decode steps used to get a
   slice that was empty, which left them without a usable rotary phase;
C. a session that recomputes the positions over the whole conversation every
   turn must produce the very same replies as the incremental one;
D. the positions accumulated over several turns must still match
   ``get_rope_index`` over the whole conversation.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx  # noqa: E402

from tools.mlx_session import MLXSession, RopeTracker  # noqa: E402

MODEL = "/Volumes/MOVESPEED/songl/Lumine2/models/Lumine2-int4"
HERE = Path(__file__).resolve().parent
IMAGE = HERE.parent / "tests" / "test_data" / "screenshots" / "room.png"
PROMPT = HERE.parent / "sash" / "assets" / "default_prompt.txt"
TURN_TEXT = "给出下一步操作。"


class RecomputeSession(MLXSession):
    """The old way: recompute the positions over the whole conversation."""

    def _positions_for(self, suffix_ids, grids, lookahead):
        ids = list(self.all_ids) + list(suffix_ids)
        all_grids = list(self.all_grids) + list(grids)
        pos, delta = self.model.language_model.get_rope_index(
            mx.array([ids], dtype=mx.int32),
            mx.array(all_grids, dtype=mx.int32) if all_grids else None,
            None,
            mx.ones((1, len(ids)), dtype=mx.int32),
        )
        self.positions = pos
        cursor = int(pos.max()) + 1
        tail = mx.broadcast_to(
            (cursor + mx.arange(lookahead, dtype=mx.int32)).reshape(1, -1),
            (3, 1, lookahead),
        )
        return mx.concatenate([pos, tail], axis=2), delta


def main():
    from PIL import Image
    from mlx_vlm.utils import load_processor, prepare_inputs

    from tools.mlx_load_int4 import load_int4_model
    from tools.mlx_session import load_session

    model, _ = load_int4_model(MODEL, verbose=False)
    processor = load_processor(Path(MODEL))
    config = model.config
    merge = config.vision_config.spatial_merge_size

    image = Image.open(IMAGE).convert("RGB").resize((640, 360), Image.BICUBIC)
    image.save("/tmp/mlx_positions.jpg", quality=95)

    system = PROMPT.read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": TURN_TEXT},
        ]},
    ]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = prepare_inputs(
        processor,
        images=["/tmp/mlx_positions.jpg"],
        prompts=rendered,
        image_token_index=config.image_token_id,
        add_special_tokens=False,
        return_tensors="mlx",
    )
    ids = [int(t) for t in inputs["input_ids"].reshape(-1)]
    grid = [list(r) for r in inputs["image_grid_thw"].tolist()]
    print(f"prompt: {len(ids)} tokens, grid {grid}")

    # ── A. the incremental tracker against get_rope_index ───────────────────
    tracker = RopeTracker(config.image_token_id, merge)
    positions, delta = tracker.extend(ids, grid)
    mx.eval(positions)
    ref_positions, ref_delta = model.language_model.get_rope_index(
        mx.array([ids], dtype=mx.int32),
        mx.array(grid, dtype=mx.int32),
        None,
        mx.ones((1, len(ids)), dtype=mx.int32),
    )
    diff_a = float(mx.max(mx.abs(positions.astype(mx.int32) - ref_positions.astype(mx.int32))))
    print(f"\n=== A. incremental positions vs get_rope_index ===")
    print(f"  max diff {diff_a}   delta {delta.tolist()} vs {ref_delta.tolist()}")
    ok_a = diff_a == 0.0

    # ── B. the decode step's position against the model's own formula ──────
    print(f"\n=== B. the decode step's rotary phase ===")
    # The model, when it is given no positions, computes the decode position
    # as cache_offset + rope_delta.  The session's lookahead has to land on
    # exactly that value.
    model_position = len(ids) + int(ref_delta[0, 0])
    session_position = int(positions[0, 0, -1]) + 1
    print(f"  model:   cache_offset {len(ids)} + delta {int(ref_delta[0, 0])}"
          f" = {model_position}")
    print(f"  session: next position {session_position}")
    ok_b = model_position == session_position
    print(f"  same: {ok_b}")

    # ── C. the session against a session that recomputes the positions ─────
    print(f"\n=== C. the incremental positions against a full recomputation ===")
    incremental = load_session(MODEL, system, max_tokens=16)
    recomputed = RecomputeSession(
        model=incremental.model,
        processor=incremental.processor,
        config=incremental.config,
        system_prompt=system,
        max_tokens=16,
    )
    same = True
    for turn in range(3):
        reply_a, _ = incremental.turn(image_path="/tmp/mlx_positions.jpg", text=TURN_TEXT)
        reply_b, _ = recomputed.turn(image_path="/tmp/mlx_positions.jpg", text=TURN_TEXT)
        equal = reply_a.strip() == reply_b.strip()
        same &= equal
        print(f"  turn {turn + 1}: {'same' if equal else 'DIFFERENT'}  "
              f"{reply_a.strip()[:70]!r}")
        if not equal:
            print(f"           recomputed: {reply_b.strip()[:70]!r}")
    ok_c = same
    print(f"  same replies: {ok_c}")

    # ── D. the accumulated positions after a few turns ──────────────────────
    print(f"\n=== D. the accumulated positions after a few turns ===")
    ref_positions, ref_delta = model.language_model.get_rope_index(
        mx.array([incremental.all_ids], dtype=mx.int32),
        mx.array(incremental.all_grids, dtype=mx.int32),
        None,
        mx.ones((1, len(incremental.all_ids)), dtype=mx.int32),
    )
    diff_d = float(mx.max(mx.abs(
        incremental.positions.astype(mx.int32) - ref_positions.astype(mx.int32)
    )))
    print(f"  conversation: {len(incremental.all_ids)} tokens, "
          f"{len(incremental.all_grids)} frames")
    print(f"  max diff {diff_d}")
    ok_d = diff_d == 0.0

    print(f"\n=== summary ===")
    print(f"  A incremental positions : {'PASS' if ok_a else 'FAIL'}")
    print(f"  B decode rotary phase   : {'PASS' if ok_b else 'FAIL'}")
    print(f"  C same replies          : {'PASS' if ok_c else 'FAIL'}")
    print(f"  D accumulated positions : {'PASS' if ok_d else 'FAIL'}")
    ok = ok_a and ok_b and ok_c and ok_d
    print(f"  OVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
