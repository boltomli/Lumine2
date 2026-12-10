"""The anti-stall guard: a frozen screen plus an idle model must not hang."""
from __future__ import annotations

import io
import threading
import time
import types
import unittest

import numpy as np

from lumine2_client.env.action_continuity import ContinuitySettings
from lumine2_client.run import run_loop
from lumine2_client.stall_guard import (StallGuard, frame_delta, frame_signature,
                                        is_no_op)


EMPTY = [((0, 0, 0), [])] * 6
MOVE = [((3, 0, 0), [])] * 6
CLICK = [((0, 0, 0), ["LMB"])] * 6


class FrozenGame:
    """A game whose screen never changes."""

    def __init__(self, frame=None):
        self.stop_event = threading.Event()
        self.active_keys = set()
        self.action_duration = 1 / 30
        self.frame = np.zeros((360, 640, 3), dtype=np.uint8) if frame is None else frame
        self.observations = 0

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt

    def _check_realtime_input(self):
        self._check_stop()

    def _wait(self, seconds):
        if seconds > 0:
            time.sleep(seconds)

    def _release_keys(self, keys):
        self.active_keys -= set(keys)

    def _execute_no_op_action(self):
        self.active_keys.clear()

    def reset(self):
        self.active_keys.clear()

    def continuity_focus(self):
        return None

    def continuity_observation(self, visual_feedback):
        return None

    def observe(self):
        self.observations += 1
        return self.frame.copy(), {"frame_id": self.observations,
                                   "observation_age_ms": 0.0,
                                   "observation_captured_at_unix": time.time()}

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
        for slice_action in action:
            if on_slice is not None:
                on_slice(slice_action)
        if on_batch_complete is not None:
            on_batch_complete()
        if keep_inputs is not None and not keep_inputs():
            self._execute_no_op_action()


class RecordingModel:
    """A model that always answers with the same action batch."""

    def __init__(self, reply="<|action_start|>0 0 0<|action_sep|><|action_sep|>"
                             "<|action_sep|><|action_sep|><|action_sep|>"
                             "<|action_sep|><|action_end|>"):
        self.reply = reply
        self.requests = []
        self.reset_count = 0
        self.context_resets = 0

    def reset(self):
        self.reset_count += 1

    def reset_context(self):
        self.context_resets += 1

    def complete(self, messages, model=None, *, observation_index=None):
        self.requests.append(messages)
        return self.reply


def make_args(**overrides):
    args = types.SimpleNamespace(
        instruction="solve the puzzle",
        max_steps=8,
        user_mouse_pause_ms=0.0,
        handoff_release_keys=frozenset({"w", "a", "s", "d"}),
        action_continuity=ContinuitySettings(),
        action_profile={},
        step_interval=0.0,
        action_settle_ms=0.0,
        stall_streak=3,
        stall_frame_delta=0.002,
        stall_resets=3,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def notes_in(messages):
    """Every text part the client added to a user message."""
    found = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "text":
                found.append(part.get("text", ""))
    return found


class NoOpTests(unittest.TestCase):
    def test_an_empty_batch_is_a_no_op(self):
        self.assertTrue(is_no_op(EMPTY))
        self.assertFalse(is_no_op(MOVE))
        self.assertFalse(is_no_op(CLICK))
        self.assertIsNone(is_no_op([]))


class FrameDeltaTests(unittest.TestCase):
    def test_identical_frames_do_not_change(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.assertEqual(0.0, frame_delta(frame_signature(frame), frame_signature(frame)))

    def test_a_bright_frame_changes_the_signature(self):
        dark = np.zeros((360, 640, 3), dtype=np.uint8)
        bright = np.full((360, 640, 3), 255, dtype=np.uint8)
        self.assertGreater(frame_delta(frame_signature(dark), frame_signature(bright)), 0.5)

    def test_a_missing_frame_has_no_delta(self):
        self.assertIsNone(frame_delta(None, frame_signature(np.zeros((8, 8, 3), dtype=np.uint8))))


class StallGuardTests(unittest.TestCase):
    def test_the_note_appears_at_the_threshold(self):
        guard = StallGuard(streak=3, frame_delta=0.002, language="en")
        for step in range(2):
            result = guard.observe(0.0, True)
            self.assertFalse(result.detected, step)
        result = guard.observe(0.0, True)
        self.assertTrue(result.detected)
        self.assertFalse(result.reset)
        self.assertIn("Anti-stall", guard.take_note())
        # The note is sent once, not on every following step.
        self.assertIsNone(guard.take_note())

    def test_a_moving_screen_or_a_real_action_breaks_the_streak(self):
        guard = StallGuard(streak=3, frame_delta=0.002)
        guard.observe(0.0, True)
        guard.observe(0.0, True)
        guard.observe(0.05, True)   # the screen moved
        self.assertEqual(0, guard.streak)
        guard.observe(0.0, True)
        guard.observe(0.0, False)  # the model acted
        self.assertEqual(0, guard.streak)

    def test_a_long_stall_asks_for_a_context_reset(self):
        guard = StallGuard(streak=2, frame_delta=0.002, language="en")
        for _ in range(3):
            guard.observe(0.0, True)
        result = guard.observe(0.0, True)
        self.assertTrue(result.reset)
        self.assertIn("context reset", guard.take_note())

    def test_the_guard_can_be_switched_off(self):
        guard = StallGuard(streak=0)
        for _ in range(10):
            self.assertFalse(guard.observe(0.0, True).detected)


class RunLoopStallTests(unittest.TestCase):
    def _run(self, model=None, **overrides):
        game = FrozenGame()
        args = make_args(**overrides)
        run_loop(game, model or RecordingModel(), args, io.StringIO(),
                 system_prompt="prompt")
        return game

    def test_a_stalled_agent_gets_a_note_in_the_next_request(self):
        model = RecordingModel()
        self._run(model)
        sent = [notes_in(messages) for messages in model.requests]
        # The first frame has no predecessor, so it cannot be compared; the
        # note follows three idle steps, one frame later.
        self.assertEqual([], sent[0])
        self.assertEqual([], sent[1])
        self.assertEqual([], sent[2])
        self.assertEqual([], sent[3])
        self.assertEqual(1, len(sent[4]))
        self.assertIn("防呆", sent[4][0])

    def test_the_note_never_touches_the_system_prompt(self):
        model = RecordingModel()
        self._run(model)
        for messages in model.requests:
            self.assertEqual("prompt", messages[0]["content"])
            self.assertEqual([], notes_in([messages[0]]))

    def test_a_long_stall_clears_the_model_history(self):
        model = RecordingModel()
        self._run(model, stall_streak=2, max_steps=8)
        self.assertGreaterEqual(model.context_resets, 1)

    def test_an_agent_that_acts_is_left_alone(self):
        model = RecordingModel(reply="<|action_start|>4 0 0<|action_sep|>W<|action_sep|>W"
                                     "<|action_sep|>W<|action_sep|>W<|action_sep|>W"
                                     "<|action_sep|>W<|action_end|>")
        self._run(model)
        for messages in model.requests:
            self.assertEqual([], notes_in(messages))
        self.assertEqual(0, model.context_resets)


if __name__ == "__main__":
    unittest.main()
