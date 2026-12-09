"""Paced stepping: --step-interval, the prompt placeholders, and the run loop."""
from __future__ import annotations

import io
import threading
import time
import types
import unittest

import numpy as np

from lumine2_client.cli import (build_system_prompt, cadence_note, parse_args,
                                sample_interval_text)
from lumine2_client.env.action_continuity import ContinuitySettings
from lumine2_client.run import run_loop


ACTION = ("<|action_start|>10 0 0<|action_sep|>W<|action_sep|>W<|action_sep|>W"
          "<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_end|>")


class FakeGame:
    """Minimal stand-in for GeneralGameEnv: no capture, no OS input."""

    def __init__(self):
        self.stop_event = threading.Event()
        self.active_keys = set()
        self.action_duration = 1 / 30
        self.observe_times = []
        self.action_starts = []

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
        self.observe_times.append(time.monotonic())
        return np.zeros((360, 640, 3), dtype=np.uint8), {"frame_id": len(self.observe_times)}

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
        self.action_starts.append(time.monotonic())
        for slice_action in action:
            if on_slice is not None:
                on_slice(slice_action)
        if on_batch_complete is not None:
            on_batch_complete()
        if keep_inputs is not None and not keep_inputs():
            self._execute_no_op_action()


class FakeModel:
    def __init__(self, replies=None):
        self.reset_count = 0
        self.replies = list(replies or [ACTION])

    def reset(self):
        self.reset_count += 1

    def complete(self, messages, model=None, *, observation_index=None):
        if len(self.replies) > 1:
            return self.replies.pop(0)
        return self.replies[0]


def make_args(**overrides):
    args = types.SimpleNamespace(
        instruction="solve the puzzle",
        max_steps=3,
        user_mouse_pause_ms=0.0,
        handoff_release_keys=frozenset({"w", "a", "s", "d"}),
        action_continuity=ContinuitySettings(),
        action_profile={},
        step_interval=0.0,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class StepIntervalArgumentTests(unittest.TestCase):
    def test_flag_defaults_to_zero_and_rejects_negative(self):
        self.assertEqual(parse_args([]).step_interval, 0.0)
        self.assertEqual(parse_args(["--step-interval", "5"]).step_interval, 5.0)
        with self.assertRaises(SystemExit):
            parse_args(["--step-interval", "-1"])


class PromptPlaceholderTests(unittest.TestCase):
    def test_sample_interval_text(self):
        self.assertEqual(sample_interval_text(0.0), "200ms")
        self.assertEqual(sample_interval_text(5.0), "5s")
        self.assertEqual(sample_interval_text(2.5), "2.5s")

    def test_obs_interval_placeholder_is_replaced(self):
        prompt = build_system_prompt("frames every <obs_interval>: <instruction>",
                                     "goal", obs_interval="5s")
        self.assertEqual(prompt, "frames every 5s: goal")

    def test_prompt_without_the_placeholder_still_builds(self):
        prompt = build_system_prompt("frames every 200ms: <instruction>", "goal")
        self.assertEqual(prompt, "frames every 200ms: goal")

    def test_placeholder_without_an_interval_keeps_the_protocol_default(self):
        prompt = build_system_prompt("every <obs_interval>: <instruction>", "goal")
        self.assertEqual(prompt, "every 200ms: goal")

    def test_cadence_note_only_appears_when_paced(self):
        self.assertEqual(cadence_note(0.0), "")
        note = cadence_note(5.0, "zh")
        self.assertIn("5s", note)
        self.assertIn("200ms", note)
        self.assertIn("5s", cadence_note(5.0, "en"))


class PacedLoopTests(unittest.TestCase):
    def _run(self, step_interval, max_steps=3, model=None, args_overrides=None):
        game = FakeGame()
        args = make_args(step_interval=step_interval, max_steps=max_steps,
                         **(args_overrides or {}))
        run_loop(game, model or FakeModel(), args, io.StringIO(), system_prompt="prompt")
        return game

    def test_paced_loop_spaces_the_observations(self):
        interval = 0.25
        game = self._run(interval)
        self.assertEqual(len(game.observe_times), 3)
        gaps = [b - a for a, b in zip(game.observe_times, game.observe_times[1:])]
        for gap in gaps:
            self.assertGreaterEqual(gap, interval * 0.95, gap)

    def test_unpaced_loop_keeps_the_default_pace(self):
        game = self._run(0.0)
        self.assertEqual(len(game.observe_times), 3)
        gaps = [b - a for a, b in zip(game.observe_times, game.observe_times[1:])]
        for gap in gaps:
            self.assertLess(gap, 0.2, gap)

    def test_paced_loop_works_with_adaptive_continuity(self):
        game = self._run(0.25, args_overrides={
            "action_continuity": ContinuitySettings(mode="adaptive", max_extension_ms=250),
            "action_profile": {"W": "continuous"},
        })
        self.assertEqual(len(game.observe_times), 3)
        gaps = [b - a for a, b in zip(game.observe_times, game.observe_times[1:])]
        for gap in gaps:
            self.assertGreaterEqual(gap, 0.25 * 0.95, gap)

    def test_paced_loop_recovers_from_an_invalid_action(self):
        model = FakeModel(replies=["not an action block", ACTION])
        game = self._run(0.25, max_steps=2, model=model)
        # The bad reply is discarded and retried, so the run keeps observing.
        self.assertGreaterEqual(len(game.observe_times), 2)
        self.assertGreaterEqual(len(game.action_starts), 1)


if __name__ == "__main__":
    unittest.main()
