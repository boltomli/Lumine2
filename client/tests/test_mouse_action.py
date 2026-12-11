"""The mouse path: what the model asks for is what the client executes.

The batch total in the reply is the movement the game receives.  These
tests pin the two ends of that path: the totals survive the split over the
frames, and the way the total reaches the game is a choice of the client
that never changes the total itself.
"""

import unittest

from lumine2_client.cli import parse_args
from lumine2_client.model.action_protocol import (
    NUM_CHUNK, mouse_totals, parse_output, split_evenly,
)


class MouseActionTests(unittest.TestCase):
    def test_the_batch_total_is_preserved(self):
        for granularity in ("batch", "split"):
            _, actions = parse_output("<|action_start|>100 -50 0<|action_sep|>E<|action_end|>",
                                      mouse_granularity=granularity)
            self.assertEqual(len(actions), NUM_CHUNK)
            self.assertEqual(mouse_totals(actions), (100, -50, 0))
            self.assertEqual(sum(action[0][0] for action in actions), 100)
            self.assertEqual(sum(action[0][1] for action in actions), -50)

    def test_a_negative_total_is_kept(self):
        _, actions = parse_output("<|action_start|>-90 5 0<|action_sep|>W<|action_end|>")
        self.assertEqual(mouse_totals(actions), (-90, 5, 0))

    def test_a_zero_mouse_is_a_zero_mouse(self):
        _, actions = parse_output("<|action_start|>0 0 0<|action_sep|>W<|action_end|>")
        self.assertEqual(mouse_totals(actions), (0, 0, 0))

    def test_the_batch_granularity_moves_the_mouse_once(self):
        _, actions = parse_output("<|action_start|>60 0 0<|action_sep|>W<|action_end|>",
                                  mouse_granularity="batch")
        self.assertEqual(actions[0][0], (60, 0, 0))
        self.assertEqual([action[0] for action in actions[1:]], [(0, 0, 0)] * (NUM_CHUNK - 1))

    def test_the_split_granularity_spreads_the_movement(self):
        _, actions = parse_output("<|action_start|>60 0 0<|action_sep|>W<|action_end|>",
                                  mouse_granularity="split")
        self.assertEqual([action[0][0] for action in actions], [10] * NUM_CHUNK)
        # The frames without keys still carry their share of the movement.
        self.assertTrue(any(action[0][0] for action in actions[1:]))

    def test_the_wheel_is_split_over_the_frames_that_hold_keys(self):
        for granularity in ("batch", "split"):
            _, actions = parse_output(
                "<|action_start|>0 0 120<|action_sep|>E<|action_sep|>E<|action_end|>",
                mouse_granularity=granularity)
            self.assertEqual(mouse_totals(actions)[2], 120)
            self.assertEqual([action[0][2] for action in actions], [60, 60, 0, 0, 0, 0])

    def test_split_evenly_conserves_the_total(self):
        for total in (0, 1, -1, 5, -5, 100, -350, 9999):
            parts = split_evenly(total, NUM_CHUNK)
            self.assertEqual(len(parts), NUM_CHUNK)
            self.assertEqual(sum(parts), total)


class MouseCommandLineTests(unittest.TestCase):
    def test_the_granularity_defaults_to_the_whole_batch(self):
        self.assertEqual(parse_args(["--game", "puzzle_generic_cn"]).mouse_granularity, "batch")

    def test_the_granularity_can_be_split(self):
        args = parse_args(["--game", "puzzle_generic_cn", "--mouse-granularity", "split"])
        self.assertEqual(args.mouse_granularity, "split")

    def test_the_probe_takes_a_displacement(self):
        args = parse_args(["--game", "puzzle_generic_cn", "--mouse-probe", "200", "-30"])
        self.assertEqual(args.mouse_probe, [200, -30])


if __name__ == "__main__":
    unittest.main()
