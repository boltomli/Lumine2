"""The mouse displacement the model plans has to reach the screen unchanged.

The model reasons in the pixels of the frame it saw.  That frame is a crop of
the screen in physical pixels, the model input may be downscaled, and Windows
multiplies relative mouse input by the display DPI.  The environment undoes
both, so one model pixel stays one pixel on the screen.
"""

import sys
import unittest

from lumine2_client.env.game_env import mouse_input_scale, scale_mouse_slices
from lumine2_client.model import inference
from lumine2_client.model.frame_size import scaled_frame_size


class MouseScaleTests(unittest.TestCase):
    def tearDown(self):
        inference.set_target_frame_size("1280x720")

    def test_scaled_frame_size_matches_the_model_input(self):
        self.assertEqual(scaled_frame_size(1280, 720), (1280, 720))
        self.assertEqual(scaled_frame_size(1920, 1080), (1280, 720))
        self.assertEqual(scaled_frame_size(800, 600), (800, 600))
        inference.set_target_frame_size("960x540")
        self.assertEqual(scaled_frame_size(1920, 1080), (960, 540))
        self.assertEqual(scaled_frame_size(864, 480), (864, 480))
        self.assertEqual(scaled_frame_size(800, 600), (720, 540))

    def test_a_dpi_scaled_display_is_compensated(self):
        # A 150% display moves 1.5 physical pixels per input unit.
        self.assertEqual(mouse_input_scale(1280, 720, 1.5), (1 / 1.5, 1 / 1.5))

    def test_a_downscaled_frame_still_moves_the_model_pixels(self):
        # 1920x1080 physical shown as 1280x720: the model plans in model
        # pixels, the screen needs 1.5 physical pixels per model pixel, and
        # the display adds another 1.5 on top.
        self.assertEqual(mouse_input_scale(1920, 1080, 1.5), (1.0, 1.0))

    def test_an_unscaled_display_needs_no_compensation(self):
        self.assertEqual(mouse_input_scale(1280, 720, 1.0), (1.0, 1.0))
        self.assertEqual(mouse_input_scale(1920, 1080, 1.0), (1.5, 1.5))

    def test_scaled_slices_keep_the_batch_total_exact(self):
        action = [((-10, 12, 0), []), ((-10, 12, 0), []), ((-10, 12, 0), []),
                  ((-10, 12, 0), []), ((-10, 11, 0), []), ((-10, 11, 0), [])]
        scaled = scale_mouse_slices(action, (1 / 1.5, 1 / 1.5))
        self.assertEqual(sum(mouse[0] for mouse, _ in scaled), -40)
        self.assertEqual(sum(mouse[1] for mouse, _ in scaled), 47)
        self.assertTrue(all(mouse[2] == 0 for mouse, _ in scaled))

    def test_keys_survive_the_rescale(self):
        action = [((0, 0, 0), []), ((0, 0, 0), ["LMB"]), ((0, 0, 0), [])]
        scaled = scale_mouse_slices(action, (1 / 1.5, 1 / 1.5))
        self.assertEqual([keys for _, keys in scaled], [[], ["LMB"], []])

    def test_an_unchanged_scale_keeps_the_batch(self):
        action = [((3, -4, 0), []), ((3, -4, 0), [])]
        self.assertIs(scale_mouse_slices(action, (1.0, 1.0)), action)

    @unittest.skipUnless(sys.platform == "win32", "Windows DPI query")
    def test_the_windows_pointer_scale_is_the_display_dpi(self):
        from lumine2_client.env import windows_desktop
        scale = windows_desktop.pointer_input_scale()
        self.assertGreater(scale, 0.0)
        self.assertLessEqual(scale, 8.0)


if __name__ == "__main__":
    unittest.main()
