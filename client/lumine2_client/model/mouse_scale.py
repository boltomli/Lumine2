"""Turn the mouse displacement the model plans into the units the input needs.

The model reasons in the pixels of the frame it saw.  That frame is a crop of
the screen in physical pixels, the model input may be downscaled, and Windows
multiplies relative mouse input by the display DPI.  The conversion undoes
both, so one model pixel stays one pixel on the screen.

The module has no platform and no gymnasium dependency, so the conversion can
be tested anywhere.
"""

from lumine2_client.model.action_protocol import split_evenly
from lumine2_client.model.frame_size import scaled_frame_size


def mouse_input_scale(frame_width, frame_height, pointer_scale=1.0):
    """Return the input units per model-input pixel, per axis.

    The model plans in the pixels of the frame it saw.  That frame is a crop
    of the screen in physical pixels, possibly downscaled for the model, and
    the platform scales relative mouse input by the display DPI (a 150%
    display travels 1.5 physical pixels per unit).  Multiplying a model
    displacement by the result turns it into the units the input layer needs.
    """
    model_width, model_height = scaled_frame_size(frame_width, frame_height)
    scale_x = (frame_width / model_width) if model_width else 1.0
    scale_y = (frame_height / model_height) if model_height else 1.0
    if pointer_scale and pointer_scale > 0:
        scale_x /= pointer_scale
        scale_y /= pointer_scale
    return (scale_x, scale_y)


def _scale_shares(shares, total, scaled_total):
    """Scale the per-frame shares of one axis and keep their sum exact.

    Every frame keeps its share of the movement, so a batch that carries the
    whole displacement in its first frame still carries it there after the
    conversion; the rounding remainder goes to the frame that carries the
    most.
    """
    if not total:
        return list(shares)
    parts = [int(round(share * scaled_total / total)) for share in shares]
    index = max(range(len(parts)), key=lambda position: (abs(shares[position]), -position))
    parts[index] += scaled_total - sum(parts)
    return parts


def scale_mouse_slices(action, scale):
    """Rescale the mouse part of an action batch, keeping every total exact."""
    scale_x, scale_y = scale
    if not action or (scale_x == 1.0 and scale_y == 1.0):
        return action
    total_x = sum(int(mouse[0]) for mouse, _ in action)
    total_y = sum(int(mouse[1]) for mouse, _ in action)
    scaled_x = int(round(total_x * scale_x))
    scaled_y = int(round(total_y * scale_y))
    if (scaled_x, scaled_y) == (total_x, total_y):
        return action
    # The layout of the batch survives the conversion: the movement stays in
    # the frames that carried it, so a step that injects the whole
    # displacement at once does not turn into six small movements on the way
    # to the game.
    parts_x = _scale_shares([int(mouse[0]) for mouse, _ in action], total_x, scaled_x)
    parts_y = _scale_shares([int(mouse[1]) for mouse, _ in action], total_y, scaled_y)
    return [((parts_x[index], parts_y[index], int(mouse[2])), keys)
            for index, (mouse, keys) in enumerate(action)]
