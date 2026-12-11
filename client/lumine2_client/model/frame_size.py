"""Pure-stdlib frame resolution parser shared by CLI and inference."""

import os

MAX_FRAME_WIDTH = 1920
MAX_FRAME_HEIGHT = 1080
DEFAULT_FRAME_SIZE = "1280x720"

# The maximum model input resolution; None means the hard cap.  The CLI sets it
# once, so the capture layer and the model layer agree on the frame the model
# actually sees.
_target_frame_size = (1280, 720)
# The cap the server reports in /health.  The model never sees more than this,
# so the client sends that size and plans the mouse in the same pixels.
_server_frame_size = None


def parse_frame_size(spec):
    """Parse 'WxH' (e.g. '1280x720', '960x540') or 'auto', clamped to 1920x1080 max."""
    if not spec:
        return (1280, 720)
    raw = str(spec).strip().lower()
    if raw == "auto":
        return None
    if "x" not in raw:
        raise ValueError(f"Invalid frame size {spec!r}; expected WxH (e.g. 1280x720) or 'auto'")
    w_str, h_str = raw.split("x", 1)
    w, h = int(w_str), int(h_str)
    if w < 160 or h < 90:
        raise ValueError(f"Frame size {w}x{h} is too small (minimum 160x90)")
    return (min(w, MAX_FRAME_WIDTH), min(h, MAX_FRAME_HEIGHT))


def set_target_frame_size(spec):
    """Set the maximum model input resolution; return the resolved size."""
    global _target_frame_size
    _target_frame_size = parse_frame_size(spec)
    return _target_frame_size


def target_frame_size():
    """Return the maximum model input resolution (None means the hard cap)."""
    return _target_frame_size


def set_server_frame_size(spec):
    """Set the frame cap the server reports; return the resolved size.

    ``None`` or ``"none"`` means the server does not cap the frame.  The cap
    belongs to the server, so the client sends frames the model will really
    see and plans the mouse in those pixels.
    """
    global _server_frame_size
    if spec is None or str(spec).strip().lower() in ("", "none"):
        _server_frame_size = None
        return None
    _server_frame_size = parse_frame_size(spec)
    return _server_frame_size


def effective_frame_size(target=None):
    """Return the size the model sees: the client's target under the server's cap."""
    limit = target if target is not None else _target_frame_size
    cap = _server_frame_size
    if limit is None:
        return cap
    if cap is None:
        return limit
    return (min(limit[0], cap[0]), min(limit[1], cap[1]))


def scaled_frame_size(width, height, target=None):
    """Return the size the model sees for a capture of width x height.

    Larger captures are downscaled to fit the target, smaller ones keep their
    native size.  The capture layer needs this to turn a displacement that the
    model planned in frame pixels into screen pixels.
    """
    limit = effective_frame_size(target)
    max_w, max_h = limit if limit is not None else (MAX_FRAME_WIDTH, MAX_FRAME_HEIGHT)
    scale = min(1.0, max_w / max(width, 1), max_h / max(height, 1))
    if scale >= 1.0:
        return (int(width), int(height))
    return (max(32, int(round(width * scale))), max(32, int(round(height * scale))))


if os.environ.get("LUMINE_FRAME_SIZE"):
    _target_frame_size = parse_frame_size(os.environ["LUMINE_FRAME_SIZE"])
