"""The frame cap both servers enforce (no runtime dependencies).

The frame is the largest part of a turn, so the server -- which owns the
per-reply time budget -- may refuse a frame bigger than its budget can
afford.  Both servers parse the same spelling of that cap, and neither of
them needs the vision stack to do it.
"""

import argparse


def parse_frame_size(spec):
    """Parse a "WxH" frame cap; "0"/"none" means no cap."""
    if spec is None:
        return None
    if isinstance(spec, tuple):
        return spec
    raw = str(spec).strip().lower()
    if raw in ("", "0", "none", "max", "auto"):
        return None
    if "x" not in raw:
        raise argparse.ArgumentTypeError(f"invalid frame size {spec!r}; expected WxH")
    try:
        width, height = (int(part) for part in raw.split("x", 1))
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid frame size {spec!r}; expected WxH") from None
    if width < 32 or height < 32:
        raise argparse.ArgumentTypeError(f"invalid frame size {spec!r}; both sides need 32 pixels")
    return (width, height)
