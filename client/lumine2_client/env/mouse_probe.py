"""Inject a known mouse movement and report what the system did with it.

The mouse path has three parts: the model asks for a displacement, the
client turns it into the frames of the batch, and the platform injects it.
This probe covers the last two, on the operator's own machine and with the
operator's own pointer settings, and it measures the result instead of
trusting the return value of the injection.

It injects the same displacement twice -- once as a single movement and
once split over the six frames of a batch -- and reports how far the
pointer actually moved each time.  The comparison tells the three failures
apart:

* the pointer does not move at all -> the game ignores injected input, or
  the pointer is locked where it is; the agent's request never reaches it;
* the split injection moves less than the single injection -> Windows'
  pointer acceleration rounds the small per-frame movements away, and the
  step needs the single movement;
* the pointer moves as asked -> the mouse works, and a run where the view
  stays still is the model asking for ``0 0 0``.

The probe needs the game window in the foreground; it does not focus it, so
it never steals the window from the operator.
"""

from __future__ import annotations

import sys
import time

from lumine2_client.env import platform_modules
from lumine2_client.model.action_protocol import NUM_CHUNK, split_evenly


def _pointer_position(desktop):
    reader = getattr(desktop, "pointer_position", None)
    if reader is None:
        return None
    try:
        return reader()
    except Exception:
        return None


def _pointer_scale(desktop, window):
    """Return the factor the platform applies to relative mouse input."""
    reader = getattr(desktop, "pointer_input_scale", None)
    if reader is None:
        return None
    try:
        scale = float(reader(window))
    except Exception:
        return None
    return scale if scale > 0 else None


def _inject(inputs, parts):
    accepted = True
    for x, y in parts:
        result = inputs.move_mouse(x, y)
        ok = result is not False and result is not None
        accepted = accepted and ok
    return accepted


def _movement(before, after):
    if before is None or after is None:
        return None
    return after[0] - before[0], after[1] - before[1]


def probe(dx, dy, *, slices=NUM_CHUNK, settle=0.05):
    """Inject dx/dy as one movement and split over the frames; measure both."""
    desktop, inputs = platform_modules()
    window = desktop.foreground_window()
    title = desktop.window_title(window) if window else ""
    report = {"window": window, "title": title, "dx": int(dx), "dy": int(dy),
              "pointer_scale": _pointer_scale(desktop, window), "modes": []}

    modes = (("batch", [(int(dx), int(dy))]),
             ("split", list(zip(split_evenly(int(dx), slices), split_evenly(int(dy), slices)))))
    for name, parts in modes:
        before = _pointer_position(desktop)
        time.sleep(settle)
        accepted = _inject(inputs, parts)
        time.sleep(settle)
        after = _pointer_position(desktop)
        moved = _movement(before, after)
        report["modes"].append({
            "mode": name, "parts": parts, "accepted": accepted,
            "before": before, "after": after, "moved": moved,
        })
    return report


def format_report(report):
    lines = [f"foreground window: {report['title'] or '(none)'} (handle {report['window']})",
             f"requested movement: ({report['dx']},{report['dy']}) input units"]
    scale = report.get("pointer_scale")
    if scale:
        lines.append(f"this display moves {scale:.3f} pixels per input unit "
                     f"(the client divides the model's pixels by it)")
    for mode in report["modes"]:
        moved = mode["moved"]
        actual = "(the pointer position could not be read)" if moved is None else f"({moved[0]},{moved[1]})"
        state = "accepted" if mode["accepted"] else "REFUSED"
        parts = ", ".join(f"{x},{y}" for x, y in mode["parts"])
        lines.append(f"  {mode['mode']}: injected [{parts}] {state}; pointer moved {actual}")
    lines.append("")
    if all(mode["moved"] is None for mode in report["modes"]):
        lines.append("The pointer position could not be read on this platform.")
    else:
        batch, split = report["modes"]
        if batch["moved"] and split["moved"] and abs(batch["moved"][0]) > abs(split["moved"][0]):
            lines.append("The split movement reached less of the screen than the single "
                         "movement: this system drops the small per-frame movements. Run the "
                         "agent with --mouse-granularity batch.")
        elif batch["moved"] and batch["moved"] == (0, 0):
            lines.append("The pointer did not move at all: the game (or a pointer lock) is "
                         "ignoring the injected movement.")
        else:
            lines.append("The pointer moved as asked: the mouse path works, so a run where "
                         "the view stays still is the model asking for 0 0 0.")
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print("usage: python -m lumine2_client --mouse-probe DX DY")
        return 2
    try:
        dx, dy = int(argv[0]), int(argv[1])
    except ValueError:
        print("DX and DY must be integers")
        return 2
    try:
        report = probe(dx, dy)
    except RuntimeError as exc:
        print(f"The mouse probe cannot run here: {exc}")
        return 1
    print(format_report(report))
    return 0
