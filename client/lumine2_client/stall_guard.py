"""Detect a stalled agent and turn the stall into a concrete instruction.

A stall shows two symptoms at the same time: the screen stops changing and the
model stops producing input. The recorded runs contain four consecutive steps
with a frame delta of 0.000 and an empty action batch while the model kept
saying it would wait for the next scene. Nothing else catches that: the server
only validates the reply format, and an empty action batch is a valid reply,
so the client has to notice the stall on its own.
"""

from dataclasses import dataclass


# A frame signature is a 32x18 grayscale thumbnail. The mean absolute
# difference between two signatures, scaled to 0..1, separates a frozen screen
# (0.0000-0.0012 in the recorded runs) from a small pointer move
# (0.0011-0.0026) and from a scene change (0.0347-0.0400).
SIGNATURE_SIZE = (32, 18)
DEFAULT_FRAME_DELTA = 0.002
DEFAULT_STREAK = 3
DEFAULT_MAX_RESETS = 3


def frame_signature(frame):
    """Return a small grayscale thumbnail of the frame, or None."""
    if frame is None:
        return None
    import cv2
    import numpy as np

    array = np.asarray(frame)
    if array.ndim == 3:
        array = array[:, :, :3]
        if array.shape[2] == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
        else:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    elif array.ndim != 2:
        return None
    thumb = cv2.resize(array, SIGNATURE_SIZE, interpolation=cv2.INTER_AREA)
    return thumb.astype(np.float32)


def frame_delta(previous, current):
    """Mean absolute difference between two signatures, scaled to 0..1."""
    if previous is None or current is None:
        return None
    if previous.shape != current.shape:
        return None
    return float(abs(previous - current).mean()) / 255.0


def is_no_op(action):
    """True when a batch neither moves the mouse nor presses anything."""
    if not action:
        return None
    for mouse, keys in action:
        if any(mouse):
            return False
        if keys:
            return False
    return True


NOTE_CN = ("【防呆提醒】画面已连续 {streak} 帧没有变化，你最近 {streak} 步也没有任何点击、按键或鼠标移动。"
           "不要再等待：本步必须给出真实操作（移动鼠标、点击、按键或滚轮）。"
           "如果当前界面确实没有反应，就换一个目标、换一个位置点击，或按 Esc 打开菜单。")
NOTE_CN_STRONG = ("【防呆提醒，上下文已重置】画面连续 {streak} 帧无变化，你连续 {streak} 步没有任何操作，"
                  "历史上下文已清空。立刻换另一种策略：点击画面上另一个可交互元素、转动视角或按键；"
                  "不要输出空动作，也不要继续等待。")
NOTE_EN = ("[Anti-stall] The screen has not changed for {streak} frames and you have made no input "
           "for {streak} steps. Do not wait again: this step must move the mouse, click, press a key "
           "or scroll. If the screen is truly unresponsive, pick another target, click somewhere else, "
           "or press Esc to open the menu.")
NOTE_EN_STRONG = ("[Anti-stall, context reset] The screen has not changed for {streak} frames and you "
                  "have made no input for {streak} steps; the history was cleared. Change strategy now: "
                  "click a different interactive element, turn the camera or press a key. Do not output "
                  "an empty action and do not keep waiting.")


@dataclass
class StallStep:
    """What the loop has to do after one executed step."""

    streak: int = 0
    detected: bool = False
    reset: bool = False
    note: str = ""


class StallGuard:
    """Count consecutive idle steps and build the instruction that breaks them.

    A step counts as idle when the model produced no input at all and the frame
    did not change. The first threshold of idle steps gets a nudge in the next
    request; twice that threshold also clears the model history, so a model that
    keeps waiting cannot hold on to the plan that made it wait.
    """

    def __init__(self, *, streak=DEFAULT_STREAK, frame_delta=DEFAULT_FRAME_DELTA,
                 language="zh", max_resets=DEFAULT_MAX_RESETS):
        # A limit of zero switches the guard off.
        self.streak_limit = max(0, int(streak))
        self.frame_delta = float(frame_delta)
        self.language = language
        self.max_resets = max(0, int(max_resets))
        self.streak = 0
        self.resets = 0
        self._note = None

    def observe(self, delta, no_op):
        """Fold one executed step in and return what the loop should do."""
        self._note = None
        if self.streak_limit < 1 or delta is None or no_op is None:
            return StallStep(streak=self.streak)
        if not (no_op and delta < self.frame_delta):
            self.streak = 0
            return StallStep(streak=self.streak)
        self.streak += 1
        if self.streak == 2 * self.streak_limit and self.resets < self.max_resets:
            # The nudge did not work. Drop the history that keeps the model on
            # the waiting plan and start the ladder over.
            self.resets += 1
            self.streak = 0
            self._note = self._build(strong=True)
            return StallStep(streak=0, detected=True, reset=True, note=self._note)
        if self.streak == self.streak_limit:
            self._note = self._build(strong=False)
            return StallStep(streak=self.streak, detected=True, note=self._note)
        return StallStep(streak=self.streak)

    def take_note(self):
        """Return the pending instruction for the next request, once."""
        note, self._note = self._note, None
        return note

    def _build(self, *, strong):
        template = ((NOTE_CN_STRONG if strong else NOTE_CN) if self.language == "zh"
                    else (NOTE_EN_STRONG if strong else NOTE_EN))
        return template.format(streak=self.streak_limit)
