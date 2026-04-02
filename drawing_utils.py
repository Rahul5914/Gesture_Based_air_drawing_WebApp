"""
Drawing utilities: Canvas management, smooth strokes, neon glow, HUD overlay.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List
from collections import deque

Point = Tuple[int, int]
Color = Tuple[int, int, int]   # BGR


# ── Canvas ─────────────────────────────────────────────────────────────────────

class Canvas:
    """
    RGBA transparent drawing layer composited onto the webcam feed.
    """

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._canvas: np.ndarray = np.zeros((height, width, 4), dtype=np.uint8)

    def clear(self) -> None:
        self._canvas[:] = 0

    def get_canvas(self) -> np.ndarray:
        return self._canvas

    def resize(self, width: int, height: int) -> None:
        if width == self.width and height == self.height:
            return
        new_canvas = np.zeros((height, width, 4), dtype=np.uint8)
        h = min(height, self.height)
        w = min(width, self.width)
        new_canvas[:h, :w] = self._canvas[:h, :w]
        self._canvas = new_canvas
        self.width = width
        self.height = height

    def draw_segment(
        self, pt1: Point, pt2: Point, color_bgr: Color,
        thickness: int, glow: bool = True,
    ) -> None:
        if glow:
            self._neon_segment(pt1, pt2, color_bgr, thickness)
        else:
            cv2.line(self._canvas, pt1, pt2, (*color_bgr, 255), thickness, cv2.LINE_AA)

    def draw_dot(
        self, pt: Point, color_bgr: Color,
        thickness: int, glow: bool = True,
    ) -> None:
        if glow:
            self._neon_dot(pt, color_bgr, thickness)
        else:
            cv2.circle(self._canvas, pt, max(thickness // 2, 1),
                       (*color_bgr, 255), -1, cv2.LINE_AA)

    def composite_on_frame(self, frame: np.ndarray) -> np.ndarray:
        """Alpha-blend canvas onto a BGR video frame."""
        if frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height))
        alpha = self._canvas[:, :, 3:4].astype(np.float32) / 255.0
        canvas_bgr = self._canvas[:, :, :3].astype(np.float32)
        frame_f = frame.astype(np.float32)
        blended = frame_f * (1.0 - alpha) + canvas_bgr * alpha
        return blended.clip(0, 255).astype(np.uint8)

    def to_png_bytes(self) -> bytes:
        _, buf = cv2.imencode(".png", self._canvas)
        return buf.tobytes()

    # ── Neon rendering ─────────────────────────────────────────────────────────

    def _neon_segment(self, pt1: Point, pt2: Point, color: Color, thickness: int) -> None:
        b, g, r = color
        # Outer glow
        ov = np.zeros_like(self._canvas)
        cv2.line(ov, pt1, pt2, (b, g, r, 50), max(thickness * 4, 8), cv2.LINE_AA)
        self._blend(ov)
        # Mid glow
        ov = np.zeros_like(self._canvas)
        cv2.line(ov, pt1, pt2, (b, g, r, 130), max(thickness * 2, 4), cv2.LINE_AA)
        self._blend(ov)
        # Hot core
        core = self._whiten(b, g, r, 0.35)
        cv2.line(self._canvas, pt1, pt2, (*core, 255), thickness, cv2.LINE_AA)

    def _neon_dot(self, pt: Point, color: Color, thickness: int) -> None:
        b, g, r = color
        rad = max(thickness // 2, 2)
        ov = np.zeros_like(self._canvas)
        cv2.circle(ov, pt, rad * 3, (b, g, r, 50), -1, cv2.LINE_AA)
        self._blend(ov)
        ov = np.zeros_like(self._canvas)
        cv2.circle(ov, pt, rad * 2, (b, g, r, 130), -1, cv2.LINE_AA)
        self._blend(ov)
        core = self._whiten(b, g, r, 0.35)
        cv2.circle(self._canvas, pt, rad, (*core, 255), -1, cv2.LINE_AA)

    def _blend(self, layer: np.ndarray) -> None:
        """Porter-Duff over composite."""
        sa = layer[:, :, 3:4].astype(np.float32) / 255.0
        da = self._canvas[:, :, 3:4].astype(np.float32) / 255.0
        oa = sa + da * (1.0 - sa)
        safe = np.where(oa > 0, oa, 1.0)
        for c in range(3):
            self._canvas[:, :, c] = np.clip(
                (layer[:, :, c] * sa[:, :, 0]
                 + self._canvas[:, :, c] * da[:, :, 0] * (1.0 - sa[:, :, 0]))
                / safe[:, :, 0], 0, 255
            ).astype(np.uint8)
        self._canvas[:, :, 3] = np.clip(oa[:, :, 0] * 255, 0, 255).astype(np.uint8)

    @staticmethod
    def _whiten(b: int, g: int, r: int, amt: float) -> Tuple[int, int, int]:
        return (
            int(b + (255 - b) * amt),
            int(g + (255 - g) * amt),
            int(r + (255 - r) * amt),
        )


# ── Stroke Manager ─────────────────────────────────────────────────────────────

class StrokeManager:
    """
    Manages an active drawing stroke with midpoint-smoothing for fluid curves.
    """
    BUFFER = 8

    def __init__(self) -> None:
        self._buf: deque = deque(maxlen=self.BUFFER)
        self._drawing = False
        self._prev: Optional[Point] = None

    def start_stroke(self) -> None:
        self._drawing = True
        self._buf.clear()
        self._prev = None

    def end_stroke(self) -> None:
        self._drawing = False
        self._buf.clear()
        self._prev = None

    def is_drawing(self) -> bool:
        return self._drawing

    def add_point(
        self, point: Point, canvas: Canvas,
        color_bgr: Color, thickness: int, glow: bool = True,
    ) -> None:
        if not self._drawing:
            return
        self._buf.append(point)
        if len(self._buf) < 2:
            canvas.draw_dot(point, color_bgr, thickness, glow)
            self._prev = point
            return
        smooth = self._smooth()
        if self._prev:
            canvas.draw_segment(self._prev, smooth[-1], color_bgr, thickness, glow)
        self._prev = smooth[-1]

    def _smooth(self) -> List[Point]:
        pts = list(self._buf)
        out = []
        for i in range(len(pts) - 1):
            out.append(((pts[i][0] + pts[i+1][0]) // 2,
                        (pts[i][1] + pts[i+1][1]) // 2))
        out.append(pts[-1])
        return out


# ── Colour helpers ─────────────────────────────────────────────────────────────

def hex_to_bgr(hex_color: str) -> Color:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


# ── HUD overlay ────────────────────────────────────────────────────────────────

_GESTURE_COLORS = {
    "DRAW":  (0, 255, 120),
    "STOP":  (0, 200, 255),
    "CLEAR": (0, 60, 255),
    "NONE":  (160, 160, 160),
}
_GESTURE_LABELS = {
    "DRAW":  "  DRAWING",
    "STOP":  "  PEN UP",
    "CLEAR": "  CLEARING",
    "NONE":  "  ---",
}


def draw_hud(
    frame: np.ndarray, gesture: str, fps: float,
    color_bgr: Color, thickness: int,
) -> np.ndarray:
    h, w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (w, 48), (12, 12, 12), -1)
    cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)

    label = _GESTURE_LABELS.get(gesture, "")
    gcolor = _GESTURE_COLORS.get(gesture, (180, 180, 180))
    cv2.putText(frame, label, (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, gcolor, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 110, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

    # Colour swatch
    rad = max(thickness, 6)
    b, g, r = color_bgr
    cv2.circle(frame, (16 + rad, h - 20), rad + 4, (b // 3, g // 3, r // 3), -1)
    cv2.circle(frame, (16 + rad, h - 20), rad, (b, g, r), -1)
    return frame
