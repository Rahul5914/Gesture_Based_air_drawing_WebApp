"""
AI Air Drawing App
==================
Draw in the air with your index finger — tracked live by MediaPipe.

Gestures:
  ☝  Index only        → Draw
  ✌  Index + Middle    → Pen Up (stop drawing)
  ✋  Open hand         → Clear canvas (hold ~8 frames)
"""

import sys
import os
import time

import cv2
import numpy as np
import streamlit as st

# Ensure utils/ is importable regardless of working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.hand_tracking import HandTracker
from utils.drawing_utils import Canvas, StrokeManager, hex_to_bgr, draw_hud

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Air Drawing App",
    page_icon="✏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&display=swap');

html, body, [class*="css"] {
    background-color: #080c14 !important;
    color: #c8d8f0 !important;
    font-family: 'Share Tech Mono', monospace;
}
h1 { font-family:'Orbitron',sans-serif !important; color:#00f5c4 !important;
     text-shadow:0 0 18px #00f5c480; font-size:1.8rem !important; letter-spacing:2px; }
h2, h3 { font-family:'Orbitron',sans-serif !important; color:#7eb8ff !important;
          font-size:1rem !important; letter-spacing:1px; }

section[data-testid="stSidebar"] { background:#0d1220 !important; border-right:1px solid #1a2a44; }

div.stButton > button {
    background:transparent; border:1px solid #00f5c4; color:#00f5c4;
    font-family:'Orbitron',sans-serif; font-size:0.72rem; letter-spacing:1px;
    border-radius:4px; padding:0.45rem 1rem; transition:all 0.2s;
}
div.stButton > button:hover { background:#00f5c420; box-shadow:0 0 12px #00f5c460; }

div.stDownloadButton > button {
    background:transparent; border:1px solid #7eb8ff; color:#7eb8ff;
    font-family:'Orbitron',sans-serif; font-size:0.72rem; letter-spacing:1px;
    border-radius:4px; padding:0.45rem 1rem; transition:all 0.2s;
}
div.stDownloadButton > button:hover { background:#7eb8ff20; box-shadow:0 0 12px #7eb8ff50; }

.stSlider > div > div > div > div { background:#00f5c4 !important; }

div[data-testid="metric-container"] {
    background:#0d1220; border:1px solid #1a2a44; border-radius:6px; padding:0.5rem 1rem;
}
div[data-testid="metric-container"] label { color:#7eb8ff !important; font-size:0.7rem !important; }
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color:#00f5c4 !important; font-family:'Orbitron',sans-serif; font-size:1.3rem !important;
}

div[data-testid="stImage"] img { border:1px solid #1a2a44; border-radius:6px; }
hr { border-color:#1a2a44; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ✏️ AI Air Drawing")
    st.markdown("---")

    st.markdown("### 🎮 Gesture Guide")
    st.markdown("""
| Gesture | Action |
|---------|--------|
| ☝️ Index only | **Draw** |
| ✌️ Index + Middle | **Pen Up** |
| ✋ Open hand | **Clear** |
""")
    st.markdown("---")

    st.markdown("### ⚙️ Controls")
    draw_color_hex = st.color_picker("Pen Colour", "#00f5c4")
    brush_size     = st.slider("Brush Thickness", 2, 30, 6, 1)
    enable_glow    = st.toggle("✨ Neon Glow", value=True)

    st.markdown("---")
    st.markdown("### 🌈 Quick Colours")
    qcols = st.columns(5)
    _QUICK = {"🟢": "#00f5c4", "🔵": "#4da6ff", "🟣": "#bf5fff",
              "🔴": "#ff4466", "🟡": "#ffdd00"}
    if "qcolor" not in st.session_state:
        st.session_state.qcolor = None
    for idx, (em, hx) in enumerate(_QUICK.items()):
        with qcols[idx]:
            if st.button(em, key=f"qc{idx}"):
                st.session_state.qcolor = hx
    if st.session_state.qcolor:
        draw_color_hex = st.session_state.qcolor

    st.markdown("---")
    cam_index = st.number_input("Camera Index", 0, 5, 0, 1,
                                help="0 = default webcam. Try 1 or 2 for external cameras.")
    st.markdown("---")
    st.caption("MediaPipe · OpenCV · Streamlit")

# ── Session state ──────────────────────────────────────────────────────────────
_DEFAULTS = dict(
    running=False, canvas=None, stroke_mgr=None,
    tracker=None, cap=None,
    frame_count=0, fps=0.0, t0=time.time(),
    last_gesture="NONE", gesture_hold=0,
    download_png=None,
)
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("# ✏️ AI Air Drawing App")
st.markdown(
    "<p style='color:#7eb8ff;font-size:0.85rem;margin-top:-0.5rem;'>"
    "Draw in the air using your index finger — powered by MediaPipe hand tracking</p>",
    unsafe_allow_html=True,
)

# ── Control bar ────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns([1.3, 1.3, 1.3, 0.9, 1.5])

with c1:
    btn_label = "⏹  Stop Webcam" if st.session_state.running else "▶  Start Webcam"
    if st.button(btn_label, use_container_width=True):
        if st.session_state.running:
            st.session_state.running = False
            if st.session_state.cap:
                st.session_state.cap.release()
                st.session_state.cap = None
            if st.session_state.tracker:
                st.session_state.tracker.close()
                st.session_state.tracker = None
        else:
            cap = cv2.VideoCapture(int(cam_index))
            if not cap.isOpened():
                st.error("⚠️ Could not open webcam. Check the Camera Index in the sidebar.")
            else:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                st.session_state.cap        = cap
                st.session_state.tracker    = HandTracker()
                st.session_state.stroke_mgr = StrokeManager()
                st.session_state.canvas     = None
                st.session_state.running    = True
                st.session_state.frame_count = 0
                st.session_state.t0          = time.time()
                st.session_state.download_png = None

with c2:
    if st.button("🗑  Clear Canvas", use_container_width=True):
        if st.session_state.canvas:
            st.session_state.canvas.clear()
        if st.session_state.stroke_mgr:
            st.session_state.stroke_mgr.end_stroke()

with c3:
    if st.session_state.download_png:
        st.download_button(
            "⬇  Download PNG",
            data=st.session_state.download_png,
            file_name="air_drawing.png",
            mime="image/png",
            use_container_width=True,
        )
    else:
        st.button("⬇  Download PNG", disabled=True, use_container_width=True)

with c4:
    st.metric("FPS", f"{st.session_state.fps:.0f}")

with c5:
    g_label = {
        "DRAW": "☝ Drawing", "STOP": "✌ Pen Up",
        "CLEAR": "✋ Clearing", "NONE": "— Idle",
    }.get(st.session_state.last_gesture, "—")
    st.metric("Gesture", g_label)

# ── Feed placeholder ───────────────────────────────────────────────────────────
feed = st.empty()

if not st.session_state.running:
    feed.markdown("""
<div style="height:420px;display:flex;flex-direction:column;align-items:center;
            justify-content:center;border:1px solid #1a2a44;border-radius:8px;
            background:#0d1220;color:#2a4060;font-family:'Orbitron',sans-serif;
            letter-spacing:2px;">
    <div style="font-size:4rem;margin-bottom:1rem;">✏️</div>
    <div style="font-size:1rem;">Press <span style="color:#00f5c4">▶ Start Webcam</span> to begin</div>
    <div style="font-size:0.65rem;margin-top:0.6rem;color:#1a3050;">
        Allow camera access in your browser when prompted
    </div>
</div>""", unsafe_allow_html=True)

# ── Main webcam loop ───────────────────────────────────────────────────────────
else:
    CLEAR_HOLD = 8   # frames to hold open-hand before clearing

    while st.session_state.running:
        cap: cv2.VideoCapture = st.session_state.cap
        if cap is None or not cap.isOpened():
            st.warning("Webcam disconnected.")
            st.session_state.running = False
            break

        ret, frame = cap.read()
        if not ret:
            st.warning("Could not read frame — check webcam connection.")
            break

        frame = cv2.flip(frame, 1)   # mirror
        h, w  = frame.shape[:2]

        # Lazy canvas init
        if st.session_state.canvas is None:
            st.session_state.canvas = Canvas(w, h)
        else:
            st.session_state.canvas.resize(w, h)

        canvas:     Canvas       = st.session_state.canvas
        tracker:    HandTracker  = st.session_state.tracker
        stroke_mgr: StrokeManager = st.session_state.stroke_mgr

        # ── Hand tracking ──────────────────────────────────────────────────────
        tracker.process_frame(frame)
        gesture   = tracker.get_gesture()
        index_tip = tracker.get_index_finger_tip()
        color_bgr = hex_to_bgr(draw_color_hex)

        # ── Gesture routing ────────────────────────────────────────────────────
        if gesture == "DRAW" and index_tip:
            if not stroke_mgr.is_drawing():
                stroke_mgr.start_stroke()
            stroke_mgr.add_point(index_tip, canvas, color_bgr, brush_size, enable_glow)
            st.session_state.gesture_hold = 0

        elif gesture == "STOP":
            if stroke_mgr.is_drawing():
                stroke_mgr.end_stroke()
            st.session_state.gesture_hold = 0

        elif gesture == "CLEAR":
            if stroke_mgr.is_drawing():
                stroke_mgr.end_stroke()
            st.session_state.gesture_hold += 1
            if st.session_state.gesture_hold >= CLEAR_HOLD:
                canvas.clear()
                st.session_state.gesture_hold = 0

        else:
            if stroke_mgr.is_drawing():
                stroke_mgr.end_stroke()
            st.session_state.gesture_hold = 0

        # ── Render ─────────────────────────────────────────────────────────────
        if tracker.hand_detected():
            tracker.draw_landmarks(frame)

        frame = canvas.composite_on_frame(frame)
        frame = draw_hud(frame, gesture, st.session_state.fps, color_bgr, brush_size)

        # Cursor ring at fingertip while drawing
        if index_tip and gesture == "DRAW":
            b, g, r = color_bgr
            cv2.circle(frame, index_tip, brush_size + 5, (b, g, r), 2, cv2.LINE_AA)
            cv2.circle(frame, index_tip, brush_size,     (255, 255, 255), -1, cv2.LINE_AA)

        # ── FPS ────────────────────────────────────────────────────────────────
        st.session_state.frame_count += 1
        elapsed = time.time() - st.session_state.t0
        if elapsed >= 1.0:
            st.session_state.fps = st.session_state.frame_count / elapsed
            st.session_state.frame_count = 0
            st.session_state.t0 = time.time()

        st.session_state.last_gesture = gesture
        st.session_state.download_png = canvas.to_png_bytes()

        # Display
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        feed.image(rgb, channels="RGB", use_container_width=True)
        time.sleep(0.005)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;font-size:0.7rem;color:#2a4060;'>"
    "AI Air Drawing App · MediaPipe + OpenCV + Streamlit · ✋ Open hand to clear</p>",
    unsafe_allow_html=True,
)
