# ✏️ AI Air Drawing App

Draw in the air using your **index finger**, tracked live by **MediaPipe** hand tracking with neon glow effects.

---

## 🤌 Gestures

| Gesture | Action |
|---|---|
| ☝️ Index finger only | **Draw** |
| ✌️ Index + Middle | **Pen Up** |
| ✋ Open hand (hold) | **Clear Canvas** |

---

## 🚀 Run Locally

**Requirements: Python 3.9 – 3.11**

```bash
git clone https://github.com/YOUR_USERNAME/gesture-drawing-app.git
cd gesture-drawing-app
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Linux users may also need:
```bash
sudo apt-get install -y libgl1 libglib2.0-0
```

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repo to GitHub (all files at root)
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Select your repo, branch `main`, main file `app.py`
4. Click **Deploy** — done!

> `runtime.txt` pins Python 3.11, `packages.txt` installs system libs automatically.

---

## 📁 File Structure

```
├── app.py                  ← Main Streamlit app
├── runtime.txt             ← Python 3.11.9 (required for Streamlit Cloud)
├── packages.txt            ← Linux system libs for OpenCV
├── requirements.txt        ← Python dependencies
├── .streamlit/
│   └── config.toml         ← Dark neon theme
└── utils/
    ├── hand_tracking.py    ← MediaPipe hand tracker + gesture logic
    └── drawing_utils.py    ← Canvas, strokes, glow, HUD
```

---

## 🧠 Tech Stack

- [Streamlit](https://streamlit.io) — UI
- [MediaPipe](https://mediapipe.dev) — Hand landmark detection
- [OpenCV](https://opencv.org) — Frame processing & compositing
- [NumPy](https://numpy.org) — Array math
