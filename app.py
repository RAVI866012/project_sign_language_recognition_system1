# app.py
import os
import io
import base64
import threading
from collections import deque

import numpy as np
import cv2
from flask import Flask, jsonify, request, Response

# --- Torch + your model ---
import torch
import torch.nn as nn
from model import SignLanguageModel  # must match your train.py definition

# --- MediaPipe Hands ---
import mediapipe as mp
mp_hands = mp.solutions.hands

# -------------------- Config --------------------
INPUT_DIM = 126       # 21 keypoints * 3 (x,y,z) * 2 hands
HIDDEN_DIM = 256      # must match training
LANDMARKS_ROOT = "landmarks"  # used to recover class_names if npy missing
MODEL_PATH = "sign_language_model.pth"
CLASS_NAMES_NPY = "class_names.npy"

# Rolling window of frames to feed the LSTM
# You trained on variable-length sequences, so we don't force a fixed length,
# but we cap memory and latency here.
MAX_WINDOW = 90       # ~3 seconds @ 30 FPS; adjust as needed
MIN_FRAMES_TO_PREDICT = 32  # wait until we have some temporal context

# -------------------- Flask --------------------
app = Flask(__name__)

# Thread-safe buffer of landmarks
buffer_lock = threading.Lock()
landmark_buffer = deque(maxlen=MAX_WINDOW)  # each item is shape (126,)

# -------------------- Utilities --------------------
def load_class_names():
    if os.path.exists(CLASS_NAMES_NPY):
        arr = np.load(CLASS_NAMES_NPY, allow_pickle=True)
        # np.save of list sometimes returns dtype=object; make it a list of str
        return [str(x) for x in arr.tolist()]
    # fallback: from training root
    if os.path.isdir(LANDMARKS_ROOT):
        return sorted([d for d in os.listdir(LANDMARKS_ROOT)
                       if os.path.isdir(os.path.join(LANDMARKS_ROOT, d))])
    # final fallback
    return []

def decode_data_url_to_bgr(data_url: str) -> np.ndarray:
    # data:image/jpeg;base64,<...>
    try:
        header, b64data = data_url.split(',', 1)
    except ValueError:
        b64data = data_url
    img_bytes = base64.b64decode(b64data)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)  # BGR
    return frame

# Initialize MediaPipe once
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def extract_hand_landmarks(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Returns a (126,) vector: 2 hands × 21 landmarks × (x,y,z)
    If fewer than 2 hands are detected, the remainder is zero-padded.
    MediaPipe's x,y are normalized [0,1]; z is roughly in image-depth units.
    """
    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    hands_list = []
    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            coords = []
            for lm in hand_lms.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            hands_list.append(coords)

    # Sort hands deterministically (e.g., by avg x) so left/right ordering is stable across frames
    if hands_list:
        hands_list = sorted(hands_list, key=lambda c: np.mean(np.array(c)[0::3]))

    # Pad to exactly 2 hands
    while len(hands_list) < 2:
        hands_list.append([0.0] * (21 * 3))
    # Truncate extras just in case
    hands_list = hands_list[:2]

    # Flatten to (126,)
    return np.array(hands_list, dtype=np.float32).reshape(-1)

# -------------------- Load Model --------------------
device = torch.device("cpu")
class_names = load_class_names()
if len(class_names) == 0:
    print("⚠️  Warning: could not load class names (class_names.npy or landmarks/ not found). "
          "Predictions will use numeric indices.")

num_classes = max(1, len(class_names))  # avoid 0
model = SignLanguageModel(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=num_classes)
state = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state)
model.eval()
model.to(device)
print(f"✅ Model loaded: {MODEL_PATH} with {num_classes} classes.")

# -------------------- Routes --------------------
@app.route("/")
def index():
    # Minimal page with webcam, start/stop, and predicted label
    html = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Sign Recognition (Real-Time)</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; }}
    .wrap {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; align-items: start; }}
    video, canvas {{ width: 100%; max-width: 640px; border-radius: 12px; box-shadow: 0 4px 24px rgba(0,0,0,.08); }}
    .card {{ padding: 16px; border-radius: 12px; box-shadow: 0 4px 24px rgba(0,0,0,.08); }}
    button {{ padding: 10px 16px; border-radius: 999px; border: 1px solid #ddd; background: #fff; cursor: pointer; }}
    .row {{ display: flex; gap: 12px; align-items: center; }}
    .pred {{ font-size: 28px; font-weight: 700; }}
    .sub {{ color: #555; }}
    .bar {{ height: 10px; background: #eee; border-radius: 999px; overflow: hidden; }}
    .fill {{ height: 100%; background: #222; width: 0%; transition: width .3s; }}
    @media (max-width: 900px) {{ .wrap {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <h1>Sign Recognition (Real-Time)</h1>
  <div class="wrap">
    <div>
      <video id="video" autoplay playsinline muted></video>
      <canvas id="canvas" style="display:none;"></canvas>
      <div class="row" style="margin-top:12px;">
        <button id="start">Start</button>
        <button id="stop" disabled>Stop</button>
        <span class="sub">Sending a frame every 200 ms</span>
      </div>
    </div>

    <div class="card">
      <div class="pred" id="label">–</div>
      <div class="sub" id="conf">Confidence: –</div>
      <div class="bar" style="margin-top:8px;"><div id="bar" class="fill"></div></div>

      <h3 style="margin-top:18px;">Top-3</h3>
      <ol id="top3" class="sub"></ol>
    </div>
  </div>

<script>
let video = document.getElementById('video');
let canvas = document.getElementById('canvas');
let ctx = canvas.getContext('2d');
let sending = false;
let timer = null;

async function initCam() {{
  const stream = await navigator.mediaDevices.getUserMedia({{ video: true, audio: false }});
  video.srcObject = stream;
  await new Promise(r => video.onloadedmetadata = r);
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}}

async function tick() {{
  if (!sending) return;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const dataUrl = canvas.toDataURL('image/jpeg', 0.6);
  try {{
    const res = await fetch('/predict', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ image: dataUrl }})
    }});
    const out = await res.json();
    document.getElementById('label').textContent = out.label || out.index;
    document.getElementById('conf').textContent = 'Confidence: ' + (out.confidence !== null ? (out.confidence*100).toFixed(1)+'%' : '–');
    document.getElementById('bar').style.width = (out.confidence ? out.confidence*100 : 0) + '%';

    const top3 = document.getElementById('top3');
    top3.innerHTML = '';
    (out.top3 || []).forEach(item => {{
      const li = document.createElement('li');
      li.textContent = (item.label || item.index) + ' — ' + (item.p*100).toFixed(1) + '%';
      top3.appendChild(li);
    }});
  }} catch (e) {{
    console.error(e);
  }} finally {{
    timer = setTimeout(tick, 2000);
  }}
}}

document.getElementById('start').onclick = async () => {{
  await initCam();
  sending = true;
  document.getElementById('start').disabled = true;
  document.getElementById('stop').disabled = false;
  tick();
}};
document.getElementById('stop').onclick = () => {{
  sending = false;
  document.getElementById('start').disabled = false;
  document.getElementById('stop').disabled = true;
  if (timer) clearTimeout(timer);
}};
</script>
</body>
</html>
"""
    return Response(html, mimetype="text/html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    data_url = data.get("image", "")
    if not data_url:
        return jsonify({"error": "no image"}), 400

    frame = decode_data_url_to_bgr(data_url)
    if frame is None:
        return jsonify({"error": "decode failed"}), 400

    # 1) Extract landmarks for THIS frame (shape 126,)
    lm = extract_hand_landmarks(frame)

    # 2) Add to rolling buffer
    with buffer_lock:
        landmark_buffer.append(lm.copy())
        seq = np.stack(landmark_buffer, axis=0)  # (T, 126)
        T = seq.shape[0]

    # 3) If not enough frames, return no prediction yet
    if T < MIN_FRAMES_TO_PREDICT:
        return jsonify({"label": None, "confidence": None, "top3": []})

    # 4) Run the model on the full current sequence (variable length)
    X = torch.from_numpy(seq).float().unsqueeze(0)  # (1, T, 126)
    lengths = torch.tensor([T], dtype=torch.long)
    with torch.no_grad():
        logits = model(X, lengths)  # (1, num_classes)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]  # (num_classes,)

    top_idx = int(probs.argmax())
    top_conf = float(probs[top_idx])
    if class_names and top_idx < len(class_names):
        top_label = class_names[top_idx]
    else:
        top_label = None

    # Top-3
    top3_idx = probs.argsort()[-3:][::-1]
    top3 = []
    for i in top3_idx:
        top3.append({
            "index": int(i),
            "label": class_names[i] if class_names and i < len(class_names) else None,
            "p": float(probs[i])
        })

    return jsonify({
        "index": top_idx,
        "label": top_label,
        "confidence": top_conf,
        "top3": top3
    })

@app.route("/health")
def health():
    return "ok"

# -------------------- Main --------------------
if __name__ == "__main__":
    # For local dev; in prod put behind a real server
    app.run(host="0.0.0.0", port=7860, debug=False)
