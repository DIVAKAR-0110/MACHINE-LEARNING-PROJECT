import os
# ─── Suppress TensorFlow Warnings ────────────────────────────────
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import time
import pyttsx3
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array

# ─── Load Model ──────────────────────────────────────────────────
model = load_model("facial_EmotionClassifier.h5")
# model.compile is unnecessary for inference and can emit noisy warnings when loaded models
# were saved with compile=True. We skip compiling here to avoid the warning.
try:
    # If you need to compile (for training), uncomment the next line
    # model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    pass
except Exception:
    pass

# ─── Emotion Labels / Emojis / Quotes ────────────────────────────
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
emotion_emojis = ['😠', '🤢', '😨', '😄', '😢', '😲', '😐']
emotion_quotes = {
    'Happy': "I think it is your best time in your life.",
    'Sad': "Don't be sad, I am with you.",
    'Angry': "Take a deep breath. Calm minds create miracles.",
    'Fear': "Courage is not the absence of fear, but moving through it.",
    'Disgust': "Focus on what makes you feel good inside.",
    'Surprise': "Life is full of surprises, enjoy the moment!",
    'Neutral': "Every calm moment is a chance to recharge yourself."
}

# ─── Initialize Voice Engine ─────────────────────────────────────
engine = pyttsx3.init()
engine.setProperty('rate', 165)

# ─── Face Detector ───────────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ─── Track Last Emotion ──────────────────────────────────────────
last_emotion = None
emotion_start_time = None
speak_delay = 1  # seconds

# ─── Start Camera ────────────────────────────────────────────────
def open_camera(preferred_indices=(0, 1, 2), timeout=5.0):
    """Try opening a camera using several backends and indices. Return an opened VideoCapture or None."""
    # Try a list of preferred backends on Windows; DirectShow is often more stable than MSMF
    backends = []
    try:
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    except Exception:
        backends = [cv2.CAP_ANY]

    for idx in preferred_indices:
        for backend in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
            except Exception:
                # fallback to simple call
                cap = cv2.VideoCapture(idx)
            # give the driver a moment to initialize
            t0 = time.time()
            while time.time() - t0 < timeout:
                if cap.isOpened():
                    # try grabbing a frame
                    ret, _ = cap.read()
                    if ret:
                        print(f"Opened camera index={idx} backend={backend}")
                        return cap
                time.sleep(0.2)
            try:
                cap.release()
            except Exception:
                pass
    return None


cap = open_camera()
if cap is None or not cap.isOpened():
    print("ERROR: Failed to open any camera. Check camera connection, permissions, or try another index.")
    raise SystemExit(1)

while True:
    # Robust read: retry a few times if MSMF returns transient read errors
    max_read_retries = 5
    ret = False
    frame = None
    for attempt in range(max_read_retries):
        ret, frame = cap.read()
        if ret and frame is not None:
            break
        time.sleep(0.05)
    if not ret or frame is None:
        print('ERROR: cannot grab frames from camera (tried several times). Exiting.')
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    fps = cap.get(cv2.CAP_PROP_FPS)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    if len(faces) == 1:  # Only if exactly 1 face
        for (x, y, w, h) in faces:
            roi_gray = gray[y:y + h, x:x + w]
            roi = cv2.resize(roi_gray, (48, 48))
            roi = roi.astype("float") / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)

            preds = model.predict(roi, verbose=0)[0]
            label_idx = np.argmax(preds)
            label = emotion_labels[label_idx]
            confidence = preds[label_idx] * 100

            # Draw face box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            text = f"{emotion_emojis[label_idx]} {label} ({confidence:.1f}%)"
            cv2.putText(frame, text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            # Draw probability bar
            bar_x = x + w + 10
            bar_y = y
            for i, (emo, prob) in enumerate(zip(emotion_labels, preds)):
                bar_length = int(prob * 100)
                cv2.rectangle(frame, (bar_x, bar_y + i*20),
                              (bar_x + bar_length, bar_y + 15 + i*20),
                              (0, 255, 0), -1)
                cv2.putText(frame, f"{emo} {int(prob*100)}%",
                            (bar_x + 105, bar_y + 13 + i*20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

            # Voice logic with countdown
            if label == last_emotion:
                elapsed = time.time() - emotion_start_time
                remaining = speak_delay - elapsed
                if remaining > 0:
                    # Draw countdown circle and number above face
                    center = (x + w // 2, y - 40)
                    radius = 20
                    cv2.circle(frame, center, radius, (0, 200, 255), 3)
                    cv2.putText(frame, str(int(np.ceil(remaining))),
                                (center[0] - 8, center[1] + 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 3)
                else:
                    engine.say(emotion_quotes[label])
                    engine.runAndWait()
                    last_emotion = None
                    emotion_start_time = None
            else:
                last_emotion = label
                emotion_start_time = time.time()

    else:
        last_emotion = None
        emotion_start_time = None

    cv2.imshow('Emotion Camera', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
