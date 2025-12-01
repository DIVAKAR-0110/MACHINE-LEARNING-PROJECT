# emotion_app/emotion_detector.py
import cv2
import numpy as np
import time
import pyttsx3
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array
from django.http import StreamingHttpResponse

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

model = load_model("facial_EmotionClassifier.h5")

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

engine = pyttsx3.init()
engine.setProperty('rate', 165)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
last_emotion = None
emotion_start_time = None
speak_delay = 3


def generate_frames():
    global last_emotion, emotion_start_time
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        if len(faces) == 1:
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

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
                text = f"{emotion_emojis[label_idx]} {label} ({confidence:.1f}%)"
                cv2.putText(frame, text, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                if label == last_emotion:
                    elapsed = time.time() - emotion_start_time
                    if elapsed > speak_delay:
                        engine.say(emotion_quotes[label])
                        engine.runAndWait()
                        last_emotion = None
                        emotion_start_time = None
                else:
                    last_emotion = label
                    emotion_start_time = time.time()

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()
