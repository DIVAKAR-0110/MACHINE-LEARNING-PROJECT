import os
import argparse
from datetime import datetime
# ─── Suppress TensorFlow Warnings ────────────────────────────────
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import time
import pyttsx3
import ctypes
import glob
from pathlib import Path

# Try to import Keras from TensorFlow first, then standalone keras as a fallback.
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import img_to_array
except Exception:
    try:
        from keras.models import load_model
        from keras.preprocessing.image import img_to_array
    except Exception:
        # Fallbacks: define placeholders so the rest of the script can run
        load_model = None
        def img_to_array(x):
            # best-effort conversion for small test images (used only when model present)
            return np.array(x)

# ─── Load Model (guarded) ────────────────────────────────────────
model = None
if load_model is not None:
    try:
        model = load_model("facial_EmotionClassifiers.h5")
        # compile is optional but keeps compatibility with older code
        try:
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        except Exception:
            pass
    except Exception as e:
        print("Warning: failed to load model 'facial_EmotionClassifiers.h5' (prediction disabled).", e)
        model = None
else:
    print("Keras/TensorFlow not available - emotion prediction disabled.")

# Try to import MediaPipe for higher-accuracy face keypoints (optional)
mediapipe_available = False
face_detection = None
try:
    import mediapipe as mp
    mp_face_detection = mp.solutions.face_detection
    mp_draw = mp.solutions.drawing_utils
    face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    mediapipe_available = True
except Exception:
    mediapipe_available = False

# By default use mediapipe placement if available, otherwise Haar-eye placement
use_mediapipe = mediapipe_available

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
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# ─── Face Recognition (known friends) ─────────────────────────────
face_recognizer = None
recognizer_backend = None  # 'opencv' or 'face_recognition'
label_names = {}
known_faces_dir = os.path.join(os.path.dirname(__file__), 'known_faces')

# Simple announcement throttles
last_announced_person = {}  # name -> timestamp
last_announced_animal = {}  # label -> timestamp
ANNOUNCE_COOLDOWN = 5.0  # seconds between voice announcements per identity/animal


def prepare_face_recognizer():
    """Train or prepare a face recognizer from images in known_faces/<name>/*.jpg/png.
    Primary: OpenCV LBPH (requires opencv-contrib), fallback: face_recognition library.
    """
    global face_recognizer, label_names, recognizer_backend
    label_names = {}
    faces = []
    labels = []
    idx = 0
    if os.path.exists(known_faces_dir):
        for person in sorted(os.listdir(known_faces_dir)):
            pdir = os.path.join(known_faces_dir, person)
            if not os.path.isdir(pdir):
                continue
            found = False
            for pattern in ('*.jpg', '*.jpeg', '*.png'):
                for imgf in glob.glob(os.path.join(pdir, pattern)):
                    img = cv2.imread(imgf, cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    # try detect face in image; if none, use whole image
                    rects = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=4)
                    if len(rects) > 0:
                        x, y, w, h = rects[0]
                        face_roi = img[y:y+h, x:x+w]
                    else:
                        face_roi = img
                    try:
                        face_resized = cv2.resize(face_roi, (200, 200))
                    except Exception:
                        continue
                    faces.append(face_resized)
                    labels.append(idx)
                    found = True
            if found:
                label_names[idx] = person
                idx += 1

    if len(faces) > 0:
        # try OpenCV LBPH first
        try:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.train(faces, np.array(labels))
            face_recognizer = recognizer
            recognizer_backend = 'opencv'
            print(f"Face recognizer trained ({len(label_names)} people) using OpenCV LBPH")
            return
        except Exception as e:
            print('OpenCV LBPH not available or failed:', e)

        # fallback: try face_recognition
        try:
            import face_recognition
            encodings = []
            names = []
            for lbl, person in label_names.items():
                pdir = os.path.join(known_faces_dir, person)
                for pattern in ('*.jpg', '*.jpeg', '*.png'):
                    for imgf in glob.glob(os.path.join(pdir, pattern)):
                        img = face_recognition.load_image_file(imgf)
                        locs = face_recognition.face_locations(img, model='hog')
                        if len(locs) == 0:
                            continue
                        enc = face_recognition.face_encodings(img, known_face_locations=locs)[0]
                        encodings.append(enc)
                        names.append(person)
            if len(encodings) > 0:
                face_recognizer = (encodings, names)
                recognizer_backend = 'face_recognition'
                print(f"Face recognizer prepared ({len(set(names))} people) using face_recognition")
                return
        except Exception as e:
            print('face_recognition fallback not available or failed:', e)

    print('No face recognizer prepared (place training images under known_faces/<name>/)')


# ─── Animal detector (MobileNet-SSD, optional) ─────────────────────
animal_net = None
animal_classes = []
def init_animal_detector():
    global animal_net, animal_classes
    proto = os.path.join(os.path.dirname(__file__), 'models', 'MobileNetSSD_deploy.prototxt')
    model = os.path.join(os.path.dirname(__file__), 'models', 'MobileNetSSD_deploy.caffemodel')
    if os.path.exists(proto) and os.path.exists(model):
        try:
            animal_net = cv2.dnn.readNetFromCaffe(proto, model)
            # standard MobileNet-SSD classes
            animal_classes = [
                'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
                'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
            ]
            print('Loaded MobileNet-SSD object detector for animals (models/...)')
        except Exception as e:
            print('Failed to load MobileNet-SSD detector:', e)
            animal_net = None
    else:
        # not available, skip
        animal_net = None


def detect_animals(frame, conf_thresh=0.5):
    """Return list of detections [{'label','conf','box':(x,y,w,h)}] for animals (dog/cat).
    Gracefully returns empty list if detector not available.
    """
    if animal_net is None:
        return []
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
    animal_net.setInput(blob)
    detections = animal_net.forward()
    results = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < conf_thresh:
            continue
        class_id = int(detections[0, 0, i, 1])
        label = animal_classes[class_id] if class_id < len(animal_classes) else str(class_id)
        # only keep common pet labels; you can extend this list
        if label not in ('dog', 'cat'):
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        results.append({'label': label, 'conf': conf, 'box': (max(0, x1), max(0, y1), max(0, x2 - x1), max(0, y2 - y1))})
    return results


# Prepare recognizer and detector at startup (non-blocking quick ops)
prepare_face_recognizer()
init_animal_detector()

# ─── Track Last Emotion ──────────────────────────────────────────
last_emotion = None
emotion_start_time = None
speak_delay = 3  # seconds

# ─── Filters / Stickers / Capture Setup ───────────────────────────
filter_names = [
    'None', 'Grayscale', 'Sepia', 'Sketch', 'Cartoon', 'Blur', 'Cool Tint', 'Warm Tint'
]
filter_index = 0
sticker_enabled = False
sticker_img = None
sticker_path = os.path.join(os.path.dirname(__file__), 'sticker.png')
if os.path.exists(sticker_path):
    sticker_img = cv2.imread(sticker_path, cv2.IMREAD_UNCHANGED)

captures_dir = os.path.join(os.path.dirname(__file__), 'captures')
os.makedirs(captures_dir, exist_ok=True)

# Load stickers from optional stickers/ folder (if present)
stickers_dir = os.path.join(os.path.dirname(__file__), 'stickers')
sticker_list = []
sticker_index = 0
if os.path.exists(stickers_dir):
    for name in sorted(os.listdir(stickers_dir)):
        if name.lower().endswith(('.png', '.jpg', '.jpeg')):
            p = os.path.join(stickers_dir, name)
            img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if img is not None:
                sticker_list.append((name, img))

# If we have a sticker folder, prefer the first sticker there over sticker.png
if len(sticker_list) > 0:
    sticker_img = sticker_list[sticker_index][1]

# UI / placement options
use_eye_placement = True
gui_buttons = []  # populated every frame with clickable areas and actions
current_category = 0

# Sticker strip / caching settings
STICK_THUMB_W = 80
STICK_THUMB_H = 80
cached_thumbs = []  # list of (name, thumb_bgr, original_image)
flat_stickers = []  # flattened list of (name, image)
sticker_page = 0
thumbs_per_page = 8
selected_sticker_idx = None

# Build sticker categories if stickers folder contains subfolders
sticker_categories = {}
category_names = []
if os.path.exists(stickers_dir):
    # look for subdirectories
    for entry in sorted(os.listdir(stickers_dir)):
        p = os.path.join(stickers_dir, entry)
        if os.path.isdir(p):
            imgs = []
            for name in sorted(os.listdir(p)):
                if name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img = cv2.imread(os.path.join(p, name), cv2.IMREAD_UNCHANGED)
                    if img is not None:
                        imgs.append((name, img))
            if imgs:
                sticker_categories[entry] = imgs
                category_names.append(entry)
    # if categories found, overwrite sticker_list with first category
    if len(category_names) > 0:
        # flatten into sticker_list for backward compatibility, but keep categories
        sticker_list = sticker_categories[category_names[0]][:]

# Build a flattened sticker list and cache thumbnails (to avoid resizing every frame)
def build_sticker_cache():
    global flat_stickers, cached_thumbs
    flat_stickers = []
    if len(category_names) > 0:
        for cat in category_names:
            for nm, im in sticker_categories.get(cat, []):
                flat_stickers.append((cat + '/' + nm, im))
    else:
        for nm, im in sticker_list:
            flat_stickers.append((nm, im))

    cached_thumbs = []
    for name, im in flat_stickers:
        try:
            src = im[:, :, :3] if im.ndim == 3 and im.shape[2] == 4 else im
            thumb = cv2.resize(src, (STICK_THUMB_W, STICK_THUMB_H), interpolation=cv2.INTER_AREA)
            cached_thumbs.append((name, thumb, im))
        except Exception:
            # placeholder empty thumb
            thumb = np.full((STICK_THUMB_H, STICK_THUMB_W, 3), 120, dtype=np.uint8)
            cached_thumbs.append((name, thumb, im))

build_sticker_cache()


def apply_sepia(frame):
    img = frame.copy().astype(np.float32)
    kernel = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]])
    sep = cv2.transform(img, kernel)
    sep = np.clip(sep, 0, 255).astype(np.uint8)
    return sep


def apply_sketch(frame):
    gray, _ = cv2.pencilSketch(frame, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return gray


def apply_cartoon(frame):
    # bilateral filter + edge mask
    img_color = cv2.bilateralFilter(frame, d=9, sigmaColor=75, sigmaSpace=75)
    img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    img_blur = cv2.medianBlur(img_gray, 7)
    edges = cv2.adaptiveThreshold(img_blur, 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 2)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cartoon = cv2.bitwise_and(img_color, edges)
    return cartoon


def apply_tint(frame, cool=True):
    overlay = np.full(frame.shape, (255, 200, 0) if cool else (0, 60, 120), dtype=np.uint8)
    alpha = 0.25
    return cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0)


def apply_filter(frame, idx):
    if idx == 0:
        return frame
    if idx == 1:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
    if idx == 2:
        return apply_sepia(frame)
    if idx == 3:
        # OpenCV sketch expects color input; pencilSketch returns tuple (dst, color)
        try:
            dst, _ = cv2.pencilSketch(frame, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
            return dst
        except Exception:
            return apply_sketch(frame)
    if idx == 4:
        return apply_cartoon(frame)
    if idx == 5:
        return cv2.GaussianBlur(frame, (15, 15), 0)
    if idx == 6:
        return apply_tint(frame, cool=True)
    if idx == 7:
        return apply_tint(frame, cool=False)
    return frame


def overlay_sticker(frame, sticker, x, y, w, h=None, mp_kp=None):
    # Resize sticker relative to face width
    try:
        if h is None:
            h = w
        if sticker is None:
            # draw simple sunglasses as fallback
            left = (x + int(w*0.15), y + int(w*0.25))
            right = (x + int(w*0.85), y + int(w*0.25))
            cv2.rectangle(frame, (left[0]-int(w*0.12), left[1]-int(w*0.06)), (left[0]+int(w*0.12), left[1]+int(w*0.06)), (0,0,0), -1)
            cv2.rectangle(frame, (right[0]-int(w*0.12), right[1]-int(w*0.06)), (right[0]+int(w*0.12), right[1]+int(w*0.06)), (0,0,0), -1)
            cv2.line(frame, (left[0]+int(w*0.12), left[1]), (right[0]-int(w*0.12), right[1]), (0,0,0), 6)
            return frame

        sh, sw = sticker.shape[:2]
        scale = w / sw * 1.2
        new_w = int(sw * scale)
        new_h = int(sh * scale)
        sticker_resized = cv2.resize(sticker, (new_w, new_h), interpolation=cv2.INTER_AREA)
        # compute top-left
        tx = x + w//2 - new_w//2
        ty = y - new_h//2

        # If eye/face placement requested, adjust tx, ty
        try:
            # Prefer MediaPipe keypoints if requested and provided
            if use_mediapipe and mp_kp is not None:
                # mp face detection keypoints: 0=right_eye,1=left_eye,2=nose
                if 0 in mp_kp and 1 in mp_kp:
                    rx, ry = mp_kp[0]
                    lx, ly = mp_kp[1]
                    cx = int((rx + lx) / 2)
                    cy = int((ry + ly) / 2)
                    tx = cx - new_w // 2
                    ty = cy - int(new_h * 0.6)
                elif 2 in mp_kp:
                    nx, ny = mp_kp[2]
                    tx = nx - new_w // 2
                    ty = ny - int(new_h * 0.5)
            # Fallback to Haar-eye placement when mediapipe not used
            elif use_eye_placement:
                face_roi = frame[y:y + h, x:x + w]
                if face_roi is not None and face_roi.size != 0:
                    gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                    eyes = eye_cascade.detectMultiScale(gray_roi, scaleFactor=1.1, minNeighbors=4)
                    if len(eyes) >= 1:
                        centers = []
                        for (ex, ey, ew, eh) in eyes[:2]:
                            centers.append((x + ex + ew//2, y + ey + eh//2))
                        if len(centers) == 1:
                            cx, cy = centers[0]
                        else:
                            cx = int((centers[0][0] + centers[1][0]) / 2)
                            cy = int((centers[0][1] + centers[1][1]) / 2)
                        # place sticker centered just above the eye center
                        tx = cx - new_w // 2
                        ty = cy - int(new_h * 0.6)
        except Exception:
            pass
        # blend if sticker has alpha
        if sticker_resized.shape[2] == 4:
            alpha_s = sticker_resized[:, :, 3] / 255.0
            alpha_l = 1.0 - alpha_s
            for c in range(0, 3):
                y1 = max(0, ty)
                y2 = min(frame.shape[0], ty + new_h)
                x1 = max(0, tx)
                x2 = min(frame.shape[1], tx + new_w)
                s_y1 = y1 - ty if ty < 0 else 0
                s_x1 = x1 - tx if tx < 0 else 0
                s_y2 = s_y1 + (y2 - y1)
                s_x2 = s_x1 + (x2 - x1)
                if y1 >= y2 or x1 >= x2:
                    continue
                frame[y1:y2, x1:x2, c] = (alpha_s[s_y1:s_y2, s_x1:s_x2] * sticker_resized[s_y1:s_y2, s_x1:s_x2, c] +
                                          alpha_l[s_y1:s_y2, s_x1:s_x2] * frame[y1:y2, x1:x2, c]).astype(np.uint8)
        else:
            # no alpha channel: simple copy with bounds
            y1 = max(0, ty)
            y2 = min(frame.shape[0], ty + new_h)
            x1 = max(0, tx)
            x2 = min(frame.shape[1], tx + new_w)
            s_y1 = y1 - ty if ty < 0 else 0
            s_x1 = x1 - tx if tx < 0 else 0
            s_y2 = s_y1 + (y2 - y1)
            s_x2 = s_x1 + (x2 - x1)
            if y1 < y2 and x1 < x2:
                frame[y1:y2, x1:x2] = sticker_resized[s_y1:s_y2, s_x1:s_x2]
        return frame
    except Exception:
        return frame


def shutter_animation(window_name, frame, duration=0.25):
    # Simple white flash: fade in then fade out
    steps = 6
    delay = duration / (steps * 2)
    overlay = np.full(frame.shape, 255, dtype=np.uint8)
    for i in range(steps):
        alpha = (i + 1) / steps
        show = cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0)
        cv2.imshow(window_name, show)
        cv2.waitKey(int(delay * 1000))
    for i in range(steps):
        alpha = 1 - ((i + 1) / steps)
        show = cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0)
        cv2.imshow(window_name, show)
        cv2.waitKey(int(delay * 1000))


# Mouse / GUI helpers
clicked_point = None
mouse_pos = None


def point_in_rect(pt, rect):
    x, y = pt
    rx, ry, rw, rh = rect
    return rx <= x <= rx + rw and ry <= y <= ry + rh


def mouse_callback(event, x, y, flags, param):
    global clicked_point
    global mouse_pos
    mouse_pos = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)


cv2.namedWindow('Emotion Camera')
cv2.setMouseCallback('Emotion Camera', mouse_callback)

# Resize the window to 60% of the system screen size (Windows)
try:
    user32 = ctypes.windll.user32
    screen_w = user32.GetSystemMetrics(0)
    screen_h = user32.GetSystemMetrics(1)
    win_w = int(screen_w * 0.6)
    win_h = int(screen_h * 0.6)
    cv2.namedWindow('Emotion Camera', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Emotion Camera', win_w, win_h)
except Exception:
    pass


def draw_gui_sidebar(frame):
    """Draw filter icons and sticker thumbnails on the right side as clickable UI."""
    h, w = frame.shape[:2]
    sidebar_w = 180
    sidebar_x = w - sidebar_w
    # dark sidebar
    cv2.rectangle(frame, (sidebar_x, 0), (w, h), (30, 30, 30), -1)
    x = sidebar_x + 10
    y = 10
    btn_h = 50
    # draw category tabs if present
    if len(category_names) > 0:
        tab_x = sidebar_x + 6
        tab_y = 6
        tab_h = 28
        tab_w = (sidebar_w - 20) // max(1, len(category_names))
        for i, cat in enumerate(category_names):
            rx = tab_x + i * tab_w
            color = (80, 80, 120) if i == current_category else (60, 60, 60)
            cv2.rectangle(frame, (rx, tab_y), (rx + tab_w - 4, tab_y + tab_h), color, -1)
            cv2.putText(frame, cat, (rx + 6, tab_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220,220,220), 1)
            gui_buttons.append(('category', i, (rx, tab_y, tab_w - 4, tab_h)))
        y += tab_h + 8
    # draw filter buttons
    cv2.putText(frame, 'Filters', (x, y+12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
    y += 25
    for i, name in enumerate(filter_names):
        rect = (x, y, sidebar_w - 20, btn_h - 6)
        color = (50, 140, 50) if i == filter_index else (60, 60, 60)
        cv2.rectangle(frame, (rect[0], rect[1]), (rect[0]+rect[2], rect[1]+rect[3]), color, -1)
        cv2.putText(frame, name, (rect[0]+8, rect[1]+28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        gui_buttons.append(('filter', i, rect))
        y += btn_h
    y += 8
    # draw eye-placement toggle
    eye_rect = (x, y, sidebar_w - 20, 32)
    eye_color = (90, 160, 220) if use_eye_placement else (80, 80, 80)
    cv2.rectangle(frame, (eye_rect[0], eye_rect[1]), (eye_rect[0]+eye_rect[2], eye_rect[1]+eye_rect[3]), eye_color, -1)
    cv2.putText(frame, f"Eye placement: {'On' if use_eye_placement else 'Off'}", (eye_rect[0]+8, eye_rect[1]+22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20,20,20), 1)
    gui_buttons.append(('eye_toggle', None, eye_rect))
    y += eye_rect[3] + 8
    # mediapipe toggle (if available)
    mp_rect = (x, y, sidebar_w - 20, 32)
    mp_color = (90, 160, 220) if use_mediapipe else (80, 80, 80)
    cv2.rectangle(frame, (mp_rect[0], mp_rect[1]), (mp_rect[0]+mp_rect[2], mp_rect[1]+mp_rect[3]), mp_color, -1)
    cv2.putText(frame, f"MP placement: {'On' if use_mediapipe else 'Off'}", (mp_rect[0]+8, mp_rect[1]+22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20,20,20), 1)
    gui_buttons.append(('mp_toggle', None, mp_rect))
    y += mp_rect[3] + 8
    # Draw close X button at top-right corner of sidebar
    x_btn = frame.shape[1] - 28
    y_btn = 6
    cv2.rectangle(frame, (x_btn, y_btn), (x_btn+22, y_btn+22), (80, 40, 40), -1)
    cv2.putText(frame, 'X', (x_btn+6, y_btn+18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 2)
    gui_buttons.append(('close', None, (x_btn, y_btn, 22, 22)))
    # Stickers are shown in a bottom strip (handled separately) - sidebar only lists filters and toggles
    # return sidebar rect for hit-testing
    return (sidebar_x, 0, sidebar_w, h)


def draw_sticker_strip(frame):
    """Draw a bottom sticker strip using cached thumbnails and return list of button rects."""
    h, w = frame.shape[:2]
    strip_h = STICK_THUMB_H + 20
    strip_y = h - strip_h
    # translucent background for strip
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, strip_y), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # pagination
    total = len(cached_thumbs)
    pages = max(1, (total + thumbs_per_page - 1) // thumbs_per_page)
    global sticker_page
    page = sticker_page % pages
    start = page * thumbs_per_page
    end = min(total, start + thumbs_per_page)

    gap = 12
    margin_x = 12
    x = margin_x
    y = strip_y + 10
    btns = []
    for i in range(start, end):
        name, thumb, orig = cached_thumbs[i]
        tx = x
        ty = y
        tw = STICK_THUMB_W
        th = STICK_THUMB_H
        # draw thumb background
        cv2.rectangle(frame, (tx-2, ty-2), (tx+tw+2, ty+th+2), (200,200,200) if selected_sticker_idx == i else (100,100,100), -1)
        try:
            frame[ty:ty+th, tx:tx+tw] = thumb
        except Exception:
            pass
        # label small
        cv2.rectangle(frame, (tx, ty+th), (tx+tw, ty+th+14), (30,30,30), -1)
        cv2.putText(frame, str(i+1), (tx+4, ty+th+11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220,220,220), 1)
        btns.append(('sticker', i, (tx, ty, tw, th)))
        x += tw + gap

    # draw pagination controls
    px = w - 100
    py = strip_y + 10
    cv2.putText(frame, f"Page {page+1}/{pages}", (px, py + STICK_THUMB_H//2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1)
    # left arrow
    left_rect = (w - 180, py, 28, STICK_THUMB_H)
    right_rect = (w - 140, py, 28, STICK_THUMB_H)
    cv2.rectangle(frame, (left_rect[0], left_rect[1]), (left_rect[0]+left_rect[2], left_rect[1]+left_rect[3]), (90,90,90), -1)
    cv2.putText(frame, '<', (left_rect[0]+6, left_rect[1]+STICK_THUMB_H//2+6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220,220,220), 2)
    cv2.rectangle(frame, (right_rect[0], right_rect[1]), (right_rect[0]+right_rect[2], right_rect[1]+right_rect[3]), (90,90,90), -1)
    cv2.putText(frame, '>', (right_rect[0]+6, right_rect[1]+STICK_THUMB_H//2+6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220,220,220), 2)
    btns.append(('page_prev', None, left_rect))
    btns.append(('page_next', None, right_rect))

    return btns

# ─── Start Camera ────────────────────────────────────────────────
# Command-line argument: allow loading a single image instead of camera
parser = argparse.ArgumentParser(description='Emotion camera with selectable filters and capture')
parser.add_argument('--image', '-i', help='Path to an image file to show instead of camera', default=None)
args = parser.parse_args()

# If an image path was provided and exists, we'll display that single image
static_image = None
if args.image:
    if os.path.exists(args.image):
        static_image = cv2.imread(args.image)
        if static_image is None:
            print('Failed to load image:', args.image)
    else:
        print('Image path does not exist:', args.image)

cap = cv2.VideoCapture(0) if static_image is None else None

# simple FPS estimator (more reliable than camera-reported FPS)
prev_time = time.time()
fps = 0.0
fps_alpha = 0.15  # smoothing


while True:
    if static_image is None:
        ret, frame = cap.read()
        if not ret:
            print('Failed to read from camera')
            break
    else:
        frame = static_image.copy()

    # Keep an original copy for detection and processing
    orig = frame.copy()
    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)

    # Build a list of detected faces. When MediaPipe is enabled, prefer MP detections
    detected_faces = []  # list of dicts: {'box':(x,y,w,h), 'mp_kp':{idx:(x,y)}}
    if use_mediapipe and mediapipe_available:
        try:
            rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
            results = face_detection.process(rgb)
            if results and results.detections:
                for d in results.detections:
                    bbox = d.location_data.relative_bounding_box
                    x = int(max(0, bbox.xmin) * orig.shape[1])
                    y = int(max(0, bbox.ymin) * orig.shape[0])
                    w = int(bbox.width * orig.shape[1])
                    h = int(bbox.height * orig.shape[0])
                    # clamp
                    x = max(0, min(x, orig.shape[1]-1))
                    y = max(0, min(y, orig.shape[0]-1))
                    w = max(1, min(w, orig.shape[1]-x))
                    h = max(1, min(h, orig.shape[0]-y))
                    mp_kp = {}
                    if d.location_data and d.location_data.relative_keypoints:
                        for idx, kp in enumerate(d.location_data.relative_keypoints):
                            mp_kp[idx] = (int(kp.x * orig.shape[1]), int(kp.y * orig.shape[0]))
                    detected_faces.append({'box': (x, y, w, h), 'mp_kp': mp_kp})
        except Exception:
            detected_faces = []
    else:
        try:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
            for (x, y, w, h) in faces:
                detected_faces.append({'box': (x, y, w, h), 'mp_kp': None})
        except Exception:
            detected_faces = []

    # --- Face recognition: try to identify known friends per detected face ---
    if len(detected_faces) > 0 and face_recognizer is not None:
        for face in detected_faces:
            x, y, w, h = face['box']
            name = None
            conf = None
            try:
                roi_gray = gray[y:y+h, x:x+w]
                if recognizer_backend == 'opencv':
                    face_img = cv2.resize(roi_gray, (200, 200))
                    label_id, confidence = face_recognizer.predict(face_img)
                    # lower confidence is better for LBPH; map threshold empirically
                    if confidence < 80:
                        name = label_names.get(label_id, None)
                        conf = confidence
                elif recognizer_backend == 'face_recognition':
                    import face_recognition
                    # compute encoding and compare
                    rgb_face = cv2.cvtColor(orig[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
                    locs = face_recognition.face_locations(rgb_face, model='hog')
                    if len(locs) > 0:
                        enc = face_recognition.face_encodings(rgb_face, known_face_locations=locs)[0]
                        encodings, names = face_recognizer
                        matches = face_recognition.compare_faces(encodings, enc, tolerance=0.5)
                        if True in matches:
                            first = matches.index(True)
                            name = names[first]
            except Exception:
                name = None
            # attach recognition result for later overlay/use
            face['name'] = name
            face['rec_conf'] = conf

    # --- Animal detection (optional MobileNet-SSD) ---
    animal_detections = []
    try:
        animal_detections = detect_animals(orig, conf_thresh=0.5)
    except Exception:
        animal_detections = []

    # Work on a drawable copy
    draw = orig.copy()

    # Draw recognition labels for faces and announce if needed
    now_ts = time.time()
    for face in detected_faces:
        x, y, w, h = face['box']
        name = face.get('name')
        if name:
            # draw label and box in green
            cv2.rectangle(draw, (x, y), (x + w, y + h), (50, 220, 50), 2)
            cv2.putText(draw, f"{name}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 220, 50), 2)
            last = last_announced_person.get(name, 0)
            if now_ts - last > ANNOUNCE_COOLDOWN:
                try:
                    engine.say(f"{name} detected")
                    engine.runAndWait()
                except Exception:
                    pass
                last_announced_person[name] = now_ts
        else:
            # unknown face box (light blue)
            cv2.rectangle(draw, (x, y), (x + w, y + h), (200, 200, 50), 2)
    # Draw animal detections and announce (after draw exists)
    for det in animal_detections:
        lbl = det.get('label')
        conf = det.get('conf', 0)
        ax, ay, aw, ah = det.get('box', (0,0,0,0))
        # draw box and label
        cv2.rectangle(draw, (ax, ay), (ax+aw, ay+ah), (200, 80, 80), 2)
        cv2.putText(draw, f"{lbl} {int(conf*100)}%", (ax, ay - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 80, 80), 2)
        last = last_announced_animal.get(lbl, 0)
        if time.time() - last > ANNOUNCE_COOLDOWN:
            try:
                engine.say(f"{lbl} detected")
                engine.runAndWait()
            except Exception:
                pass
            last_announced_animal[lbl] = time.time()
    # Emotion prediction: run per detected face (if model is available)
    if len(detected_faces) > 0 and model is not None:
        # If there is exactly one face, preserve the existing voice/countdown behavior
        single_face_mode = (len(detected_faces) == 1)
        for face in detected_faces:
            x, y, w, h = face['box']
            # Draw face box
            cv2.rectangle(draw, (x, y), (x + w, y + h), (0, 255, 255), 2)
            try:
                roi_gray = gray[y:y + h, x:x + w]
                roi = cv2.resize(roi_gray, (48, 48))
                roi = roi.astype("float") / 255.0
                roi = img_to_array(roi)
                roi = np.expand_dims(roi, axis=0)

                preds = model.predict(roi, verbose=0)[0]
                label_idx = np.argmax(preds)
                label = emotion_labels[label_idx]
                confidence = preds[label_idx] * 100

                # Draw emotion text
                text = f"{emotion_emojis[label_idx]} {label} ({confidence:.1f}%)"
                cv2.putText(draw, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                # Draw probability bar
                bar_x = x + w + 10
                bar_y = y
                for i, (emo, prob) in enumerate(zip(emotion_labels, preds)):
                    bar_length = int(prob * 100)
                    cv2.rectangle(draw, (bar_x, bar_y + i*20), (bar_x + bar_length, bar_y + 15 + i*20), (0, 255, 0), -1)
                    cv2.putText(draw, f"{emo} {int(prob*100)}%", (bar_x + 105, bar_y + 13 + i*20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

                # Voice logic only for single-face mode
                if single_face_mode:
                    if label == last_emotion and emotion_start_time is not None:
                        elapsed = time.time() - emotion_start_time
                        remaining = speak_delay - elapsed
                        if remaining > 0:
                            center = (x + w // 2, y - 40)
                            radius = 20
                            cv2.circle(draw, center, radius, (0, 200, 255), 3)
                            cv2.putText(draw, str(int(np.ceil(remaining))), (center[0] - 8, center[1] + 8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 3)
                        else:
                            engine.say(emotion_quotes.get(label, ""))
                            engine.runAndWait()
                            last_emotion = None
                            emotion_start_time = None
                    else:
                        last_emotion = label
                        emotion_start_time = time.time()
            except Exception:
                # If prediction failed for any reason, skip predictive UI but keep face box
                last_emotion = None
                emotion_start_time = None
    else:
        # No model or no faces: clear voice state
        last_emotion = None
        emotion_start_time = None

    # Apply selected filter to the drawable frame
    filtered = apply_filter(draw, filter_index)
    # If filter returned a single channel image, convert to BGR for overlays and display
    if len(filtered.shape) == 2:
        filtered = cv2.cvtColor(filtered, cv2.COLOR_GRAY2BGR)

    # Overlay sticker if enabled (overlay on top-most filtered frame)
    if sticker_enabled and len(detected_faces) > 0:
        for face in detected_faces:
            x, y, w, h = face['box']
            mp_kp = face.get('mp_kp') if face.get('mp_kp') else None
            filtered = overlay_sticker(filtered, sticker_img, x, y, w, h, mp_kp=mp_kp)

    # Draw UI: current filter name and small help text
    cv2.putText(filtered, f"Filter: {filter_names[filter_index]}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)
    help_text = "n/p: next/prev  s: toggle sticker  [: prev sticker  ]: next sticker  c: capture  q: quit"
    cv2.putText(filtered, help_text, (10, filtered.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    # Show sticker name if enabled
    if sticker_enabled:
        sticker_name = ''
        if len(sticker_list) > 0:
            sticker_name = sticker_list[sticker_index][0]
        elif os.path.exists(sticker_path):
            sticker_name = os.path.basename(sticker_path)
        if sticker_name:
            cv2.putText(filtered, f"Sticker: {sticker_name}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # Show FPS or IMAGE indicator
    if static_image is None and cap is not None:
        fps = cap.get(cv2.CAP_PROP_FPS)
        try:
            cv2.putText(filtered, f"FPS: {int(fps)}", (filtered.shape[1]-120, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
        except Exception:
            pass
    else:
        cv2.putText(filtered, "IMAGE", (filtered.shape[1]-80, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    # Draw and handle GUI sidebar BEFORE showing the frame so icons are visible
    gui_buttons.clear()
    sidebar = draw_gui_sidebar(filtered)
    # Draw bottom sticker strip and get its buttons
    strip_buttons = draw_sticker_strip(filtered)
    for b in strip_buttons:
        gui_buttons.append(b)
    # If a click happened, check buttons
    if clicked_point is not None:
        pt = clicked_point
        for kind, idx, rect in gui_buttons:
            if point_in_rect(pt, rect):
                if kind == 'filter':
                    filter_index = idx
                elif kind == 'sticker':
                    # select sticker from cached thumbs
                    if 0 <= idx < len(cached_thumbs):
                        selected_sticker_idx = idx
                        sticker_img = cached_thumbs[idx][2]
                        sticker_enabled = True
                elif kind == 'category':
                    current_category = idx
                    # update sticker_list to show new category
                    sticker_list = sticker_categories.get(category_names[current_category], [])[:]
                elif kind == 'eye_toggle':
                    use_eye_placement = not use_eye_placement
                elif kind == 'mp_toggle':
                    # toggle mediapipe usage (only effective if mediapipe is available)
                    if mediapipe_available:
                        use_mediapipe = not use_mediapipe
                    else:
                        print('Mediapipe not installed; install "mediapipe" to enable higher-accuracy placement')
                elif kind == 'close':
                    # emulate pressing q to quit
                    cap.release() if cap is not None else None
                    cv2.destroyAllWindows()
                    raise SystemExit(0)
                elif kind == 'page_prev':
                    # prev page
                    sticker_page = max(0, sticker_page - 1)
                elif kind == 'page_next':
                    # next page (clamped)
                    total = len(cached_thumbs)
                    pages = max(1, (total + thumbs_per_page - 1) // thumbs_per_page)
                    sticker_page = min(pages - 1, sticker_page + 1)
                break
        clicked_point = None

    # Hover preview: if mouse is over a thumbnail, draw a larger preview
    if mouse_pos is not None:
        for kind, idx, rect in gui_buttons:
            if kind == 'sticker' and point_in_rect(mouse_pos, rect):
                # find the sticker image for this idx in current flat
                flat = []
                if len(category_names) > 0:
                    cat = category_names[current_category]
                    for nm, im in sticker_categories.get(cat, []):
                        flat.append((cat + '/' + nm, im))
                else:
                    for nm, im in sticker_list:
                        flat.append((nm, im))
                if idx < len(flat):
                    _, im = flat[idx]
                    # show preview at left-top of sidebar area
                    try:
                        ph = 160
                        pw = int(im.shape[1] * (ph / im.shape[0])) if im.shape[0] != 0 else 120
                        preview = cv2.resize(im[:, :, :3] if im.shape[2] == 4 else im, (pw, ph), interpolation=cv2.INTER_AREA)
                        px = frame.shape[1] - 180 - pw - 12
                        py = 20
                        cv2.rectangle(frame, (px-2, py-2), (px+pw+2, py+ph+2), (220,220,220), -1)
                        frame[py:py+ph, px:px+pw] = preview
                    except Exception:
                        pass
                break

    # update FPS estimator
    now = time.time()
    dt = now - prev_time
    prev_time = now
    if dt > 0:
        inst_fps = 1.0 / dt
        fps = (1 - fps_alpha) * fps + fps_alpha * inst_fps
    try:
        cv2.putText(filtered, f"FPS: {fps:.1f}", (filtered.shape[1]-120, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    except Exception:
        pass
    cv2.imshow('Emotion Camera', filtered)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break
    elif key == ord('n'):
        filter_index = (filter_index + 1) % len(filter_names)
    elif key == ord('p'):
        filter_index = (filter_index - 1) % len(filter_names)
    elif key == ord('s'):
        sticker_enabled = not sticker_enabled
    elif key == ord(']'):
        # next sticker
        if len(sticker_list) > 0:
            sticker_index = (sticker_index + 1) % len(sticker_list)
            sticker_img = sticker_list[sticker_index][1]
    elif key == ord('['):
        # previous sticker
        if len(sticker_list) > 0:
            sticker_index = (sticker_index - 1) % len(sticker_list)
            sticker_img = sticker_list[sticker_index][1]
    elif key == ord('c'):
        # save current filtered frame with shutter animation
        shutter_animation('Emotion Camera', filtered)
        fname = os.path.join(captures_dir, f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        cv2.imwrite(fname, filtered)
        print('Saved capture to', fname)

cap.release() if cap is not None else None
cv2.destroyAllWindows()

cap.release()
cv2.destroyAllWindows()
