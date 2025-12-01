from django.test import TestCase

# Create your tests here.
#import wikipedia

#print(wikipedia.summary(" (programming language)"))

#                   object detection

from ultralytics import YOLO
import cv2
import numpy as np
from collections import Counter

# Load YOLO model
model = YOLO("yolov8n.pt")

# Input image
input_image = "E:/nlp_django_project/pythonProject/ml_project/nlpapp/outputs/output5.png"
results = model(input_image, conf=0.25)

# Read image with OpenCV
img = cv2.imread(input_image)

def get_dominant_color(image, k=4):
    # Reshape image to pixels list
    pixels = image.reshape((-1, 3))
    pixels = np.float32(pixels)

    # KMeans clustering
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.2)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    # Count most common cluster
    counts = Counter(labels.flatten())
    dominant_color = centers[np.argmax(list(counts.values()))]
    return tuple(map(int, dominant_color))

def color_to_name(rgb):
    # Simple color mapping
    r, g, b = rgb
    if r > 150 and g < 80 and b < 80:
        return "Red"
    elif g > 150 and r < 80 and b < 80:
        return "Green"
    elif b > 150 and r < 80 and g < 80:
        return "Blue"
    elif r > 180 and g > 180 and b > 180:
        return "White"
    elif r < 50 and g < 50 and b < 50:
        return "Black"
    else:
        return f"RGB{rgb}"

for r in results:
    for box in r.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])  # bounding box
        roi = img[y1:y2, x1:x2]  # crop region of interest

        if label == "car":  # only analyze color for cars
            dom_color = get_dominant_color(roi)
            color_name = color_to_name(dom_color)
            print(f"Detected {label} ({conf:.2f}), Color: {color_name}")
        else:
            print(f"Detected {label} ({conf:.2f})")
