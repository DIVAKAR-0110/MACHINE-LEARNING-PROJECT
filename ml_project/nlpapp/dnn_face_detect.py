import cv2
import numpy as np
import os
import sys

# Local file names
proto_path = "deploy.prototxt"
model_path = "res10_300x300_ssd_iter_140000_fp16.caffemodel"

# Check if files exist
if not os.path.exists(proto_path):
    print(f"ERROR: {proto_path} not found. Please download and place here.")
    sys.exit()

if not os.path.exists(model_path):
    print(f"ERROR: {model_path} not found. Please download and place here.")
    sys.exit()

# Load model from local
net = cv2.dnn.readNetFromCaffe(proto_path, model_path)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Cannot open camera")
    sys.exit()

print("Running DNN face detection. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                 (104.0, 177.0, 123.0))

    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.7:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x, y, x2, y2) = box.astype("int")
            cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("DNN Face Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
