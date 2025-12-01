import os
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import numpy as np
import json
from datetime import datetime

CONFIDENCE_THRESHOLD = 0.3

def draw_boxes(image_path, detections, output_image_path):
    with Image.open(image_path) as img:
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            label = det['label']
            conf = det['confidence']
            color = (255, 0, 0)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            text = f"{label} ({conf:.2f})"
            draw.text((x1, y1), text, fill=color, font=font)
        img.save(output_image_path)

def describe_environment(object_counts, avg_color_str):
    if not object_counts:
        return "No objects were detected in the image. The scene appears empty or unclear."
    dominant_object = max(object_counts, key=object_counts.get)
    total_objects = sum(object_counts.values())
    object_list = ', '.join([f"{count} {label}{'s' if count > 1 else ''}" for label, count in object_counts.items()])
    description = (f"This image shows a scene containing {total_objects} object{'s' if total_objects > 1 else ''}, "
                   f"primarily {object_list}. "
                   f"The most prominent object is '{dominant_object}', appearing {object_counts[dominant_object]} times. "
                   f"The overall color tone of the environment is {avg_color_str}, suggesting the lighting and background conditions.")
    return description

def run_detection(image_path):
    output_image_path = image_path.replace(".jpg", "_annotated.png").replace(".png", "_annotated.png")
    output_json_path = os.path.join(os.path.dirname(image_path), 'detection_results.json')

    if not os.path.isfile(image_path):
        return {"error": f"Image file not found at {image_path}"}

    with Image.open(image_path) as img:
        img_rgb = img.convert('RGB')
        np_img = np.array(img_rgb)
        avg_color = np_img.mean(axis=(0, 1))
        avg_color_str = f"RGB({int(avg_color[0])}, {int(avg_color[1])}, {int(avg_color[2])})"

    model = YOLO("yolov8n.pt")  # Check correct path to weights
    results = model(image_path)

    object_counts = {}
    object_colors = {}
    detections = []
    found_object = False

    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            found_object = True
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if conf < CONFIDENCE_THRESHOLD:
                    continue
                label = model.names[cls_id]
                object_counts[label] = object_counts.get(label, 0) + 1
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = xyxy
                with Image.open(image_path) as img:
                    crop = img.convert('RGB').crop((x1, y1, x2, y2))
                    crop_np = np.array(crop)
                    if crop_np.size > 0:
                        crop_avg = crop_np.mean(axis=(0, 1))
                        color_str = f"RGB({int(crop_avg[0])}, {int(crop_avg[1])}, {int(crop_avg[2])})"
                        object_colors[label] = color_str
                detections.append({
                    "label": label,
                    "confidence": conf,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "color": object_colors[label]
                })

    if found_object:
        draw_boxes(image_path, detections, output_image_path)

        results_dict = {
            "timestamp": datetime.now().isoformat(),
            "image": image_path,
            "environment_avg_color": avg_color_str,
            "environment_description": describe_environment(object_counts, avg_color_str),
            "objects": [
                {
                    "label": label,
                    "count": object_counts[label],
                    "color": object_colors.get(label, avg_color_str)
                } for label in object_counts
            ],
            "detections": detections
        }

        with open(output_json_path, "w") as f:
            json.dump(results_dict, f, indent=2)
        return {"results": results_dict, "annotated_image": output_image_path}
    else:
        return {"error": "No objects detected in the image."}
