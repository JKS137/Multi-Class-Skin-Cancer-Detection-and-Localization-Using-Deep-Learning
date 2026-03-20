"""Object detection for skin lesion localization using YOLOv8 (ultralytics)."""

import os
import cv2
import numpy as np
from pathlib import Path

from src.config import (
    DETECTION_MODEL_DIR, DATA_RAW_DIR, DATA_PROCESSED_DIR,
    CLASS_ABBREVS, YOLO_IMG_SIZE, YOLO_EPOCHS, YOLO_BATCH_SIZE
)


def prepare_yolo_dataset(metadata_df, data_dir=None, output_dir=None):
    """
    Prepare YOLO-format dataset from HAM10000 images.

    Since HAM10000 doesn't have bounding-box annotations, we generate
    pseudo-bounding boxes using segmentation masks or full-image labels.
    """
    if data_dir is None:
        data_dir = DATA_RAW_DIR
    if output_dir is None:
        output_dir = os.path.join(DATA_PROCESSED_DIR, "yolo_dataset")

    for split in ["train", "val"]:
        os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "labels"), exist_ok=True)

    return output_dir


def generate_pseudo_bbox(image):
    """
    Generate pseudo bounding box for a lesion using thresholding.
    Returns normalized (x_center, y_center, width, height).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        h, w = image.shape[:2]
        return 0.5, 0.5, 0.8, 0.8

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    img_h, img_w = image.shape[:2]

    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    norm_w = w / img_w
    norm_h = h / img_h

    return x_center, y_center, norm_w, norm_h


def create_yolo_yaml(output_dir, num_classes=len(CLASS_ABBREVS)):
    """Create YOLO dataset YAML configuration file."""
    yaml_content = f"""path: {output_dir}
train: train/images
val: val/images

nc: {num_classes}
names: {CLASS_ABBREVS}
"""
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    return yaml_path


def train_yolo(yaml_path, epochs=YOLO_EPOCHS, img_size=YOLO_IMG_SIZE,
               batch_size=YOLO_BATCH_SIZE):
    """Train YOLOv8 model for lesion detection."""
    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        project=DETECTION_MODEL_DIR,
        name="skin_lesion_yolo",
        exist_ok=True,
    )
    return model, results


def load_yolo_model(model_path=None):
    """Load a trained YOLO model."""
    from ultralytics import YOLO

    if model_path is None:
        model_path = os.path.join(
            DETECTION_MODEL_DIR, "skin_lesion_yolo", "weights", "best.pt"
        )
    return YOLO(model_path)


def detect_lesion(model, image):
    """Run lesion detection on a single image. Returns annotated image and results."""
    results = model(image, imgsz=YOLO_IMG_SIZE, conf=0.25)
    annotated = results[0].plot()
    boxes = results[0].boxes
    return annotated, boxes


def draw_detection_results(image, boxes, class_names=CLASS_ABBREVS):
    """Draw bounding boxes with labels on image."""
    img = image.copy()
    if boxes is None or len(boxes) == 0:
        return img

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = f"{class_names[cls_id]} {conf:.2f}"

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return img
