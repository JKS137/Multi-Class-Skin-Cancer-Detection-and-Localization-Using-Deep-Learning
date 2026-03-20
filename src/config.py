"""Central configuration for the skin cancer detection project."""

import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
CLASSIFICATION_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "classification")
DETECTION_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "detection")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")

# Dataset
NUM_CLASSES = 7
CLASS_NAMES = [
    "Actinic Keratoses (akiec)",
    "Basal Cell Carcinoma (bcc)",
    "Benign Keratosis (bkl)",
    "Dermatofibroma (df)",
    "Melanoma (mel)",
    "Melanocytic Nevi (nv)",
    "Vascular Lesions (vasc)",
]
CLASS_ABBREVS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# Image settings
IMG_SIZE = 224
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, 3)

# Training
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1
RANDOM_SEED = 42

# YOLO detection
YOLO_IMG_SIZE = 640
YOLO_EPOCHS = 50
YOLO_BATCH_SIZE = 16
