"""Data loading and augmentation for HAM10000 dataset."""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from PIL import Image
from tqdm import tqdm

from src.config import (
    DATA_RAW_DIR, IMG_SIZE, NUM_CLASSES, CLASS_ABBREVS,
    VALIDATION_SPLIT, TEST_SPLIT, RANDOM_SEED, BATCH_SIZE
)
from src.preprocessing import preprocess_pipeline


def load_ham10000_metadata(data_dir=None):
    """Load HAM10000 metadata CSV."""
    if data_dir is None:
        data_dir = DATA_RAW_DIR
    csv_path = os.path.join(data_dir, "HAM10000_metadata.csv")
    df = pd.read_csv(csv_path)
    df["label"] = df["dx"].map({abbrev: i for i, abbrev in enumerate(CLASS_ABBREVS)})
    return df


def find_image_path(image_id, data_dir=None):
    """Find image file path given image ID."""
    if data_dir is None:
        data_dir = DATA_RAW_DIR
    for folder in ["HAM10000_images_part_1", "HAM10000_images_part_2", "images", ""]:
        path = os.path.join(data_dir, folder, f"{image_id}.jpg")
        if os.path.exists(path):
            return path
    return None


def load_dataset(data_dir=None, target_size=IMG_SIZE, max_samples=None):
    """Load and preprocess the full HAM10000 dataset."""
    df = load_ham10000_metadata(data_dir)
    if max_samples:
        df = df.sample(n=min(max_samples, len(df)), random_state=RANDOM_SEED)

    images, labels = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading images"):
        img_path = find_image_path(row["image_id"], data_dir)
        if img_path is None:
            continue
        img = preprocess_pipeline(img_path, target_size=target_size)
        images.append(img)
        labels.append(row["label"])

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    return X, y, df


def split_dataset(X, y):
    """Split dataset into train, validation, and test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=VALIDATION_SPLIT, random_state=RANDOM_SEED, stratify=y_train
    )
    y_train_cat = to_categorical(y_train, NUM_CLASSES)
    y_val_cat = to_categorical(y_val, NUM_CLASSES)
    y_test_cat = to_categorical(y_test, NUM_CLASSES)
    return (X_train, y_train_cat), (X_val, y_val_cat), (X_test, y_test_cat)


def get_data_augmentation():
    """Return Keras data augmentation layer."""
    from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomZoom
    from tensorflow.keras import Sequential

    return Sequential([
        RandomFlip("horizontal_and_vertical"),
        RandomRotation(0.2),
        RandomZoom(0.2),
    ], name="data_augmentation")


def create_tf_dataset(X, y, batch_size=BATCH_SIZE, augment=False):
    """Create a tf.data.Dataset with optional augmentation."""
    import tensorflow as tf

    dataset = tf.data.Dataset.from_tensor_slices((X, y))
    dataset = dataset.shuffle(buffer_size=len(X), seed=RANDOM_SEED)

    if augment:
        aug = get_data_augmentation()
        dataset = dataset.map(
            lambda x, lbl: (aug(tf.expand_dims(x, 0))[0], lbl),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset
