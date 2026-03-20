"""Classification models: ResNet50, EfficientNetB0, MobileNetV2."""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50, EfficientNetB0, MobileNetV2

from src.config import IMG_SHAPE, NUM_CLASSES, LEARNING_RATE


def build_classifier(backbone="resnet50", num_classes=NUM_CLASSES, input_shape=IMG_SHAPE):
    """Build a transfer-learning classifier with the specified backbone."""
    backbones = {
        "resnet50": (ResNet50, tf.keras.applications.resnet50.preprocess_input),
        "efficientnet": (EfficientNetB0, tf.keras.applications.efficientnet.preprocess_input),
        "mobilenet": (MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input),
    }

    if backbone not in backbones:
        raise ValueError(f"Unsupported backbone: {backbone}. Choose from {list(backbones.keys())}")

    base_cls, preprocess_fn = backbones[backbone]

    inputs = layers.Input(shape=input_shape)
    x = layers.Lambda(lambda img: preprocess_fn(img * 255.0))(inputs)

    base_model = base_cls(weights="imagenet", include_top=False, input_shape=input_shape)
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs, name=f"skin_cancer_{backbone}")
    return model, base_model


def compile_model(model, learning_rate=LEARNING_RATE):
    """Compile model with Adam optimizer and categorical crossentropy."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def unfreeze_and_finetune(model, base_model, num_layers_to_unfreeze=20,
                          learning_rate=1e-5):
    """Unfreeze top layers of base model for fine-tuning."""
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_callbacks(model_name, patience=5):
    """Return standard training callbacks."""
    from src.config import CLASSIFICATION_MODEL_DIR
    import os

    os.makedirs(CLASSIFICATION_MODEL_DIR, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=3, min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(CLASSIFICATION_MODEL_DIR, f"{model_name}_best.keras"),
            monitor="val_accuracy", save_best_only=True
        ),
    ]
