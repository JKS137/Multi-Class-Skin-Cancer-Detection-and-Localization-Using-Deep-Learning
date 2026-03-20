"""Grad-CAM visualization for interpreting model predictions."""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2

from src.config import CLASS_ABBREVS


def get_gradcam_heatmap(model, image, last_conv_layer_name=None, pred_index=None):
    """
    Generate Grad-CAM heatmap for a given image and model.

    Args:
        model: Trained Keras model.
        image: Preprocessed image array (H, W, 3), values in [0,1].
        last_conv_layer_name: Name of last conv layer. Auto-detected if None.
        pred_index: Class index to explain. Uses top prediction if None.
    """
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            if len(layer.output_shape) == 4:
                last_conv_layer_name = layer.name
                break
        if last_conv_layer_name is None:
            # Search inside nested model (transfer learning)
            for layer in model.layers:
                if hasattr(layer, "layers"):
                    for sub_layer in reversed(layer.layers):
                        if hasattr(sub_layer, "output_shape") and len(sub_layer.output_shape) == 4:
                            last_conv_layer_name = sub_layer.name
                            # Build grad model from nested base model
                            return _gradcam_nested(model, layer, sub_layer.name,
                                                   image, pred_index)

    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    img_tensor = tf.expand_dims(image, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_output = predictions[:, pred_index]

    grads = tape.gradient(class_output, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def _gradcam_nested(model, base_layer, conv_layer_name, image, pred_index):
    """Handle Grad-CAM for models with nested base models."""
    base_model = base_layer
    conv_output = base_model.get_layer(conv_layer_name).output

    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[conv_output, model.output]
    )

    img_tensor = tf.expand_dims(image, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_output = predictions[:, pred_index]

    grads = tape.gradient(class_output, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def overlay_gradcam(image, heatmap, alpha=0.4):
    """Overlay Grad-CAM heatmap on original image."""
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0

    if image.max() <= 1.0:
        overlay = image * (1 - alpha) + heatmap_colored * alpha
    else:
        overlay = (image / 255.0) * (1 - alpha) + heatmap_colored * alpha

    return np.clip(overlay, 0, 1)


def visualize_gradcam(model, image, class_names=CLASS_ABBREVS,
                      last_conv_layer_name=None, save_path=None):
    """Full Grad-CAM visualization: original, heatmap, overlay."""
    img_tensor = image if image.ndim == 3 else image[0]
    predictions = model.predict(np.expand_dims(img_tensor, axis=0), verbose=0)
    pred_class = np.argmax(predictions[0])
    pred_conf = predictions[0][pred_class]

    heatmap = get_gradcam_heatmap(model, img_tensor, last_conv_layer_name, pred_class)
    overlay = overlay_gradcam(img_tensor, heatmap)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img_tensor if img_tensor.max() <= 1 else img_tensor / 255.0)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(f"Prediction: {class_names[pred_class]} ({pred_conf:.2%})")
    axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()

    return pred_class, pred_conf, heatmap
