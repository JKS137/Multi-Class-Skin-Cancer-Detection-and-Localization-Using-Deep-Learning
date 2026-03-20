"""Gradio-based GUI for skin cancer classification and detection."""

import os
import numpy as np
import cv2
import gradio as gr
import tensorflow as tf
from PIL import Image

from src.config import (
    CLASS_NAMES, CLASS_ABBREVS, IMG_SIZE, CLASSIFICATION_MODEL_DIR, NUM_CLASSES
)
from src.preprocessing import preprocess_pipeline
from src.gradcam import get_gradcam_heatmap, overlay_gradcam


# Global model cache
_models = {}


def load_classification_model(backbone="efficientnet"):
    """Load a trained classification model."""
    if backbone in _models:
        return _models[backbone]

    model_path = os.path.join(CLASSIFICATION_MODEL_DIR, f"{backbone}_best.keras")
    if not os.path.exists(model_path):
        model_path = os.path.join(CLASSIFICATION_MODEL_DIR, f"skin_cancer_{backbone}.keras")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found for {backbone}. "
            f"Please train the model first using the notebook."
        )

    model = tf.keras.models.load_model(model_path)
    _models[backbone] = model
    return model


def predict_image(image, model_choice="efficientnet"):
    """Classify a skin lesion image and return predictions + Grad-CAM."""
    if image is None:
        return None, "Please upload an image.", None

    model = load_classification_model(model_choice)

    processed = preprocess_pipeline(image, target_size=IMG_SIZE)
    input_tensor = np.expand_dims(processed, axis=0)

    predictions = model.predict(input_tensor, verbose=0)[0]
    pred_class = np.argmax(predictions)
    confidence = predictions[pred_class]

    # Grad-CAM
    heatmap = get_gradcam_heatmap(model, processed, pred_index=pred_class)
    gradcam_overlay = overlay_gradcam(processed, heatmap)
    gradcam_image = (gradcam_overlay * 255).astype(np.uint8)

    # Format results
    result_text = f"**Prediction: {CLASS_NAMES[pred_class]}**\n"
    result_text += f"**Confidence: {confidence:.2%}**\n\n"
    result_text += "### All Class Probabilities:\n"
    sorted_indices = np.argsort(predictions)[::-1]
    for idx in sorted_indices:
        bar = "=" * int(predictions[idx] * 30)
        result_text += f"- {CLASS_ABBREVS[idx]}: {predictions[idx]:.4f} |{bar}\n"

    return gradcam_image, result_text, processed


def detect_lesion_gui(image):
    """Run YOLO detection on uploaded image."""
    if image is None:
        return None, "Please upload an image."

    try:
        from src.detection import load_yolo_model, detect_lesion
        model = load_yolo_model()
        annotated, boxes = detect_lesion(model, image)
        info = f"Detected {len(boxes)} lesion(s)" if boxes is not None else "No lesions detected"
        return annotated, info
    except FileNotFoundError:
        return None, "YOLO model not found. Please train the detection model first."
    except Exception as e:
        return None, f"Detection error: {str(e)}"


def create_gui():
    """Create and launch the Gradio interface."""
    with gr.Blocks(title="Skin Cancer Detection & Localization", theme=gr.themes.Soft()) as app:
        gr.Markdown("# Skin Cancer Detection & Localization System")
        gr.Markdown(
            "Upload a dermoscopic image to classify the skin lesion type "
            "and visualize the model's attention using Grad-CAM."
        )

        with gr.Tabs():
            # Classification Tab
            with gr.TabItem("Classification"):
                with gr.Row():
                    with gr.Column():
                        input_image = gr.Image(type="numpy", label="Upload Skin Image")
                        model_dropdown = gr.Dropdown(
                            choices=["resnet50", "efficientnet", "mobilenet"],
                            value="efficientnet",
                            label="Select Model"
                        )
                        classify_btn = gr.Button("Classify", variant="primary")
                    with gr.Column():
                        gradcam_output = gr.Image(label="Grad-CAM Visualization")
                        result_output = gr.Markdown(label="Results")

                classify_btn.click(
                    fn=predict_image,
                    inputs=[input_image, model_dropdown],
                    outputs=[gradcam_output, result_output, gr.State()],
                )

            # Detection Tab
            with gr.TabItem("Lesion Detection"):
                with gr.Row():
                    with gr.Column():
                        detect_input = gr.Image(type="numpy", label="Upload Skin Image")
                        detect_btn = gr.Button("Detect Lesions", variant="primary")
                    with gr.Column():
                        detect_output = gr.Image(label="Detection Result")
                        detect_info = gr.Markdown(label="Detection Info")

                detect_btn.click(
                    fn=detect_lesion_gui,
                    inputs=[detect_input],
                    outputs=[detect_output, detect_info],
                )

            # Info Tab
            with gr.TabItem("About"):
                gr.Markdown("""
## About This System

This system uses deep learning for multi-class skin cancer detection and localization.

### Supported Lesion Types:
- **akiec** - Actinic Keratoses
- **bcc** - Basal Cell Carcinoma
- **bkl** - Benign Keratosis
- **df** - Dermatofibroma
- **mel** - Melanoma
- **nv** - Melanocytic Nevi
- **vasc** - Vascular Lesions

### Models:
- **Classification**: ResNet50, EfficientNetB0, MobileNetV2 (transfer learning)
- **Detection**: YOLOv8 for lesion localization
- **Visualization**: Grad-CAM for model interpretability

### Dataset:
Trained on the HAM10000 dataset from ISIC Archive.
                """)

    return app


def launch():
    """Launch the GUI application."""
    app = create_gui()
    app.launch(share=False)


if __name__ == "__main__":
    launch()
