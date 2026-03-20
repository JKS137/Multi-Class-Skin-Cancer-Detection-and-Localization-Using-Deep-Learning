# Multi-Class Skin Cancer Detection and Localization Using Deep Learning

Automated deep learning system for classifying and localizing skin lesions in dermoscopic images.

## Features

- **Image Preprocessing**: Hair removal, noise reduction (Bilateral/Gaussian/Median), CLAHE contrast enhancement, normalization
- **Multi-Class Classification**: 7-class skin lesion classification using transfer learning
  - ResNet50, EfficientNetB0, MobileNetV2
  - Two-phase training: frozen backbone + fine-tuning
- **Object Detection**: YOLOv8-based lesion localization with bounding boxes
- **Grad-CAM Visualization**: Interpretable predictions showing model attention
- **GUI Interface**: Gradio web app for uploading images and getting predictions
- **Evaluation**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC Curves

## Supported Lesion Types (HAM10000)

| Abbreviation | Full Name |
|---|---|
| akiec | Actinic Keratoses |
| bcc | Basal Cell Carcinoma |
| bkl | Benign Keratosis |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic Nevi |
| vasc | Vascular Lesions |

## Project Structure

```
├── data/
│   ├── raw/                    # HAM10000 dataset (download separately)
│   └── processed/              # YOLO-format dataset
├── models/
│   ├── classification/         # Saved Keras models
│   └── detection/              # YOLO weights
├── notebooks/
│   └── skin_cancer_detection.ipynb   # Main notebook (full pipeline)
├── results/
│   ├── plots/                  # Generated visualizations
│   └── metrics/                # Evaluation CSVs
├── src/
│   ├── config.py               # Central configuration
│   ├── preprocessing.py        # Image preprocessing pipeline
│   ├── data_loader.py          # Dataset loading and augmentation
│   ├── classification_models.py # CNN classification models
│   ├── detection.py            # YOLOv8 object detection
│   ├── evaluation.py           # Metrics and plotting
│   ├── gradcam.py              # Grad-CAM visualization
│   └── gui_app.py              # Gradio GUI application
├── requirements.txt
└── README.md
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

Download the HAM10000 dataset from one of:
- https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
- https://www.isic-archive.com/

Place the following in `data/raw/`:
- `HAM10000_metadata.csv`
- `HAM10000_images_part_1/`
- `HAM10000_images_part_2/`

### 3. Run the Notebook

Open `notebooks/skin_cancer_detection.ipynb` in Jupyter Notebook or Google Colab and run all cells sequentially.

### 4. Launch GUI

After training, launch the web interface:

```bash
python -m src.gui_app
```

## Tools & Technologies

- **Languages**: Python
- **Frameworks**: TensorFlow/Keras, PyTorch, OpenCV, Scikit-learn
- **Models**: ResNet50, EfficientNetB0, MobileNetV2, YOLOv8
- **GUI**: Gradio
- **Dataset**: HAM10000 (ISIC Archive)
