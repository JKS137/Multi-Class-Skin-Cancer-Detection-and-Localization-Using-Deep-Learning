"""Image preprocessing: noise removal, contrast enhancement, normalization."""

import cv2
import numpy as np
from PIL import Image


def remove_noise(image, method="gaussian", kernel_size=5):
    """Remove noise from skin lesion image."""
    if method == "gaussian":
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    elif method == "median":
        return cv2.medianBlur(image, kernel_size)
    elif method == "bilateral":
        return cv2.bilateralFilter(image, 9, 75, 75)
    return image


def enhance_contrast(image, method="clahe"):
    """Enhance contrast for better lesion visibility."""
    if method == "clahe":
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
    elif method == "histogram":
        img_yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
    return image


def remove_hair(image):
    """Remove hair artifacts from dermoscopic images using black-hat filtering."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, thresh = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    result = cv2.inpaint(image, thresh, inpaintRadius=1, flags=cv2.INPAINT_TELEA)
    return result


def normalize_image(image):
    """Normalize pixel values to [0, 1]."""
    return image.astype(np.float32) / 255.0


def resize_image(image, size=224):
    """Resize image to target size."""
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def preprocess_pipeline(image, target_size=224):
    """Full preprocessing pipeline for a single image."""
    if isinstance(image, str):
        image = cv2.imread(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif isinstance(image, Image.Image):
        image = np.array(image)

    image = resize_image(image, target_size)
    image = remove_hair(image)
    image = remove_noise(image, method="bilateral")
    image = enhance_contrast(image, method="clahe")
    image = normalize_image(image)
    return image
