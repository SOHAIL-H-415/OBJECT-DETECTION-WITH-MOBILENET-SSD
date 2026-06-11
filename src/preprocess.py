"""
This module contains preprocessing logic for the object detection pipeline.
It handles loading, validating, and generating blob representations of images.
"""
import os
import cv2
import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger(__name__)

def preprocess_image(
    image_path: str, 
    target_size: Tuple[int, int] = (300, 300)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads an image, validates its existence and integrity, and generates a Caffe-compatible blob.

    Args:
        image_path: Path to the input image file.
        target_size: Expected width and height for the neural network (default: 300x300 for MobileNet SSD).

    Returns:
        Tuple[np.ndarray, np.ndarray]: 
            - The original image (for drawing bounding boxes).
            - The preprocessed 4D blob (ready for model inference).

    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If the image is corrupt or cannot be read.
    """
    if not os.path.exists(image_path):
        logger.error(f"Image file not found at: {image_path}")
        raise FileNotFoundError(f"Image file not found at: {image_path}")

    # Load image in BGR format
    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"Could not open or read image: {image_path}")
        raise ValueError(f"Could not open or read image: {image_path}")

    logger.info(f"Loaded image: '{image_path}' successfully. Original dimensions: {image.shape[1]}x{image.shape[0]}")

    # Generate a Caffe-compatible 4D blob from the image:
    # 1. Scale image pixels by 0.007843 (which is 1/127.5)
    # 2. Resize to target_size (300x300)
    # 3. Perform mean subtraction of 127.5 for each channel (R, G, B)
    # 4. swapRB=False (since caffe model expects BGR order)
    blob = cv2.dnn.blobFromImage(
        image, 
        scalefactor=0.007843, 
        size=target_size, 
        mean=(127.5, 127.5, 127.5), 
        swapRB=False
    )
    
    logger.info(f"Generated preprocessed DNN blob of shape: {blob.shape}")
    return image, blob
