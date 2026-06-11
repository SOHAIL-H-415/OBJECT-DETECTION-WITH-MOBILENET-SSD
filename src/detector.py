"""
This module implements the object detection logic using OpenCV DNN and MobileNet SSD.
It manages Caffe model loading, forward pass inference, confidence filtering, 
and bounding box annotations.
"""
import os
import cv2
import numpy as np
from typing import Dict, List, Tuple, Any
import logging
from src.labels import CLASSES, COLORS

logger = logging.getLogger(__name__)

def load_model(prototxt_path: str, model_path: str) -> cv2.dnn.Net:
    """
    Loads the MobileNet SSD network architecture and pre-trained weights from the Caffe format.

    Args:
        prototxt_path: Path to the prototxt file defining network structure.
        model_path: Path to the caffemodel file containing weights.

    Returns:
        cv2.dnn.Net: The loaded neural network ready for inference.

    Raises:
        FileNotFoundError: If either the prototxt or caffemodel file is missing.
        cv2.error: If there is an error reading the Caffe model.
    """
    if not os.path.exists(prototxt_path):
        logger.error(f"Prototxt file not found at: {prototxt_path}")
        raise FileNotFoundError(f"Prototxt file not found at: {prototxt_path}")
    if not os.path.exists(model_path):
        logger.error(f"Caffe model weights not found at: {model_path}")
        raise FileNotFoundError(f"Caffe model weights not found at: {model_path}")

    logger.info("Initializing Caffe model using OpenCV DNN...")
    net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
    logger.info("Model loaded successfully.")
    return net

def detect_objects(net: cv2.dnn.Net, blob: np.ndarray) -> np.ndarray:
    """
    Sets the input blob and performs a forward pass to obtain object detections.

    Args:
        net: The loaded OpenCV DNN Net object.
        blob: The preprocessed 4D image blob.

    Returns:
        np.ndarray: Detections matrix of shape [1, 1, N, 7].
    """
    logger.info("Setting blob as network input and running forward pass...")
    net.setInput(blob)
    detections = net.forward()
    return detections

def draw_detections(
    image: np.ndarray, 
    detections: np.ndarray, 
    min_confidence: float = 0.80
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Filters predictions with a minimum confidence threshold, calculates bounding box
    coordinates scaled to the original image size, and draws boxes/labels.

    Args:
        image: Original input image.
        detections: Multi-dimensional array output by net.forward().
        min_confidence: Threshold below which detections are ignored.

    Returns:
        Tuple[np.ndarray, List[Dict[str, Any]]]:
            - The annotated image.
            - A summary list containing information for each valid detection.
    """
    (h, w) = image.shape[:2]
    annotated_image = image.copy()
    detection_summary = []

    # Detections shape: [1, 1, num_detections, 7]
    num_detections = detections.shape[2]
    logger.info(f"Analyzing {num_detections} network detections...")

    for i in range(num_detections):
        # Extract confidence score associated with the prediction
        confidence = float(detections[0, 0, i, 2])

        # Filter out weak detections (e.g. less than 80% confidence)
        if confidence >= min_confidence:
            class_id = int(detections[0, 0, i, 1])

            # Index verification
            if class_id >= len(CLASSES):
                logger.warning(f"Extracted class ID {class_id} is out of bounds for the CLASSES array.")
                continue

            label_name = CLASSES[class_id]

            # Compute the (x, y)-coordinates of the bounding box
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # Ensure coordinates fit inside the image dimensions
            startX = max(0, startX)
            startY = max(0, startY)
            endX = min(w - 1, endX)
            endY = min(h - 1, endY)

            # Record detailed detection summary info
            detection_summary.append({
                "class": label_name,
                "confidence": confidence,
                "box": (startX, startY, endX, endY)
            })

            # Retrieve color for the class (and convert to integer list for OpenCV compatibility)
            color = [int(c) for c in COLORS[class_id]]

            # Draw the bounding box
            cv2.rectangle(annotated_image, (startX, startY), (endX, endY), color, 2)

            # Construct label text
            label_text = f"{label_name.capitalize()}: {confidence * 100:.1f}%"
            logger.info(f"Detection approved -> {label_text} at box [{startX}, {startY}, {endX}, {endY}]")

            # Compute background box size for the text to improve visual contrast
            # Draw label above bounding box, or just inside the box if it is near the top edge
            text_y = startY - 15 if startY - 15 > 15 else startY + 15
            (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            
            # Draw text background
            cv2.rectangle(
                annotated_image,
                (startX, text_y - text_h - 2),
                (startX + text_w, text_y + baseline - 2),
                color,
                cv2.FILLED
            )

            # Draw text over background in white
            cv2.putText(
                annotated_image,
                label_text,
                (startX, text_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

    return annotated_image, detection_summary
