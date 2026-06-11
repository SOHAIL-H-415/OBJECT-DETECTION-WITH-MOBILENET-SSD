"""
This module contains the class labels that the MobileNet SSD model was trained on.
It also provides distinct random colors assigned to each class label for visualization.
"""
import numpy as np

# The 21 class labels that MobileNet SSD was trained to detect
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor"
]

# Set a random seed to generate the same colors on every run
np.random.seed(42)

# Generate a list of random colors (BGR format for OpenCV) for each class
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))
