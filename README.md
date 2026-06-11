# AI Project 4 – Object Detection Using MobileNet SSD

A modular, production-ready Object Detection pipeline built using **OpenCV's Deep Neural Network (DNN) module** and the pre-trained **MobileNet Single Shot MultiBox Detector (SSD)**. This system is designed as an internship project to demonstrate core computer vision engineering practices including image preprocessing, real-time-capable model inference, confidence filtering, and graphical annotation of detected classes.

---

## 📖 Overview

### Computer Vision
Computer Vision (CV) is a field of artificial intelligence that trains computers to interpret and understand the visual world. By utilizing digital images from cameras and videos and deep learning models, machines can accurately identify, classify, and track objects, reacting to what they "see".

### Object Detection
Unlike simple image classification (which identifies the primary subject of an image), **Object Detection** determines both *what* objects are present and *where* they are located within the image. It solves the localization problem by outputting coordinate values for a bounding box enclosing each detected object, enabling multi-class detection in complex, cluttered environments.

### MobileNet SSD
The **MobileNet SSD** model is a popular framework optimized for fast, resource-efficient object detection on edge devices (like mobile phones or single-board computers). It fuses two architectures:
1. **MobileNet:** Used as a feature extractor. It utilizes depthwise separable convolutions to drastically reduce the parameter count and computation cost while maintaining high feature representation quality.
2. **SSD (Single Shot MultiBox Detector):** A detection network that predicts bounding box locations and class scores in a single forward pass through the network, making it significantly faster than region-proposal networks (like R-CNN).

The model used here is pre-trained on the **PASCAL VOC 2007/2012** dataset, which consists of 20 distinct object categories (plus a background class).

### OpenCV DNN Module
OpenCV's **DNN (Deep Neural Network) module** allows developers to load pre-trained network architectures and weights from popular deep learning frameworks (Caffe, TensorFlow, PyTorch, Darknet, ONNX) and execute highly-optimized forward pass inference on CPUs or GPUs. It eliminates the need to install heavy framework dependencies (like TensorFlow or PyTorch) in production environments.

---

## ✨ Features

- **Multi-Class Detection:** Detects up to 20 everyday object classes (people, vehicles, animals, furniture, etc.).
- **Confidence Filtering:** Built-in accuracy validation discarding weak predictions. The minimum threshold is set to **80%** to ensure high-accuracy results.
- **Dynamic Bounding Boxes:** Draws bounding boxes scaled to the original image dimensions.
- **Visual Contrast Labels:** Automatically calculates label sizes and draws high-contrast background label boxes with unique, reproducible colors per class.
- **Modular Design:** Built with clean code separation, dividing preprocessing, class definition, model loading, and CLI execution into separate, reusable components.
- **Flexible Configuration:** Command-line argument configuration for confidence, image paths, model paths, and image outputs.

---

## 📁 Project Structure

```text
OBJECT-DETECTION-WITH-MOBILENET-SSD/
│
├── assets/
│   ├── sample.jpg           # Input test image (Dog, Car, Bicycle)
│   └── output.jpg           # Annotated output image with bounding boxes
│
├── models/
│   ├── MobileNetSSD_deploy.prototxt     # MobileNet SSD network configuration (Caffe text)
│   └── MobileNetSSD_deploy.caffemodel    # MobileNet SSD pre-trained weights (23.1 MB)
│
├── src/
│   ├── __init__.py          # Package initializer
│   ├── detector.py          # Caffe DNN model loading, forward pass, and bounding box drawings
│   ├── labels.py            # Model class labels list and random color seed generator
│   └── preprocess.py        # OpenCV image loader, size verification, and 4D blob converter
│
├── requirements.txt         # Core dependencies list (opencv-python, numpy, imutils)
├── .gitignore               # Excludes python cache, virtual environments, and IDE files
├── download_assets.py       # Helper utility to download models and sample images on setup
├── main.py                  # CLI Orchestrator script matching user execution parameters
└── README.md                # Project documentation and developer's guide
```

---

## 🚀 Installation

### 1. Prerequisites
- **Python 3.12+**
- **pip** (Python package manager)

### 2. Clone the Repository
```bash
git clone https://github.com/SOHAIL-H-415/OBJECT-DETECTION-WITH-MOBILENET-SSD
cd OBJECT-DETECTION-WITH-MOBILENET-SSD
```

### 3. Install Dependencies
Install the required packages listed in the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

### 4. Fetch Deep Learning Models and Assets
Download the model configuration, weights, and test assets using the provided setup script:
```bash
python download_assets.py
```
*(This downloads the `MobileNetSSD_deploy.prototxt`, the `MobileNetSSD_deploy.caffemodel` weights, and the `sample.jpg` test image.)*

---

## 💻 Usage

To run object detection on the default test image:
```bash
python main.py
```

### Advanced CLI Options
You can configure the pipeline to run on different images, change confidence thresholds, or display the annotated results interactively using command-line arguments:

```bash
python main.py --image path/to/your/image.jpg --confidence 0.85 --output assets/result.jpg
```

#### Arguments Reference:
- `--image`: Path to the input image file (default: `assets/sample.jpg`).
- `--prototxt`: Path to the Caffe model text configuration file (default: `models/MobileNetSSD_deploy.prototxt`).
- `--model`: Path to the pre-trained Caffe weights file (default: `models/MobileNetSSD_deploy.caffemodel`).
- `--output`: Path to save the annotated output image (default: `assets/output.jpg`).
- `--confidence`: Minimum confidence score threshold for showing detections (default: `0.80` / `80%`).
- `--display`: Flag to show the annotated image in a separate GUI window (closes upon pressing any key).

---

## 📊 Sample Output

### Console Output Example
When running the detection on the default test image:
```text
============================================================
Starting MobileNet SSD Object Detection Pipeline
============================================================
Loaded image: 'assets\sample.jpg' successfully. Original dimensions: 768x576
Generated preprocessed DNN blob of shape: (1, 3, 300, 300)
Initializing Caffe model using OpenCV DNN...
Model loaded successfully.
Setting blob as network input and running forward pass...
Analyzing 100 network detections...
Detection approved -> Dog: 99.8% at box [138, 209, 324, 541]
Detection approved -> Car: 99.7% at box [467, 72, 687, 171]
Detection approved -> Bicycle: 99.5% at box [106, 140, 574, 415]
Annotated image successfully saved to: 'assets\output.jpg'

========================================
DETECTION REPORT SUMMARY
========================================
Minimum Confidence Threshold: 80.0%
Total objects detected: 3
[1] DOG - Confidence: 99.78% - Box: [x_min=138, y_min=209, x_max=324, y_max=541]
[2] CAR - Confidence: 99.66% - Box: [x_min=467, y_min=72, x_max=687, y_max=171]
[3] BICYCLE - Confidence: 99.51% - Box: [x_min=106, y_min=140, x_max=574, y_max=415]
========================================
```

### Visual Result
The annotated image is saved to `assets/output.jpg`. It shows clear bounding boxes and labels for the detected **Dog**, **Car**, and **Bicycle** exceeding the 80% confidence threshold.

| Input Image (`assets/sample.jpg`) | Output Image (`assets/output.jpg`) |
|:---:|:---:|
| ![Input Image](assets/sample.jpg) | ![Output Image](assets/output.jpg) |

---

## 🔮 Future Improvements

1. **Webcam Detection:** Extend the pipeline to capture real-time frames from a USB webcam and run continuous MobileNet SSD inference.
2. **Video File Inference:** Allow processing of local video files (`.mp4`, `.avi`), processing frame-by-frame and rendering the output video stream.
3. **YOLOv8/v10 Integration:** Upgrade the backend to utilize newer, state-of-the-art architectures (like YOLOv8 or YOLOv10) for higher accuracy and faster inference.
4. **Real-Time Tracking:** Fusing object detection with tracking algorithms (like SORT or DeepSORT) to assign unique tracking IDs and follow objects across consecutive video frames.
