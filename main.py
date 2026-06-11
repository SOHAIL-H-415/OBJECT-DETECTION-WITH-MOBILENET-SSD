"""
AI Project 4 – Object Detection Using MobileNet SSD
Main entry point for running the object detection pipeline on images.
"""
import os
import argparse
import cv2
import logging
from src.preprocess import preprocess_image
from src.detector import load_model, detect_objects, draw_detections

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def run_pipeline(
    image_path: str,
    prototxt_path: str,
    model_path: str,
    output_path: str,
    confidence_threshold: float,
    display: bool = False
) -> None:
    """
    Orchestrates the object detection workflow.

    Args:
        image_path: Path to the input image file.
        prototxt_path: Path to the prototxt file.
        model_path: Path to the caffemodel file.
        output_path: Path to save the annotated output image.
        confidence_threshold: Minimum confidence score to display bounding boxes.
        display: If True, opens a GUI window to show the annotated image.
    """
    logger.info("=" * 60)
    logger.info("Starting MobileNet SSD Object Detection Pipeline")
    logger.info("=" * 60)

    # Step 1: Preprocess Image
    try:
        image, blob = preprocess_image(image_path)
    except Exception as e:
        logger.error(f"Image preprocessing failed: {e}")
        return

    # Step 2: Load Deep Learning Model
    try:
        net = load_model(prototxt_path, model_path)
    except Exception as e:
        logger.error(f"Model initialization failed: {e}")
        return

    # Step 3: Run Object Detection Inference
    try:
        detections = detect_objects(net, blob)
    except Exception as e:
        logger.error(f"Inference execution failed: {e}")
        return

    # Step 4: Apply confidence filtering and annotate image
    annotated_image, summary = draw_detections(
        image, 
        detections, 
        min_confidence=confidence_threshold
    )

    # Step 5: Save Output Image
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Created output directory: '{output_dir}'")
        
    try:
        cv2.imwrite(output_path, annotated_image)
        logger.info(f"Annotated image successfully saved to: '{output_path}'")
    except Exception as e:
        logger.error(f"Failed to save output image to '{output_path}': {e}")

    # Step 6: Print Detections Summary Report
    logger.info("\n" + "=" * 40 + "\nDETECTION REPORT SUMMARY\n" + "=" * 40)
    logger.info(f"Minimum Confidence Threshold: {confidence_threshold * 100:.1f}%")
    logger.info(f"Total objects detected: {len(summary)}")
    
    if not summary:
        logger.info("No objects passed the confidence threshold.")
    else:
        for idx, item in enumerate(summary, 1):
            box = item['box']
            logger.info(
                f"[{idx}] {item['class'].upper()} "
                f"- Confidence: {item['confidence'] * 100:.2f}% "
                f"- Box: [x_min={box[0]}, y_min={box[1]}, x_max={box[2]}, y_max={box[3]}]"
            )
    logger.info("=" * 40)

    # Step 7: Display Output Image (Interactive window)
    if display:
        logger.info("Displaying image in window. Press any key to exit.")
        try:
            cv2.imshow("Object Detection Result", annotated_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            logger.info("Window closed.")
        except Exception as e:
            logger.warning(f"Could not open window display (running in headless environment?): {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Object Detection Pipeline using MobileNet SSD and OpenCV"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=os.path.join("assets", "sample.jpg"),
        help="Path to input image (default: assets/sample.jpg)"
    )
    parser.add_argument(
        "--prototxt",
        type=str,
        default=os.path.join("models", "MobileNetSSD_deploy.prototxt"),
        help="Path to caffe deploy prototxt file (default: models/MobileNetSSD_deploy.prototxt)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.path.join("models", "MobileNetSSD_deploy.caffemodel"),
        help="Path to caffe weights model file (default: models/MobileNetSSD_deploy.caffemodel)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("assets", "output.jpg"),
        help="Path to save output image (default: assets/output.jpg)"
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.80,
        help="Confidence threshold for filtering detections (default: 0.80)"
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show window display of the results"
    )

    args = parser.parse_args()
    run_pipeline(
        image_path=args.image,
        prototxt_path=args.prototxt,
        model_path=args.model,
        output_path=args.output,
        confidence_threshold=args.confidence,
        display=args.display
    )
