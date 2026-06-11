import os
import urllib.request
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Define URLs and destination paths
ASSETS = {
    "models/MobileNetSSD_deploy.prototxt": "https://github.com/robmarkcole/object-detection-app/raw/master/model/MobileNetSSD_deploy.prototxt.txt",
    "models/MobileNetSSD_deploy.caffemodel": "https://github.com/robmarkcole/object-detection-app/raw/master/model/MobileNetSSD_deploy.caffemodel",
    "assets/sample.jpg": "https://github.com/arunponnusamy/object-detection-opencv/raw/master/dog.jpg"
}

def download_file(url: str, dest_path: str):
    """
    Downloads a file from a URL to a local destination path, creating parent directories if needed.
    """
    dest_dir = os.path.dirname(dest_path)
    if dest_dir and not os.path.exists(dest_dir):
        os.makedirs(dest_dir, exist_ok=True)
        logger.info(f"Created directory: {dest_dir}")

    logger.info(f"Downloading {url} to {dest_path}...")
    try:
        # User-Agent to avoid HTTP 403 Forbidden from some CDNs
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response, open(dest_path, 'wb') as out_file:
            data = response.read()
            out_file.write(data)
        logger.info(f"Download complete: {dest_path} ({len(data)} bytes)")
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        raise

if __name__ == "__main__":
    logger.info("Starting asset downloads...")
    for dest, url in ASSETS.items():
        download_file(url, dest)
    logger.info("All assets downloaded successfully.")
