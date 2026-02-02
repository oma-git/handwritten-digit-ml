from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR/"data"
RAW_DATA_DIR = DATA_DIR/"raw"
PROCESSED_DATA_DIR = DATA_DIR/"processed"

MNIST_IMAGE_SIZE = (28,28)
RANDOM_SEED = 42

DOWNLOAD_RETRIES = 3
TIMEOUT_SECONDS = 10