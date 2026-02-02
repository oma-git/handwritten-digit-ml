import logging
from torchvision import datasets
from src.config import RAW_DATA_DIR
from src.utils import retry

@retry
def download_mnist():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    mnist_root = RAW_DATA_DIR / "MNIST"
    mnist_root.mkdir(parents=True, exist_ok=True)

    logging.info("Downloading MNIST dataset...")

    datasets.MNIST(
        root=RAW_DATA_DIR,
        train=True,
        download=True
    )
    datasets.MNIST(
        root=RAW_DATA_DIR,
        train=False,
        download=True
    )