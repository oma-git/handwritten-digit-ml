import numpy as np
import logging
from torchvision import datasets
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

def images_to_pixel_dataset(train=True):
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if train:
        split = "train"
    else:
        split = "test"

    output_path = PROCESSED_DATA_DIR / f"{split}.npz"

    if output_path.exists():
        logging.info(f"{split} dataset already processed. Skipping.")
        return
    logging.info(f"Processing {split} dataset...")

    dataset = datasets.MNIST(
        root = RAW_DATA_DIR,
        train = train,
        download = False
    )

    x = []
    y = []

    for img, label in dataset:
        arr = np.array(img, dtype=np.float32)
        arr = arr/255.0
        x.append(arr.flatten())
        y.append(label)

    x = np.stack(x)
    y = np.stack(y)

    np.savez_compressed(output_path, x=x, y=y)
    logging.info(f"Saved {split} dataset to {output_path}")