from src.dataset import download_mnist
from src.preprocessing import images_to_pixel_dataset

def main():
    download_mnist()
    images_to_pixel_dataset(train=True)
    images_to_pixel_dataset(train=False)

if __name__ == "__main__":
    main()