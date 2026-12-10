"""Create lossless grayscale copies of the reference images at their original size."""

from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAMES = ("pearl_earring.jpg", "scream.jpg")


def main():
    for name in SOURCE_NAMES:
        source = ROOT / "img" / name
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read reference image: {source}")
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        destination = source.with_name(f"{source.stem}_grayscale.png")
        if not cv2.imwrite(str(destination), grayscale, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
            raise OSError(f"Cannot save grayscale image: {destination}")
        height, width = grayscale.shape
        print(f"Saved: {destination} ({width}x{height}, 8-bit grayscale)")


if __name__ == "__main__":
    main()
