"""Create lossless grayscale copies of the reference images at their original size.

With no arguments, every bundled reference image is converted.
Pass image paths to convert only those, e.g. a newly added image.
"""

import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAMES = ("pearl_earring.jpg", "scream.jpg")


def convert(source):
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read reference image: {source}")
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    destination = source.with_name(f"{source.stem}_grayscale.png")
    if not cv2.imwrite(str(destination), grayscale, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
        raise OSError(f"Cannot save grayscale image: {destination}")
    height, width = grayscale.shape
    print(f"Saved: {destination} ({width}x{height}, 8-bit grayscale)")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", help="Images to convert (relative paths are from the project root)")
    args = parser.parse_args(argv)
    sources = [ROOT / path for path in args.images] if args.images else [ROOT / "img" / name for name in SOURCE_NAMES]
    for source in sources:
        convert(source)


if __name__ == "__main__":
    main()
