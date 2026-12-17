"""
Project 10: Multi-Exposure HDR Fusion - the program you run.

WHAT IT DOES
  It takes 3 or more photos of the same scene at different exposures (dark to
  bright) and merges them into one picture that keeps detail in both the
  bright sky and the dark shadow.

HOW TO RUN
  python main.py                          (uses the photos in dataset/bracket/)
  python main.py --input dataset/bracket --key 0.25

EXPOSURE TIMES
  Put a file times.txt in the folder, one line per photo:  filename seconds
      img1.jpg 1/1000
      img2.jpg 1/250
      img3.jpg 1/60
  Without times.txt, the program sorts the photos from dark to bright and assumes
  each one has twice the exposure of the previous one (a normal bracket of 1 stop).

Take the photos from a tripod, with the same ISO, aperture and white balance.
"""

import argparse
import glob
import os

import cv2
import numpy as np

from hdr_utils import clipped_percent, merge, tone_map

PHOTO_TYPES = ("*.jpg", "*.jpeg", "*.png", "*.webp")


def read_time(text):
    """'1/250' -> 0.004 and '0.5' -> 0.5"""
    top, _, bottom = text.partition("/")
    return float(top) / float(bottom or 1)


def load_bracket(folder):
    """Return the photos and their exposure times (both sorted dark to bright)."""
    times_file = os.path.join(folder, "times.txt")
    images, times = [], []

    if os.path.exists(times_file):
        with open(times_file) as f:
            for line in filter(str.strip, f):
                name, value = line.rsplit(maxsplit=1)
                image = cv2.imread(os.path.join(folder, name))
                if image is None:
                    raise SystemExit(f"Cannot read the photo: {name}")
                images.append(image)
                times.append(read_time(value))
    else:
        paths = sorted(p for pattern in PHOTO_TYPES for p in glob.glob(os.path.join(folder, pattern)))
        images = [cv2.imread(p) for p in paths]
        if any(image is None for image in images):
            raise SystemExit("One of the photos cannot be read.")
        images.sort(key=lambda image: float(image.mean()))             # dark to bright
        times = [2.0 ** i for i in range(len(images))]                 # 1, 2, 4, ... (1 stop apart)
        print("No times.txt found: assuming each photo has twice the exposure of the previous one.")

    if len(images) < 3:
        raise SystemExit(f"Need at least 3 photos in '{folder}' (found {len(images)}).")
    if len({image.shape for image in images}) != 1:
        raise SystemExit("All photos must have exactly the same size.")
    return images, times


def run(args):
    images, times = load_bracket(args.input)
    print(f"Merging {len(images)} photos.")

    radiance = merge(images, times)                           # steps 1-3
    result = tone_map(radiance, args.key)                     # step 4

    order = np.argsort(times)
    middle = images[order[len(order) // 2]]                   # the middle exposure, for comparison
    os.makedirs(args.output, exist_ok=True)
    cv2.imwrite(os.path.join(args.output, "hdr_result.png"), result)
    cv2.imwrite(os.path.join(args.output, "before_after.jpg"), np.hstack([middle, result]))

    print(f"Clipped pixels (pure black or white), middle photo: {clipped_percent(middle):.2f}%")
    print(f"Clipped pixels, HDR result                        : {clipped_percent(result):.2f}%")
    print(f"Saved hdr_result.png and before_after.jpg in '{args.output}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-exposure HDR fusion")
    parser.add_argument("--input", default="dataset/bracket", help="folder with the exposure photos")
    parser.add_argument("--key", type=float, default=0.18, help="bigger = brighter result")
    parser.add_argument("--output", default="output")
    run(parser.parse_args())
