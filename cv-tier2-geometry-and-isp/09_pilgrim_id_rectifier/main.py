"""
Project 9: ID & Luggage-Tag Rectifier - the program you run.

WHAT IT DOES
  It takes a photo of a tag or ID card taken outdoors (tilted, orange sun,
  hard shadow) and makes a flat, color-corrected, easy-to-read version.

HOW TO RUN
  python main.py                          (uses the first photo in dataset/)
  python main.py --image dataset/tag1.jpg

USE MOCK CARDS ONLY (made-up names). Never photograph or publish a real ID.
"""

import argparse
import glob
import os

import cv2
import numpy as np

from rectifier_utils import (find_card, flatten_card, global_threshold,
                             ink_share_difference, make_readable, white_balance)

PHOTO_TYPES = ("*.jpg", "*.jpeg", "*.png", "*.webp")


def first_photo(folder):
    paths = sorted(p for pattern in PHOTO_TYPES for p in glob.glob(os.path.join(folder, pattern)))
    return paths[0] if paths else None


def run(args):
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot read the photo: {args.image}")

    corners = find_card(image)
    if corners is None:
        raise SystemExit("CARD NOT FOUND.\n"
                         "Tips: put the card on a darker, plain background and keep all 4 corners in the photo.")

    flat = flatten_card(image, corners)                    # steps 1-2
    balanced = white_balance(flat)                         # step 3
    readable = make_readable(flat)                         # step 4

    os.makedirs(args.output, exist_ok=True)
    cv2.imwrite(os.path.join(args.output, "flat.png"), flat)
    cv2.imwrite(os.path.join(args.output, "balanced.png"), balanced)
    cv2.imwrite(os.path.join(args.output, "readable.png"), readable)
    height = flat.shape[0]
    panel = np.hstack([flat, balanced, cv2.cvtColor(readable, cv2.COLOR_GRAY2BGR)])
    cv2.imwrite(os.path.join(args.output, "before_after.jpg"), panel)
    print(f"Card found. Saved flat.png, balanced.png, readable.png and before_after.jpg in '{args.output}'")

    # the shadow check
    one_threshold = ink_share_difference(global_threshold(flat))
    adaptive = ink_share_difference(readable)
    print(f"Shadow check (black share, left half vs right half, 0% = even): "
          f"one threshold {one_threshold:.1%}  ->  adaptive threshold {adaptive:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ID and luggage-tag rectifier")
    parser.add_argument("--image", help="photo (default: the first photo in dataset/)")
    parser.add_argument("--output", default="output")
    args = parser.parse_args()
    if not args.image:
        args.image = first_photo("dataset")
        if not args.image:
            raise SystemExit("No photo found. Put a photo in the 'dataset' folder or use --image.")
        print(f"Using photo: {args.image}")
    run(args)
