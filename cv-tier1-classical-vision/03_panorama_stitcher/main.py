"""
Project 3: Panorama Stitcher - the program you run.

WHAT IT DOES
  It takes the photos in a folder (3-6 overlapping photos, in any order) and
  joins them into one wide picture.

HOW TO RUN
  python main.py                        (uses the photos in dataset/photos)
  python main.py --input my_folder      (uses the photos in another folder)
"""

import argparse
import glob
import os

import cv2

from panorama_utils import stitch

PHOTO_TYPES = ("*.jpg", "*.jpeg", "*.png")


# ==============================================================================
# LOAD THE PHOTOS, STITCH, SAVE
# ==============================================================================
def run(folder, output_folder, max_width):
    paths = sorted(path for pattern in PHOTO_TYPES
                   for path in glob.glob(os.path.join(folder, pattern)))
    if len(paths) < 2:
        raise SystemExit(f"Need at least 2 overlapping photos in '{folder}'.")
    print(f"Found {len(paths)} photos.")

    images = []
    for path in paths:
        image = cv2.imread(path)
        if image is None:
            raise SystemExit(f"Cannot open the photo: {path}")
        if image.shape[1] > max_width:                  # shrink big phone photos: faster
            scale = max_width / image.shape[1]
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        images.append(image)

    try:
        panorama, report, reference = stitch(images)
    except ValueError as error:
        raise SystemExit(f"Stitching failed: {error}")

    os.makedirs(output_folder, exist_ok=True)
    out_path = os.path.join(output_folder, "panorama.jpg")
    cv2.imwrite(out_path, panorama)

    # What the program did: which photos it joined and how sure it was
    print(f"Middle (reference) photo: {os.path.basename(paths[reference])}")
    for placed, new, inliers, total in report:
        print(f"  joined {os.path.basename(paths[new])} to {os.path.basename(paths[placed])}: "
              f"{inliers} of {total} matches agree ({inliers / total:.0%})")
    print(f"Panorama {panorama.shape[1]} x {panorama.shape[0]} px saved: {out_path}")


# ==============================================================================
# COMMAND LINE OPTIONS
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Panorama stitcher")
    parser.add_argument("--input", default="dataset/photos", help="folder with your overlapping photos")
    parser.add_argument("--output", default="output", help="folder for the result")
    parser.add_argument("--max-width", type=int, default=1200,
                        help="photos wider than this are shrunk first (faster)")
    args = parser.parse_args()
    run(args.input, args.output, args.max_width)
