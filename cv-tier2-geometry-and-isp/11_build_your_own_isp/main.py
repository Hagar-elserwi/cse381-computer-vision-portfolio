"""
Project 11: Build-Your-Own ISP - the command-line program.
(The interactive web page is app.py:  streamlit run app.py)

WHAT IT DOES
  Mode 1 (default): turns a normal photo into a fake sensor RAW mosaic, then
  rebuilds the photo stage by stage (black level, demosaic, white balance,
  gamma), and reports how close the result is to the original photo (PSNR).

  Mode 2 (--raw): runs the same stages on a REAL RAW file (.dng) from a phone
  or camera. This needs the extra package rawpy (pip install rawpy).

HOW TO RUN
  python main.py                          (uses the first photo in dataset/)
  python main.py --image dataset/photo.jpg --wb 1.0 --gamma 2.2
  python main.py --raw dataset/raw/payload_N000.dng --reference dataset/raw/final.jpg
"""

import argparse
import glob
import os

import cv2
import numpy as np

from isp_utils import load_dng, psnr, run_pipeline, simulate_raw

PHOTO_TYPES = ("*.jpg", "*.jpeg", "*.png", "*.webp")


def first_photo(folder):
    paths = sorted(p for pattern in PHOTO_TYPES for p in glob.glob(os.path.join(folder, pattern)))
    return paths[0] if paths else None


def save_stages(stages, output):
    os.makedirs(output, exist_ok=True)
    for name, picture in stages:
        number, word = name.split()[0], name.split()[1].lower()
        cv2.imwrite(os.path.join(output, f"{number}_{word}.png"), picture)
        print(f"saved stage: {name}")


def run_simulated(args):
    photo = cv2.imread(args.image)
    if photo is None:
        raise SystemExit(f"Cannot read the photo: {args.image}")

    raw = simulate_raw(photo, args.noise)                       # step 0
    stages = run_pipeline(raw, args.wb, args.gamma)             # steps 1-4
    save_stages(stages, args.output)

    final = stages[-1][1]
    original = photo[: final.shape[0], : final.shape[1]]
    cv2.imwrite(os.path.join(args.output, "side_by_side.jpg"), np.hstack([final, original]))
    print(f"PSNR, our result vs the original photo: {psnr(final, original):.2f} dB")


def run_real_raw(args):
    mosaic, black, white, pattern = load_dng(args.raw)
    print(f"Real RAW: {mosaic.shape[1]}x{mosaic.shape[0]}, black level {black}, white level {white}, pattern {pattern}")
    stages = run_pipeline(mosaic, args.wb, args.gamma, black, white, pattern, brighten=True)
    save_stages(stages, args.output)

    final = stages[-1][1]
    if args.reference:
        phone = cv2.imread(args.reference)
        if phone is None:
            raise SystemExit(f"Cannot read the reference photo: {args.reference}")
        if (phone.shape[0] > phone.shape[1]) != (final.shape[0] > final.shape[1]):
            final = cv2.rotate(final, cv2.ROTATE_90_CLOCKWISE)           # a sensor stores the photo sideways
        phone = cv2.resize(phone, (final.shape[1], final.shape[0]), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(args.output, "side_by_side.jpg"), np.hstack([final, phone]))
        print("Saved side_by_side.jpg: our ISP (left) and the phone's own JPEG (right).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mini image signal processor")
    parser.add_argument("--image", help="photo (default: the first photo in dataset/)")
    parser.add_argument("--raw", help="a real RAW file (.dng); needs the package rawpy")
    parser.add_argument("--reference", help="the phone's own JPEG of the same shot (with --raw)")
    parser.add_argument("--wb", type=float, default=1.0, help="white balance strength, 0 to 1")
    parser.add_argument("--gamma", type=float, default=2.2)
    parser.add_argument("--noise", type=float, default=2.0, help="sensor noise of the fake RAW")
    parser.add_argument("--output", default="output")
    args = parser.parse_args()

    if args.raw:
        run_real_raw(args)
    else:
        if not args.image:
            args.image = first_photo("dataset")
            if not args.image:
                raise SystemExit("No photo found. Put a photo in the 'dataset' folder or use --image.")
            print(f"Using photo: {args.image}")
        run_simulated(args)
