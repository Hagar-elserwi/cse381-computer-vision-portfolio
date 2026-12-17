"""
Project 1: Automatic Document & ID Scanner - the program you run.

WHAT IT DOES
  It takes every photo in a folder, finds the page, flattens it, makes it look
  like a scan, and puts all the scans into one PDF.

HOW TO RUN
  python main.py                              (photos in dataset/raw_docs)
  python main.py --input samples              (the test photo)
  python main.py --mode color                 (keep colors, good for ID cards)
"""

import argparse
import glob
import os

import cv2
import img2pdf
import numpy as np

from scanner_utils import (
    resize_for_detection,
    find_document_corners,
    rectify_perspective,
    make_scan,
)

PHOTO_TYPES = ("*.jpg", "*.jpeg", "*.png")


# ==============================================================================
# SCAN ONE PHOTO
# ==============================================================================
def scan_one_photo(photo_path, output_folder, mode):
    """Run the steps on one photo. Returns (scan file path, page_found yes/no)."""
    photo = cv2.imread(photo_path)
    if photo is None:
        raise FileNotFoundError(f"Could not open the photo: {photo_path}")

    # Step 1: small copy for finding the page
    small, scale = resize_for_detection(photo)

    # Steps 2 and 3: edges, then the 4 corners
    corners = find_document_corners(small)
    picture_for_checking = small.copy()

    if corners is not None:
        # Draw what we found, so you can check it with your own eyes
        cv2.polylines(picture_for_checking, [corners.astype(np.int32)], True, (0, 255, 0), 3)
        for x, y in corners.astype(int):
            cv2.circle(picture_for_checking, (int(x), int(y)), 6, (0, 0, 255), -1)

        # Step 4: the corners were found on the small copy, so multiply by the
        # scale to get the same corners on the big photo, then flatten the page
        flat_page = rectify_perspective(photo, corners * scale)
        page_found = True
    else:
        # No page found: do NOT guess. Use the whole photo and warn the user.
        cv2.putText(picture_for_checking, "PAGE NOT FOUND", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        flat_page = photo
        page_found = False

    # Step 5: black-and-white scan (or gray / color)
    scan = make_scan(flat_page, mode)

    # Save the scan, plus a picture that shows "what the program saw" next to the scan
    name = os.path.splitext(os.path.basename(photo_path))[0]
    scan_path = os.path.join(output_folder, f"{name}_scanned.png")
    cv2.imwrite(scan_path, scan)

    scan_bgr = cv2.cvtColor(scan, cv2.COLOR_GRAY2BGR) if scan.ndim == 2 else scan
    new_width = int(scan_bgr.shape[1] * picture_for_checking.shape[0] / scan_bgr.shape[0])
    scan_small = cv2.resize(scan_bgr, (new_width, picture_for_checking.shape[0]))
    cv2.imwrite(os.path.join(output_folder, f"{name}_comparison.jpg"),
                np.hstack([picture_for_checking, scan_small]))
    return scan_path, page_found


# ==============================================================================
# SCAN A WHOLE FOLDER AND MAKE ONE PDF
# ==============================================================================
def scan_folder(input_folder, output_folder, mode):
    os.makedirs(output_folder, exist_ok=True)
    photos = sorted(path for pattern in PHOTO_TYPES
                    for path in glob.glob(os.path.join(input_folder, pattern)))
    if not photos:
        print(f"[WARNING] No photos found in '{input_folder}'.")
        print("Put your photos (.jpg, .jpeg or .png) in that folder and run again.")
        return

    print(f"Found {len(photos)} photo(s).\n")
    scans, not_found = [], []
    for photo_path in photos:
        scan_path, page_found = scan_one_photo(photo_path, output_folder, mode)
        scans.append(scan_path)
        name = os.path.basename(photo_path)
        if page_found:
            print(f"[OK]      {name}: page found and flattened")
        else:
            print(f"[WARNING] {name}: PAGE NOT FOUND, the whole photo was used")
            not_found.append(name)

    # One PDF with one page per scan
    pdf_path = os.path.join(output_folder, "scanned_document.pdf")
    with open(pdf_path, "wb") as pdf_file:
        pdf_file.write(img2pdf.convert(scans))
    print(f"\nDone. {len(scans) - len(not_found)} of {len(scans)} pages found. PDF: {pdf_path}")

    if not_found:
        print("\nTips for the photos where the page was not found:")
        print(" - Keep ALL 4 corners of the page inside the photo.")
        print(" - Put the page on a darker desk (white paper on a white desk is hard).")
        print(" - Take the photo from above, with the page roughly upright.")


# ==============================================================================
# COMMAND LINE OPTIONS
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automatic Document & ID Scanner")
    parser.add_argument("--input", default="dataset/raw_docs", help="folder with your photos")
    parser.add_argument("--output", default="output", help="folder for the results")
    parser.add_argument("--mode", choices=["bw", "gray", "color"], default="bw",
                        help="bw = black and white, gray = grayscale, color = keep colors")
    args = parser.parse_args()
    scan_folder(args.input, args.output, args.mode)
