"""
Project 1: Automatic Document & ID Scanner - the score (evaluate.py).

WHAT IT DOES
  For photos where you know the TRUE page corners, it checks how well the
  program found them, using IoU (1.0 = perfect, 0.0 = nothing matched).
  A photo where no page was found counts as 0.

THE FILE WITH THE TRUE CORNERS (ground_truth.csv), one line per photo:
  filename,x1,y1,x2,y2,x3,y3,x4,y4
  (pixels on the FULL-size photo; the corners can be in any order)

HOW TO RUN
  python evaluate.py --images dataset/raw_docs --gt dataset/ground_truth.csv
"""

import argparse
import csv
import os

import cv2
import numpy as np

from scanner_utils import resize_for_detection, find_document_corners, quadrilateral_iou


def evaluate(images_folder, ground_truth_csv):
    scores, found = [], 0

    with open(ground_truth_csv, newline="") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        photo = cv2.imread(os.path.join(images_folder, row["filename"]))
        if photo is None:
            print(f"[SKIP] cannot open {row['filename']}")
            continue

        # The true corners from the file
        true_corners = np.array([[float(row[f"x{i}"]), float(row[f"y{i}"])]
                                 for i in range(1, 5)], dtype="float32")

        # What our program finds (on the small copy, then scaled back up)
        small, scale = resize_for_detection(photo)
        corners = find_document_corners(small)

        if corners is None:
            scores.append(0.0)                      # no page found = score 0
        else:
            found += 1
            scores.append(quadrilateral_iou(corners * scale, true_corners, photo.shape[:2]))

    if not scores:
        print("No photos were checked.")
        return

    scores = np.array(scores)
    print(f"Photos checked : {len(scores)}")
    print(f"Page found     : {found / len(scores):.1%}")
    print(f"Mean IoU       : {scores.mean():.3f}")
    print(f"Median IoU     : {np.median(scores):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score the corner finder with IoU")
    parser.add_argument("--images", required=True, help="folder with the photos")
    parser.add_argument("--gt", required=True, help="ground_truth.csv with the true corners")
    args = parser.parse_args()
    evaluate(args.images, args.gt)
