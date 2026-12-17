"""Shared one-time camera calibration (used by Projects 7, 8 and 12).

python common/calibration.py --images calib_photos --cols 9 --rows 6 --square-mm 25
"""

import argparse
import glob
import os

import cv2
import numpy as np


# --- Calibrate from chessboard photos (cols and rows are INNER corners) ---
def calibrate(folder: str, cols: int, rows: int, square_mm: float):
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    object_points, image_points, size = [], [], None
    for path in sorted(glob.glob(os.path.join(folder, "*.*"))):
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        found, corners = cv2.findChessboardCorners(gray, (cols, rows))
        if found:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            image_points.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria))
            object_points.append(grid)
            size = gray.shape[::-1]
    if len(image_points) < 5:
        raise SystemExit(f"Chessboard found in only {len(image_points)} photos; take at least 10.")
    rms, K, dist, _, _ = cv2.calibrateCamera(object_points, image_points, size, None, None)
    return rms, K, dist, size


# --- Save, load, and a rough fallback when no calibration exists ---
def save(path: str, K, dist, size) -> None:
    np.savez(path, K=K, dist=dist, size=size)


def load(path: str):
    data = np.load(path)
    return data["K"], data["dist"]


def approximate(width: int, height: int):
    focal = float(max(width, height))
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], float)
    return K, np.zeros(5)


# --- Command line ---
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Chessboard camera calibration")
    p.add_argument("--images", required=True)
    p.add_argument("--cols", type=int, default=9)
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--square-mm", type=float, default=25.0)
    p.add_argument("--output", default="camera.npz")
    a = p.parse_args()
    rms, K, dist, size = calibrate(a.images, a.cols, a.rows, a.square_mm)
    save(a.output, K, dist, size)
    print(f"RMS reprojection error: {rms:.3f} px -> saved {a.output}")
