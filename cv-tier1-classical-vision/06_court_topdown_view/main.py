"""
Project 6: Court Top-Down View - the program you run.

WHAT IT DOES
  It takes a photo of a court, finds the court outline, and draws the court as
  seen from above. Optionally it also places a player on the top-down picture.

HOW TO RUN
  python main.py                                   (first photo in dataset/, basketball court)
  python main.py --image dataset/court.jpg --court futsal
  python main.py --size 34,20                      (a court of another size, in metres)
  python main.py --player 640,420                  (pixel of the player's FEET in the photo)
  python main.py --click                           (click the 4 corners yourself)
  python main.py --corners "x,y;x,y;x,y;x,y"       (give the 4 corners: TL, TR, BR, BL)
"""

import argparse
import glob
import os

import cv2
import numpy as np

from court_utils import (COURTS, court_homography, draw_court_plan, find_court_corners,
                         project_point, to_metres, top_view)

PHOTO_TYPES = ("*.jpg", "*.jpeg", "*.png", "*.webp")


def first_photo(folder):
    paths = sorted(p for pattern in PHOTO_TYPES for p in glob.glob(os.path.join(folder, pattern)))
    return paths[0] if paths else None


def parse_points(text):
    """'x,y;x,y' -> array of points."""
    return np.float32([[float(v) for v in pair.split(",")] for pair in text.split(";")])


# ==============================================================================
# CLICK THE CORNERS YOURSELF (used when the automatic detection fails)
# ==============================================================================
def click_corners(image):
    points = []
    view = image.copy()
    title = "click: top-left, top-right, bottom-right, bottom-left"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            cv2.circle(view, (x, y), 6, (0, 0, 255), -1)

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    while len(points) < 4:
        cv2.imshow(title, view)
        if cv2.waitKey(20) & 0xFF == 27:                 # Esc cancels
            raise SystemExit("Cancelled.")
    cv2.destroyAllWindows()
    return np.float32(points)


# ==============================================================================
# THE MAIN WORK
# ==============================================================================
def run(args):
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot read the photo: {args.image}")

    # 1. the 4 corners of the court
    if args.corners:
        corners = parse_points(args.corners)
    elif args.click:
        corners = click_corners(image)
    else:
        corners = find_court_corners(image)
    if corners is None:
        raise SystemExit("COURT OUTLINE NOT FOUND automatically.\n"
                         "Tips: the whole court boundary must be visible with clear white lines.\n"
                         "Or give the corners yourself with --click or --corners.")

    # 2. homography and the top-down view
    if args.size:                                        # a court of another size
        length, width = (float(v) for v in args.size.split(","))
        COURTS[args.court] = (length, width)
    matrix = court_homography(corners, args.court)
    warped = top_view(image, matrix, args.court)
    board = draw_court_plan(args.court)
    outline = image.copy()
    cv2.polylines(outline, [corners.astype(int)], True, (0, 0, 255), 4)

    # 3. optional: put a player on the pictures
    if args.player:
        px, py = parse_points(args.player)[0]
        spot = project_point((px, py), matrix)
        cv2.circle(outline, (int(px), int(py)), 10, (0, 255, 255), -1)
        for canvas in (board, warped):
            cv2.circle(canvas, tuple(spot.astype(int)), 10, (0, 255, 255), -1)
        along, across = to_metres(spot)
        print(f"Player position: {along:.1f} m along the court, {across:.1f} m across")

    # 4. save the pictures
    os.makedirs(args.output, exist_ok=True)
    cv2.imwrite(os.path.join(args.output, "court_outline.jpg"), outline)
    cv2.imwrite(os.path.join(args.output, "top_view.jpg"), warped)
    cv2.imwrite(os.path.join(args.output, "tactical_board.jpg"), board)
    height = 600
    left = cv2.resize(outline, (int(outline.shape[1] * height / outline.shape[0]), height))
    right = cv2.resize(warped, (int(warped.shape[1] * height / warped.shape[0]), height))
    cv2.imwrite(os.path.join(args.output, "comparison.jpg"), np.hstack([left, right]))

    # 5. optional score: how far are the found corners from the true ones?
    if args.true_corners:
        error = np.linalg.norm(corners - parse_points(args.true_corners), axis=1).mean()
        print(f"Mean corner error: {error:.1f} px")
    print(f"Results saved in '{args.output}'")


# ==============================================================================
# COMMAND LINE OPTIONS
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Court top-down view")
    parser.add_argument("--image", help="court photo (default: the first photo in dataset/)")
    parser.add_argument("--court", choices=["basketball", "futsal"], default="basketball")
    parser.add_argument("--size", help='real court size in metres "length,width" (default: the standard size)')
    parser.add_argument("--corners", help='the 4 corners "x,y;x,y;x,y;x,y" in order TL, TR, BR, BL')
    parser.add_argument("--click", action="store_true", help="click the 4 corners yourself")
    parser.add_argument("--player", help='pixel "x,y" of a player\'s feet')
    parser.add_argument("--true-corners", help="the true corners, same format as --corners")
    parser.add_argument("--output", default="output")
    args = parser.parse_args()

    if not args.image:
        args.image = first_photo("dataset")
        if not args.image:
            raise SystemExit("No photo found. Put a court photo in the 'dataset' folder "
                             "or use --image path/to/photo.jpg")
        print(f"Using photo: {args.image}")
    run(args)
