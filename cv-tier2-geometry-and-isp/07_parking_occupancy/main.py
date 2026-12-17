"""
Project 7: Parking Occupancy Counter - the program you run.

WHAT IT DOES
  It looks at a photo (or a video) of a car park from a fixed camera and tells
  which marked bays are free and which are taken.

HOW TO RUN
  python main.py --define-bays              (once: click the 4 corners of every bay, press s to save)
  python main.py                            (uses the first photo, or video, in dataset/)
  python main.py --image dataset/car_park.png
  python main.py --video dataset/lot.mp4
  python main.py --occupied B1,B4           (also scores the result: which bays are really taken)

The bays are saved in dataset/bays.json. The camera must not move between
marking the bays and using the program.
"""

import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import calibration
from parking_utils import (OccupancySmoother, bay_densities, draw_bays, edge_map,
                           load_bays, occupancy_chart, save_bays)

IMAGE_TYPES = ("*.jpg", "*.jpeg", "*.png", "*.webp")
VIDEO_TYPES = ("*.mp4", "*.avi", "*.mov")


def first_file(folder, patterns):
    paths = sorted(p for pattern in patterns for p in glob.glob(os.path.join(folder, pattern)))
    return paths[0] if paths else None


# ==============================================================================
# ONCE: click the 4 corners of every bay
# ==============================================================================
def define_bays(image, path):
    bays, current = [], []
    title = "click the 4 corners of each bay, press s to save"
    view = image.copy()

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([x, y])
            cv2.circle(view, (x, y), 4, (0, 255, 255), -1)
            if len(current) == 4:
                bays.append({"name": f"B{len(bays) + 1}", "polygon": list(current)})
                cv2.polylines(view, [np.int32(current)], True, (0, 255, 255), 2)
                current.clear()

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    while True:
        cv2.imshow(title, view)
        if cv2.waitKey(20) & 0xFF == ord("s"):
            break
    cv2.destroyAllWindows()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_bays(path, bays)
    print(f"Saved {len(bays)} bays to {path}")


# ==============================================================================
# ONE PHOTO
# ==============================================================================
def run_photo(image, bays, args):
    densities = bay_densities(edge_map(image), bays)
    states = list(densities > args.threshold)
    for bay, density, busy in zip(bays, densities, states):
        print(f"{bay['name']}: edge share {density:.3f}  ->  {'OCCUPIED' if busy else 'free'}")
    print(f"Free bays: {len(bays) - sum(states)} of {len(bays)}")
    cv2.imwrite(os.path.join(args.output, "parking_result.jpg"), draw_bays(image, bays, states))

    if args.occupied is not None:                          # optional score
        really_busy = {name.strip() for name in args.occupied.split(",") if name.strip()}
        right = sum(bool(s) == (bay["name"] in really_busy) for bay, s in zip(bays, states))
        print(f"Accuracy: {right} of {len(bays)} bays correct ({right / len(bays):.0%})")


# ==============================================================================
# ONE VIDEO
# ==============================================================================
def run_video(capture, first_frame, bays, args, undistort):
    fps = capture.get(cv2.CAP_PROP_FPS) or 10
    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(os.path.join(args.output, "occupancy.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    smoother, log, rates = OccupancySmoother(len(bays), args.window), [], []

    frame, index, ok = first_frame, 0, True
    while ok:
        frame = undistort(frame)
        densities = bay_densities(edge_map(frame), bays)
        states = smoother.update(densities > args.threshold)
        log += [[index, b["name"], int(s), round(float(d), 4)] for b, s, d in zip(bays, states, densities)]
        rates.append(sum(states) / len(bays))
        picture = draw_bays(frame, bays, states)
        writer.write(picture)
        if index == 100:
            cv2.imwrite(os.path.join(args.output, "snapshot.png"), picture)
        ok, frame = capture.read()
        index += 1
    writer.release()

    with open(os.path.join(args.output, "occupancy_log.csv"), "w", newline="") as file:
        csv.writer(file).writerows([["frame", "bay", "occupied", "edge_density"], *log])
    cv2.imwrite(os.path.join(args.output, "occupancy_chart.png"), occupancy_chart(rates, index / fps))
    print(f"Frames: {index}   Average occupancy: {np.mean(rates):.1%}")

    if args.gt:                                            # optional score against a labelled CSV
        with open(args.gt, newline="") as file:
            truth = {(int(r["frame"]), r["bay"]): int(r["occupied"]) for r in csv.DictReader(file)}
        pairs = np.array([(r[2], truth[(r[0], r[1])]) for r in log if (r[0], r[1]) in truth])
        if len(pairs):
            tp = ((pairs[:, 0] == 1) & (pairs[:, 1] == 1)).sum()
            f1 = 2 * tp / max(1, pairs[:, 0].sum() + pairs[:, 1].sum())
            print(f"Per-bay accuracy: {(pairs[:, 0] == pairs[:, 1]).mean():.1%}   F1: {f1:.3f}")


# ==============================================================================
# CHOOSE THE INPUT AND RUN
# ==============================================================================
def main(args):
    video_path = args.video
    image_path = args.image
    if not image_path and not video_path:
        image_path = first_file("dataset", IMAGE_TYPES)
        if not image_path:
            video_path = first_file("dataset", VIDEO_TYPES)
    if not image_path and not video_path:
        raise SystemExit("No photo or video found. Put one in the 'dataset' folder, "
                         "or use --image / --video.")

    undistort = (lambda f: cv2.undistort(f, *calibration.load(args.calib))) if args.calib else (lambda f: f)

    capture = None
    if image_path:
        first = cv2.imread(image_path)
        source = image_path
    else:
        capture = cv2.VideoCapture(video_path)
        ok, first = capture.read()
        first = first if ok else None
        source = video_path
    if first is None:
        raise SystemExit(f"Cannot read: {source}")
    first = undistort(first)
    print(f"Using: {source}")

    if args.define_bays:
        define_bays(first, args.bays)
        return
    if not os.path.exists(args.bays):
        raise SystemExit(f"No bays file: {args.bays}\nMark the bays first with:  python main.py --define-bays")

    bays = load_bays(args.bays)
    os.makedirs(args.output, exist_ok=True)
    if image_path:
        run_photo(first, bays, args)
    else:
        run_video(capture, first, bays, args, undistort)
    print(f"Results saved in '{args.output}'")


# ==============================================================================
# COMMAND LINE OPTIONS
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parking occupancy counter")
    parser.add_argument("--image", help="photo of the car park (default: first photo in dataset/)")
    parser.add_argument("--video", help="video of the car park")
    parser.add_argument("--bays", default="dataset/bays.json", help="file with the marked bays")
    parser.add_argument("--define-bays", action="store_true", help="click the bays and save them")
    parser.add_argument("--threshold", type=float, default=0.018,
                        help="edge share above this means occupied (default 0.018)")
    parser.add_argument("--window", type=int, default=15, help="video: frames used for the majority vote")
    parser.add_argument("--occupied", help='photo: the really occupied bays, for example "B1,B4"')
    parser.add_argument("--gt", help="video: CSV frame,bay,occupied with the true answers")
    parser.add_argument("--calib", help="camera.npz made by common/calibration.py (optional)")
    parser.add_argument("--output", default="output")
    main(parser.parse_args())
