"""
Project 2: Lane Detector - the program you run.

WHAT IT DOES
  It finds the left and right lane lines in a PHOTO or in a VIDEO, draws them,
  and tells you how far the car is from the middle of the lane.

HOW TO RUN
  python main.py                                      (the first photo in dataset/)
  python main.py --image dataset/road_tunnel.png      (one photo)
  python main.py --video dataset/drive.mp4            (a video)
  python main.py --demo                               (a road drawn by the computer)
"""

import argparse
import csv
import glob
import os

import cv2
import numpy as np

from lane_utils import LaneSmoother, process_frame


# ==============================================================================
# A PHOTO
# ==============================================================================
def run_on_photo(image_path, output_folder):
    photo = cv2.imread(image_path)
    if photo is None:
        raise SystemExit(f"Cannot open the photo: {image_path}")

    result, lanes, offset = process_frame(photo)          # no smoother: only one picture
    name = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(output_folder, f"{name}_lanes.jpg")
    cv2.imwrite(out_path, result)

    print(f"Left lane found : {lanes[0] is not None}")
    print(f"Right lane found: {lanes[1] is not None}")
    if offset is not None:
        print(f"Car is {offset[0]:+.0f} px from the lane center "
              f"({offset[1]:+.0%} of the lane width; + means right of center)")
    print(f"Result saved: {out_path}")


# ==============================================================================
# A VIDEO
# ==============================================================================
def run_on_video(video_path, output_folder, truth_csv, show_window):
    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        raise SystemExit(f"Cannot open the video: {video_path}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(os.path.join(output_folder, "lanes.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    smoother = LaneSmoother()
    rows = []                                              # one row per frame
    frames_with_both_lanes = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        result, found, offset = process_frame(frame, smoother)
        both = found[0] is not None and found[1] is not None   # in THIS frame, before smoothing
        frames_with_both_lanes += both
        rows.append([len(rows), int(both), "" if offset is None else round(offset[0], 1)])
        writer.write(result)
        if len(rows) == 30:
            cv2.imwrite(os.path.join(output_folder, "snapshot.png"), result)
        if show_window:
            cv2.imshow("lanes (press q to quit)", result)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    video.release()
    writer.release()
    if not rows:
        raise SystemExit("The video has no frames.")

    # Save one line per frame, then print the key numbers
    with open(os.path.join(output_folder, "frames.csv"), "w", newline="") as file:
        csv.writer(file).writerows([["frame", "both_lanes", "offset_px"], *rows])
    print(f"Frames: {len(rows)}")
    print(f"Frames where both lanes were found: {frames_with_both_lanes / len(rows):.1%}")

    if truth_csv:                                          # optional: compare with known offsets
        with open(truth_csv, newline="") as file:
            truth = {int(r["frame"]): float(r["offset_px"]) for r in csv.DictReader(file)}
        errors = [abs(r[2] - truth[r[0]]) for r in rows if r[2] != "" and r[0] in truth]
        if errors:
            print(f"Average offset error: {np.mean(errors):.1f} px over {len(errors)} labelled frames")
    print(f"Results saved in '{output_folder}'")


# ==============================================================================
# DEMO: a road drawn by the computer (so you can test without any video)
# ==============================================================================
def make_demo_video(path, frames=90):
    width, height = 960, 540
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    rng = np.random.default_rng(0)
    for i in range(frames):
        picture = np.full((height, width, 3), 70, np.uint8)            # gray road
        picture[: int(0.58 * height)] = (200, 170, 140)                # sky
        sway = int(60 * np.sin(i / 15))                                # the car drifts left-right
        # solid white left lane
        cv2.line(picture, (170 + sway, height), (440 + sway // 4, int(0.6 * height)),
                 (255, 255, 255), 10)
        # dashed yellow right lane (dashes move toward the car)
        for k in range(5):
            start, end = (k + (i % 6) / 6) / 5, (k + 0.6 + (i % 6) / 6) / 5
            if end > 1:
                continue
            far = np.array([520 + sway // 4, 0.6 * height])
            near = np.array([800 + sway, height])
            p, q = far + start * (near - far), far + end * (near - far)
            cv2.line(picture, tuple(p.astype(int)), tuple(q.astype(int)), (0, 220, 255), 9)
        noisy = picture + rng.normal(0, 4, picture.shape)              # a little camera noise
        writer.write(np.clip(noisy, 0, 255).astype(np.uint8))
    writer.release()
    return path


# ==============================================================================
# COMMAND LINE OPTIONS
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lane detector")
    parser.add_argument("--image", help="a road photo")
    parser.add_argument("--video", help="a road video")
    parser.add_argument("--demo", action="store_true", help="use a road drawn by the computer")
    parser.add_argument("--gt", help="optional CSV with columns frame,offset_px (true offsets)")
    parser.add_argument("--output", default="output", help="folder for the results")
    parser.add_argument("--show", action="store_true", help="show a live window for a video")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    if not (args.image or args.video or args.demo):
        # Nothing was chosen: use the first photo in dataset/, or the demo if there is none
        photos = sorted(glob.glob("dataset/*.png") + glob.glob("dataset/*.jpg") +
                        glob.glob("dataset/*.jpeg"))
        if photos:
            args.image = photos[0]
            print(f"No option given, so using the photo {args.image}\n")
        else:
            print("No option given and no photo in dataset/, so running the demo road.\n")
            args.demo = True
    if args.demo:
        args.video = make_demo_video(os.path.join(args.output, "demo_road.mp4"))
    if args.image:
        run_on_photo(args.image, args.output)
    else:
        run_on_video(args.video, args.output, args.gt, args.show)
