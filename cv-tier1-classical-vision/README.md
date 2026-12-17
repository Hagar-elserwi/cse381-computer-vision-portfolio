# CV Tier 1 — Classical Vision (Weeks 1–6)

Six projects built only with classical tools: filtering, edges, Hough transforms, homography and
feature matching. No training data or neural networks are needed.

| # | Project | Core idea | Key metric | Level |
|---|---|---|---|---|
| 1 | [Document & ID Scanner](01_document_scanner/) | Edges, contours, homography | Corner IoU | Full |
| 2 | [Ring-Road Lane Detector](02_lane_detector/) | Canny, ROI, HoughLinesP | Lanes-found rate, offset error | Lite |
| 3 | [Panorama Stitcher](03_panorama_stitcher/) | SIFT, RANSAC, blending | Inlier ratio | Full |
| 4 | [Coin Counter](04_coin_counter/) | HoughCircles, optional size calibration | Count error (value with a reference disc) | Full |
| 5 | [Bubble-Sheet Grader](05_bubble_sheet_grader/) | Markers, homography, thresholding | Reading accuracy | Full |
| 6 | [Court Top-Down View](06_court_topdown_view/) | Line detection, homography | Corner error | Lite |

*Full* = also aims for the stretch goal and a measured real-data result. *Lite* = core pipeline first.

## Folder pattern
```text
NN_project/
├── <name>_utils.py     vision engine
├── main.py             command-line runner
├── requirements.txt
├── README.md
├── dataset/            input photos and videos (not uploaded to GitHub)
└── samples/            the picture shown in the README
```

## Setup
Tested with Python 3.14.
```bash
git clone https://github.com/<username>/cse381-computer-vision-portfolio
cd cse381-computer-vision-portfolio/cv-tier1-classical-vision
pip install -r requirements.txt
cd 02_lane_detector
python main.py --demo
```
Projects 1, 3, 4, 5 and 6 work on photos placed in their `dataset/` folder (`python main.py`). Only
Project 2 also has a built-in `--demo` with computer-made input.

## Status
| Project | Tested on |
|---|---|
| 1 Document Scanner | 2 real photos of a printed page, and photos made by the computer with known corners |
| 2 Lane Detector | 1 real road photo, and a road video made by the computer |
| 3 Panorama Stitcher | 2 real photos of the same scene |
| 4 Coin Counter | 1 real photo of 15 coins, and a test picture with a reference disc |
| 5 Bubble-Sheet Grader | 3 hand-filled sheet pictures, and 8 computer-made photographed sheets (no photos of paper sheets yet) |
| 6 Court Top-Down View | 1 real photo of two futsal courts, and a computer-made court picture |

Results on larger real data sets are still to be measured. Each project README states which number
to report.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
