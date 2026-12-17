# Project 2 — Ring-Road Lane & Vehicle-Edge Detector

Finds the left and right lane lines in a road photo or dashcam video, draws them, and says how far
the car is from the middle of its lane. It uses only classical, explainable steps, so every
decision can be checked line by line (unlike a black-box neural network).

![demo](samples/demo_output.jpg)
*A real road photo: red = the two lane lines found, green = the lane, text = distance from the lane center.*

## The big idea
Lane paint is a bright straight stripe on dark asphalt. Find the straight stripes, decide which is
the left lane and which is the right lane, then check if the car is in the middle.

## How it works
| Step | What the program does |  tool |
|---|---|---|
| 1. Edges | Grayscale, a light blur to hide noise, then keep only the places where brightness changes quickly (paint next to asphalt) | Gaussian blur, Canny |
| 2. Road area | Paints everything outside a road-shaped trapezoid black, so sky, trees, barriers and the car hood are ignored | region mask (`fillPoly`, `bitwise_and`) |
| 3. Line pieces | Every edge pixel "votes" for the straight lines it could belong to; lines with many votes are real | Hough lines (`HoughLinesP`) |
| 4. Left / right | The left lane goes up-and-right (negative slope), the right lane goes up-and-left (positive slope). Almost flat pieces are ignored. All pieces of one side are averaged into one lane, long pieces counting more | slope, average |
| 5. Smoothing (video) | New answer = 75% old + 25% new, so lines do not jitter. A missing lane is kept for up to 8 frames | moving average |
| 6. Offset | The car is the middle of the picture. Compare it with the middle between the two lanes | simple geometry |
| 7. Drawing | Red lines, green lane, and a warning when the car is more than 15% of the lane width off-center | drawing functions |

## Files
| File | What it is |
|---|---|
| `lane_utils.py` | The 7 steps as functions |
| `main.py` | The program you run |
| `requirements.txt` | The packages to install |
| `samples/` | The demo picture  |
| `dataset/` | **Put your photos and videos here** |

## How to run
```bash
pip install -r requirements.txt
python main.py --image dataset/road_tunnel.png     # one photo
python main.py --video dataset/drive.mp4           # a video (add --show for a live window)
python main.py --demo                              # a road drawn by the computer
```
Results are saved in `output/`:
- photo: `<name>_lanes.jpg`
- video: `lanes.mp4`, `frames.csv` (one line per frame), `snapshot.png`

## Setting up for your camera
`lane_utils.py` starts with two numbers: `HORIZON` (0.55 = the road starts 55% of the way down the picture)
and `HOOD` (0.90 = the car hood starts 90% of the way down). If your camera is mounted differently,
change these two numbers until the road trapezoid covers the road and not the sky or the hood.


## Result
- Real road photo (tunnel): both lane lines found; the car is 49 px (11% of the lane width) left of the lane center.
- Computer-made road video, 90 frames: lanes found in 100% of the frames.

## Limitations
- Assumes the camera sits in the middle of the car, looking straight ahead; a different camera position needs `HORIZON` and `HOOD` adjusted.
- Lines are straight, so curves, worn paint, heavy traffic and night glare reduce accuracy.
- Only one real photo was tried, and this is not a driving safety system.

## What I learned
Classical lane detection is a chain of simple, explainable steps, and the road mask and the slope
filter do much of the work. A mask that is a little too narrow silently loses a whole lane, so
always look at the result picture. Smoothing across frames makes video steadier, at the cost of
reacting a little later to real changes.

## Built with
Python · OpenCV · NumPy 
