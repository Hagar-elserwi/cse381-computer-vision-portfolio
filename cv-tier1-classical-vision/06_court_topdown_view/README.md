# Project 6 — Court Top-Down View

Takes a photo of a futsal or basketball court from the stands and redraws it as seen from above,
including where a player or the ball is. The result can be used as a tactical board.

![result](samples/demo_output.jpg)
*Result on a real photo with two futsal courts: the detected outline of the near court (left) and its
top-down view (right).*

## The big idea
A sports court is a standard, fixed shape: its outer rectangle has an official size (a basketball court
is 28 m × 15 m, a futsal court 40 m × 20 m). In a photo taken from the stands that rectangle looks like a
squeezed four-sided shape. If its four corners are found in the photo, a homography can turn it back
into the true rectangle, and the court is seen from above.

## How it works
| Step | What the program does | tool |
|---|---|---|
| 1. Line paint | Keeps thin strips that are brighter than the floor around them (painted lines). Big bright areas such as a pale concrete border do not survive | Gaussian blur, adaptive threshold |
| 2. Lines | Finds straight lines in that picture and splits them into flat lines and steep lines, strongest first | Hough transform (`HoughLines`) |
| 3. Corners | In each direction the strongest line and the strongest line on the opposite side (at least a quarter of the photo away) are the court boundary; where they cross are the 4 corners | line intersection |
| 4. Homography | Maps the 4 corners to the real court rectangle (25 pixels per metre) | `getPerspectiveTransform` |
| 5. Top view | Warps the photo with that mapping | `warpPerspective` |
| Extra (optional). Player | Only when a player's pixel is given with `--player`: a pixel in the photo (the player's feet) is passed through the same mapping and reported in metres | `perspectiveTransform` |

## Files
| File | What it is |
|---|---|
| `court_utils.py` | The steps as functions, with plain-language comments and the standard court sizes |
| `main.py` | The program that is run |
| `requirements.txt` | The packages to install |
| `dataset/` | Input court photos (not uploaded to GitHub) |

## How to run
```bash
pip install -r requirements.txt
python main.py                                   # the first photo in dataset/ (basketball court)
python main.py --image dataset/court.jpg --court futsal
python main.py --court futsal --size 34,20       # a court of another size, in metres
python main.py --player 640,420                  # also place a player (pixel of the feet)
python main.py --click                           # click the 4 corners yourself
python main.py --corners "x,y;x,y;x,y;x,y"       # give the 4 corners: TL, TR, BR, BL
```
Results are saved in `output/`: `comparison.jpg` (outline and top view side by side),
`court_outline.jpg`, `top_view.jpg` and `tactical_board.jpg`.

## Taking good photos
- The whole outer boundary of the court (all four sides) must be inside the photo.
- Take the photo from a high place, such as the stands, so the lines are clear.
- Clean white lines on a darker floor work best.


## Result
- Real photo of two futsal courts: the near court was found and its top-down view looks correct by eye (not scored with a number).
- Computer-made court picture with known corners: mean corner error 2.3 px.

## Limitations
- Detection assumes the court's four sides are its strongest lines; other bright lines (walls, other sports) can fool it. `--click` or `--corners` is the fallback.
- The whole boundary must be visible. The top view is stretched to the court size given, so a court of another size needs `--size length,width`.
- Only one real photo was tried.

## What I learned
Four point correspondences are enough to map a camera view onto a real court template. The mapping is
only valid on the floor plane, so a player's position has to be taken at the feet.

## Built with
Python · OpenCV · NumPy 
