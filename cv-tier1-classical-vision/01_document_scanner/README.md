# Project 1 — Automatic Document & ID Scanner

Turns a tilted phone photo of a page or ID card into a flat, clean scan, like CamScanner,
without clicking the corners. Useful for students who want to scan notes and for digitizing
textbook pages.

![demo](samples/demo_output.jpg)
*Left: what the program saw (green outline = the page it found). Right: the scan.


## The big idea
A page photographed from the side looks like a skewed shape. The page itself is a perfect
rectangle. If we find the **4 corners** of the skewed shape, we can stretch them back into a
rectangle. That stretch is called a **homography**.

## How it works
| Step | What the program does | Course tool |
|---|---|---|
| 1. Small copy | Shrinks the photo to 800 pixels tall so the same settings work for every phone | `resize` |
| 2. Edges | Grayscale, a light blur to hide noise, then keep only strong brightness jumps (the page border) | Gaussian blur, Canny |
| 3. Corners | Collects possible pages: shapes with exactly 4 corners (from the edges and from an Otsu black/white picture of the bright paper) and the crossings of pairs of long straight lines. Each side of each candidate is checked (brighter just inside than just outside) and the best candidate wins | contours + `approxPolyDP`, Otsu threshold, Hough lines |
| 4. Flatten | Puts the corners in order (top-left, top-right, bottom-right, bottom-left) and stretches the page into a rectangle | homography, `warpPerspective` |
| 5. Scan look | Decides black or white for each small area, so shadows do not ruin the page | adaptive threshold |

## Files
| File | What it is |
|---|---|
| `scanner_utils.py` | The 5 steps as functions |
| `main.py` | The program that is run: scans a whole folder and makes one PDF |
| `evaluate.py` | Scores the corner finder (IoU) when the true corners are known |
| `requirements.txt` | The packages to install |
| `samples/` | The demo picture shown above |
| `dataset/raw_docs/` | Input photos (not uploaded to GitHub) |

## How to run
Install once (Python 3.10 or newer):
```bash
pip install -r requirements.txt
```
Run:
```bash
python main.py                                 # all photos in dataset/raw_docs
python main.py --input my_folder               # photos in another folder
python main.py --mode color                    # keep colors (ID cards)
python main.py --mode gray                     # grayscale
```
Everything is saved in `output/`:
- `<name>_scanned.png` — the scan
- `<name>_comparison.jpg` — what the program saw next to the scan 
- `scanned_document.pdf` — all scans, one page each

If the page is not found, the program says so on screen and writes **PAGE NOT FOUND** on the
comparison picture. It does not guess.

## Taking good photos
- Put the page on a **darker desk**. White paper on a white desk is the hardest case.
- Keep **all 4 corners** inside the photo.
- Hold the phone above the page. The page should be roughly upright, not turned 45°.


## Stretch goals
- **Corners without clicking, using Hough lines — done.** It is the backup when the outline method fails.
- **Batch PDF — done.** A whole folder becomes one multi-page PDF.


## Result
- Real photo of a printed assignment page: the page corners were found and the scan came out flat and readable.
- Computer-made photos with known corners: 6 of 6 found, mean corner IoU 0.993.
- A photo where the page runs off the edge of the picture gives "PAGE NOT FOUND" (by design).

## Limitations
- The page needs a visible border that contrasts with the desk, and all 4 corners must be inside the photo.
- White paper on a white desk is the hardest case.
- Only a few real photos were tried.

## What I learned
A homography can flatten a tilted page as soon as its 4 corners are known, so the real work is
finding the corners. Edge detection only works when the page border is visible and contrasts with
the desk, so a program should say "page not found" instead of guessing. Adaptive threshold also
removes shadows because it decides black or white separately for every small area.

## Built with
Python · OpenCV · NumPy · img2pdf 
