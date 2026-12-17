# Project 9 — ID & Luggage-Tag Rectifier

Straightens and cleans photos of ID cards or luggage tags taken outdoors in harsh light, so the text can
be read, for example in Hajj/Umrah crowd logistics. It fixes the tilt, the color cast of the sun and the
hard shadow across the card.

![Result](samples/demo_output.jpg)

*Left to right: the flattened mock leather tag, after white balance, and as black text on white.*

## The big idea
A card photographed outdoors has three problems: it is tilted, the sun gives it a color cast (orange,
for example), and a hard shadow lies across it. Each has its own fix, in this order. The first part, finding
the card and flattening it, is exactly Project 1 (the document scanner), so that code is reused instead of
written again.

## How it works
| Step | What the program does | tool |
|---|---|---|
| 1. Find the card | Finds the 4 corners of the card (reused from Project 1, in its "prefer the largest shape" mode because cards often have big printed text) | Canny, contours, `approxPolyDP`, Hough lines |
| 2. Flatten | Stretches the card into a straight rectangle (reused from Project 1) | homography |
| 3. White balance | The brightest 10% of the pixels are the white paper, which should be neutral. Each color channel is scaled so their average becomes gray, which removes the color cast | simple camera-pipeline step |
| 4. Readable text | Black text on white paper. Every small neighbourhood (1/8 of the card height, bigger than the thickest letter strokes) decides black or white by itself, so a shadow over half of the card does not turn that half black | adaptive threshold |
| Check | Compares the share of black pixels in the left and right half of the card with one global threshold and with the adaptive one | Otsu threshold |

## Files
| File | What it is |
|---|---|
| `rectifier_utils.py` | The steps as functions, with plain-language comments; it imports the card finder from `../../cv-tier1-classical-vision/01_document_scanner/` |
| `main.py` | The program that is run |
| `requirements.txt` | The packages to install |
| `dataset/` | Input photos |

## How to run
```bash
pip install -r requirements.txt
python main.py                       # the first photo in dataset/
python main.py --image dataset/tag1.jpg
```
Results are saved in `output/`: `flat.png` (flattened card), `balanced.png` (color cast removed),
`readable.png` (black text on white) and `before_after.jpg` (the three side by side).

## Taking good photos
- Use **mock cards and tags only**, with made-up names. Never photograph or publish a real identity document.
- Put the card on a darker, plain background, with all 4 corners inside the photo.
- Hold the card roughly upright, not turned by 45°.

## Result
| Test | Result |
|---|---|
| Mock leather tag (picture above) | whole tag found and flattened, color cast removed, all four lines readable |
| Mock luggage tag placed on a dark table with a tilt, orange light and a hard shadow over half of it | all text readable; left/right black-share difference 86.3% with one threshold, **0.8%** with adaptive threshold |
| Same tag on its own white background | "CARD NOT FOUND" (no edge to find; the program does not guess) |

## Limitations
- The card needs a visible edge against its background, with all 4 corners in the photo.
- Pure white glare destroys the text and cannot be recovered; leather grain leaves speckle.
- Only mock tag pictures were tried so far, and readability is judged by eye (no text recognition).

## What I learned
Straightening a card is not enough to make it readable, because the color cast and the shadow have to
be corrected too. Reusing the Project 1 code showed why the pieces were written as separate functions.
Information lost in pure white glare cannot be recovered, so good capture is part of the solution.

## Built with
Python · OpenCV · NumPy 
