# Project 3 — Panorama Stitcher

Joins any set of overlapping photos of the same scene (a building, a street, a view) into one wide
picture. The photos can be in any order: the program works out the order itself.

![demo](samples/demo_output.jpg)
*Two real overlapping photos of a river skyline stitched into one wide picture (90% of matches agreed).
The black corners are where the bent photos do not reach.*

## The big idea
One photo is too narrow for a whole building. If photos overlap, the same spots (a window corner,
a stone) appear in both. Find those spots, bend one photo until they sit exactly on the spots of
the other, then blend the overlap so no seam shows.

## How it works
| Step | What the program does | tool |
|---|---|---|
| 1. Special spots | Finds spots that are easy to recognize again, each with numbers describing the pattern around it | SIFT |
| 2. Matching | For each spot, finds the 2 most similar spots in the other photo and keeps the match only if the best is clearly better than the second best | ratio test |
| 3. Bending | Tries a 3×3 matrix made from 4 random matches, counts how many matches agree, repeats, and keeps the best. Wrong matches are ignored | RANSAC homography |
| 4. Order | Tests every pair of photos. Starts from the photo that matches the others best, then keeps adding the photo that matches best with one already placed | homography chain |
| 5. Warping | Moves every photo onto one big canvas. For each canvas pixel it looks up where that pixel comes from in the photo, so there are no holes | inverse warping (`warpPerspective`) |
| 6. Blending | Pixels near a photo's border get a low weight, pixels near its middle a high weight, so overlaps change smoothly | feather blending |


## Files
| File | What it is |
|---|---|
| `panorama_utils.py` | The steps as functions, each with plain-language comments |
| `main.py` | The program you run |
| `requirements.txt` | The packages to install |
| `samples/` | The demo picture shown above |
| `dataset/photos/` | **Put your photos here** (not uploaded to GitHub) |

## How to run
```bash
pip install -r requirements.txt
python main.py                  # your photos in dataset/photos
python main.py --input my_folder   # photos in another folder
```
The result is saved as `output/panorama.jpg`. The program also prints, for each joined pair, how many
matches agreed (for example "126 of 163 matches agree (77%)"). Photos that overlap well give high numbers.
If a photo cannot be joined, the program says so and stops.

## Taking good photos
- 3–6 photos of one scene, each **overlapping the next by about 40%**.
- **Stand still and turn** the phone, do not walk sideways.
- Lock exposure and focus if your phone lets you, so the brightness stays the same.
- Avoid people and cars moving through the scene. Avoid plain walls or sky only: there are no spots to match.


## Result
- 2 real photos of a river: 698 of 777 matches agree with the homography (90%); the panorama is 1676 × 929 px with no visible seam.

## Limitations
- Needs enough texture and overlap: fewer than 12 matches means the pair cannot be joined.
- Close objects or moving people cause ghosts; very wide sweeps stretch at the sides, and the edges have black wedges.
- Only 2 photos were tried.

## What I learned
Matching always produces some wrong pairs, and RANSAC is what stops them from ruining the homography.
Good overlap, steady exposure and soft blending matter as much as the matching itself. The same
homography idea as the document scanner is used here, but the 4 point pairs come from matched spots
instead of page corners.

## Built with
Python · OpenCV · NumPy 
