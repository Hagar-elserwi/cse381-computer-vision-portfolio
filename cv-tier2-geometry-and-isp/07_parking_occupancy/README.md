# Project 7 — Smart Parking Occupancy Counter

Looks at a photo (or a video) of a car park from a fixed camera and reports which marked parking bays
are taken and which are free, a classic smart-city task.

![result](samples/demo_output.jpg)
*Result on a real car-park photo: red is occupied, green is free.*

## The big idea
A parking bay is a fixed area on the ground and the camera does not move. So each bay is marked once
with four corners, and every photo or video frame only has to answer: is something in this area? An
empty bay is smooth asphalt with almost no edges. A car has outlines, windows and lights, so it has
many edges.

## How it works
| Step | What the program does | tool |
|---|---|---|
| 1. Bays (once) | Four corners per bay are clicked on the first picture and saved in `dataset/bays.json` | mouse clicks, polygons |
| 2. Edges | Blurs the picture so asphalt grain and rain do not make edges, then finds edges | Gaussian blur, Canny |
| 3. Edge share | For every bay, the fraction of its pixels that are edges. The polygon is shrunk a little so the painted lines around the bay are not counted | mask with `fillPoly` |
| 4. Decision | An edge share above the threshold (0.018) means occupied | threshold |
| 5. Drawing | Red outline = occupied, green = free, plus the free count | drawing functions |
| Video only | The state of a bay changes only by majority over the last 15 frames, so a person walking past does not count. A log (CSV) and an occupancy chart are also saved | simple voting |
| Optional | Camera calibration removes lens distortion so bay shapes are accurate (`--calib`) | camera calibration |

Edge density is used instead of background subtraction because parked cars do not move, and
background subtraction would slowly absorb them into the background.

## Files
| File | What it is |
|---|---|
| `parking_utils.py` | The steps as functions, with plain-language comments |
| `main.py` | The program that is run (photo or video) |
| `../common/calibration.py` | Optional camera calibration, shared with other projects |
| `requirements.txt` | The packages to install |
| `samples/` | The result picture shown above |
| `dataset/` | Input photo or video and `bays.json` (not uploaded to GitHub) |

## How to run
```bash
pip install -r requirements.txt
python main.py --define-bays            # once: click the 4 corners of every bay, press s to save
python main.py                          # the first photo (or video) in dataset/
python main.py --image dataset/car_park.png --occupied B1     # also scores the result
python main.py --video dataset/lot.mp4
```
`--occupied B1,B4` lists the bays that really are taken, so the program can report its accuracy. For a
video, `--gt` takes a CSV `frame,bay,occupied`.
Results are saved in `output/`: `parking_result.jpg` for a photo; `occupancy.mp4`, `occupancy_log.csv`
and `occupancy_chart.png` for a video.

## Tuning
The photo run prints the edge share of every bay. Set `--threshold` between the values of empty and
full bays.

## Taking good photos
- The camera is fixed and high enough to see the bays from above at an angle, and it must not move
  between marking the bays and using the program.
- Do not publish pictures with readable licence plates.

## Result
| Test | Result |
|---|---|
| Real photo of a car park with 8 marked bays and 1 parked car | edge share 0.116 in the occupied bay and 0.000 in the 7 free bays; all 8 bays correct |

## Limitations
- Hard shadows, painted symbols (arrows, text), puddle reflections and night light add edges and can
  make an empty bay look occupied; the threshold depends on the scene.
- The camera must not move, and a bay hidden behind another car or a tree cannot be judged.
- Only one photo and one parked car were tried; video mode was checked on a video made from that photo.

## What I learned
A simple feature such as edge density can decide whether a bay is occupied when the camera is fixed,
but its threshold depends on the scene. Voting over several frames removes flicker from passing people
while adding a short delay.

## Built with
Python · OpenCV · NumPy 
