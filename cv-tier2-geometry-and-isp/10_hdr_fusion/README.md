# Project 10 — Multi-Exposure HDR Fusion

Combines 3 or more photos of the same scene taken at different exposures into one picture that keeps
detail in both the blinding sun and the deep shadow, as in harsh desert lighting.

![Result](samples/demo_output.jpg)

*Left: the middle exposure (dark shadows). Right: the HDR result (shadow detail recovered, sky still blue).
Scene: "RevelStoke" from the Empa HDR Image Database (see Data).*

## The big idea
A camera cannot see a bright sky and a dark shadow in one photo: either the sky is pure white or the
shadow is pure black. So several photos are taken from dark to bright. In each photo, some parts are exposed
well. The program keeps the well-exposed parts of every photo and merges them into one picture.

## How it works
| Step | What the program does | tool |
|---|---|---|
| 1. Linearize | Undoes the gamma curve (2.2), so a pixel value means "amount of light" | camera pipeline: gamma |
| 2. Trust weight | Mid-tone pixels get a high weight; almost black or almost white pixels get almost none | weights |
| 3. Merge | Each photo is divided by its exposure time, then all photos are averaged with their weights into one "radiance map" | weighted average |
| 4. Tone map | The huge brightness range is squeezed into a normal 8-bit picture with the Reinhard curve | tone mapping |
| Score | Share of pixels that are pure black or pure white (they have lost their detail) | clipped pixels % |

## Files
| File | What it is |
|---|---|
| `hdr_utils.py` | The steps as functions, with plain-language comments |
| `main.py` | The program that is run |
| `requirements.txt` | The packages to install |
| `dataset/bracket/` | Input photos and `times.txt` |

## How to run
```bash
pip install -r requirements.txt
python main.py                              # uses the photos in dataset/bracket/
python main.py --input dataset/bracket --key 0.25    # a larger key makes the result brighter
```
Results are saved in `output/`: `hdr_result.png` and `before_after.jpg`.

`dataset/bracket/times.txt` has one line per photo:
```text
DSC_0092.jpg 1/400
DSC_0093.jpg 1/320
DSC_0094.jpg 1/200
```
Without `times.txt`, the photos are sorted from dark to bright and each is assumed to have twice the
exposure of the previous one.

## Data
The example uses the scene `RevelStoke` (5 photos, 3872×2592, ISO 100, 1/400 s to 1/100 s) from the
[Empa HDR Image Database](https://zenodo.org/records/7861544) by Peter Zolliker and Iris Sprow (Empa),
licensed CC BY 4.0.

## Taking good photos
- Use a tripod, so the photos line up.
- Keep ISO, aperture and white balance fixed, and change only the exposure time.
- Avoid moving objects (people, cars, leaves); there is no ghost removal.

## Result
| Scene | Clipped pixels, middle photo | Clipped pixels, HDR result |
|---|---|---|
| RevelStoke (5 real photos) | 1.09% | **0.55%** |
| Computer-made bracket with a very bright sky and deep shadow | 41.49% | 0.53% |

## Limitations
- The camera response is assumed to be a gamma of 2.2 instead of being measured.
- Photos must line up and nothing may move between them.
- The tone-mapped result can look a little flat; the `--key` option changes the brightness.

## What I learned
Pixel values must be linearized before different exposures can be combined, and each pixel should be
trusted according to how well it was exposed. Tone mapping is a separate step that decides how the
recovered range looks on a normal screen.

## Built with
Python · OpenCV · NumPy 
