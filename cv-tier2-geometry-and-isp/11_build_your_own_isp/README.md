# Project 11 — Build-Your-Own ISP

A small program and web page that show how a camera turns raw sensor numbers into a photo, one stage
at a time. The image signal processor (ISP) stages are rebuilt from the course's camera pipeline.

![Result](samples/demo_output.jpg)

*The picture after each stage: raw mosaic, demosaic (green cast), white balance, gamma (final).*

## The big idea
A camera sensor does not record a finished photo. Every pixel sees only one color (red, green or blue)
through a color filter, and the ISP turns those numbers into the photo in a few simple stages. Because
no RAW file from a real sensor is used here, a RAW mosaic is **simulated** from a normal photo, the ISP
rebuilds the photo, and the result is compared with the original photo.

## How it works
| Stage | What the program does | Course tool |
|---|---|---|
| 0. Simulated RAW | Keeps one color per pixel (RGGB pattern), makes red and blue weaker than green, adds the black level and noise | camera pipeline |
| 1. Black level | Subtracts the sensor's "zero" value, so black is really black | camera pipeline |
| 2. Demosaic | Guesses the two missing colors at each pixel from its neighbours | demosaicing |
| 3. White balance | Gray-world rule: the average color should be neutral, so red and blue are scaled to match green | white balance |
| 4. Gamma | Brightens the dark tones to match screens and human vision | gamma correction |
| Score | How close the result is to the original photo | PSNR |

## Real RAW file (optional)
The same stages also run on a real RAW file from a phone (`--raw`). The file tells the program its own
black level, white level and color pattern, so these are read from it. Real RAW data is dark, so one extra
step scales the brightness so that the average becomes mid-gray. Reading a `.dng` file needs the extra
package `rawpy`, which is not part of the course; everything else uses only OpenCV and NumPy.

![Real RAW](samples/demo_raw_output.jpg)

*A real phone RAW frame (Nexus/Pixel burst frame, 4048×3036, black level 63, white level 1023, BGGR pattern)
rebuilt by this ISP, next to the phone's own final JPEG of the same burst.*

## Files
| File | What it is |
|---|---|
| `isp_utils.py` | The stages as functions, with plain-language comments (and the optional RAW reader) |
| `main.py` | The command-line program |
| `app.py` | The interactive web page (Streamlit) |
| `requirements.txt` | The packages to install |
| `dataset/` | Input photos (not uploaded to GitHub) |

## How to run
```bash
pip install -r requirements.txt
python main.py                      # the first photo in dataset/
python main.py --image dataset/photo.jpg --wb 1.0 --gamma 2.2
streamlit run app.py                # the web page with sliders
pip install rawpy                   # only for real RAW files
python main.py --raw dataset/raw/payload_N000.dng --reference dataset/raw/final.jpg
```
The stage pictures and `side_by_side.jpg` (result and original, or result and phone JPEG) are saved in `output/`.

## Data
- **Simulated RAW:** any normal photo in `dataset/`. The example uses `forest.jpg`, the phone's final JPEG of
  the burst below, reduced to 900×1200 pixels.
- **Real RAW:** frame `payload_N000.dng` and the final JPEG `final.jpg` of burst
  `0006_20160722_115157_431` from the [Google HDR+ Burst Photography Dataset](https://hdrplusdata.org/dataset.html)
  (Hasinoff et al., ACM TOG 35(6), SIGGRAPH Asia 2016), licensed CC BY-SA 4.0. The files are not uploaded to GitHub.

## Result
| Setting | PSNR vs the original photo |
|---|---|
| Full pipeline, default settings | **23.53 dB** |
| White balance switched off (`--wb 0`) | 20.13 dB |
| Sensor noise 20 instead of 2 (`--noise 20`) | 20.51 dB |

Switching off white balance leaves a green cast and costs about 3.4 dB. The photo is vivid and high-contrast,
so the score is lower than for a plain photo (a flat grey car-park photo reached 33.30 dB).

On the real RAW frame, the BGGR pattern and the levels (63 and 1023) were read from the file, and the colors
come out right (blue sky, brown trunk). No score is given for it, because the phone's JPEG is a
merged, tone-mapped result of the whole burst, so it is a visual comparison only.

## Limitations
- In the main mode the RAW mosaic is simulated from a photo, so the score only shows how well the stages
  undo the simulation.
- No lens shading correction, color matrix, denoising or tone curve, so the result is duller than a phone
  photo (see the real RAW picture above).
- Only one photo and one real RAW frame were tried so far.

## What I learned
A camera image is built in stages: black level, demosaicing, white balance and gamma, and each one fixes a
specific property of the sensor or the display. Seeing the picture after each stage makes mistakes, such as
a wrong Bayer pattern, easy to spot.

## Built with
Python · OpenCV · NumPy · Streamlit — CSE381 Computer Vision, MSA University
