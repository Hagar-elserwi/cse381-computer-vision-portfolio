# CV Tier 2 — Geometry & Image Pipelines (adds Weeks 8–10)

Four projects about how a camera sees the world: counting objects from a fixed camera, straightening
and cleaning a photographed card, merging exposures (HDR) and rebuilding a photo from raw sensor data (ISP).

| # | Project | Core idea | Key metric | Level |
|---|---|---|---|---|
| 7 | [Smart Parking Counter](07_parking_occupancy/) | Bay polygons, edge density, smoothing | Accuracy | Lite |
| 9 | [Pilgrim ID & Tag Rectifier](09_pilgrim_id_rectifier/) | Homography, white balance, adaptive threshold | Left/right shadow difference | Lite |
| 10 | [HDR Exposure Fusion](10_hdr_fusion/) | Linearize, weighted merge, tone map | Clipped pixels % | Lite |
| 11 | [Build-Your-Own ISP](11_build_your_own_isp/) | Black level, demosaic, white balance, gamma | PSNR | Full |

(The numbering continues from Tier 1. Projects 8 and 12 of the plan are not part of this portfolio.)

## Optional camera calibration (Project 7)
Print a chessboard, take 10–20 photos at different angles with fixed focus, then:
```bash
python common/calibration.py --images calib_photos --cols 9 --rows 6 --square-mm 25 --output camera.npz
```
`--cols` and `--rows` count the **inner** corners. Pass the file to Project 7 with `--calib ../camera.npz`.
Calibration describes lens distortion; the project works without it.

## How to run
Tested with Python 3.14.
```bash
git clone https://github.com/Hagar-elserwi/cse381-computer-vision-portfolio
cd cse381-computer-vision-portfolio/cv-tier2-geometry-and-isp
pip install -r requirements.txt
cd 10_hdr_fusion
python main.py
```
Every project runs on photos placed in its own `dataset/` folder (not uploaded to GitHub); see the project's
README for what the folder should contain. Project 9 reuses the card finder of Tier 1 Project 1, so keep both
tier folders side by side.

## What has been tested
| Project | Tested on |
|---|---|
| 7 Parking Counter | 1 car-park photo (8 bays, 1 car) |
| 9 Tag Rectifier | pictures of mock tags (no phone photo of a printed tag yet) |
| 10 HDR Fusion | a real 5-photo bracket from the Empa HDR database (CC BY 4.0) |
| 11 Build-Your-Own ISP | 1 real photo and 1 real RAW frame, both from the Google HDR+ dataset (CC BY-SA) |

## Built with
Python · OpenCV · NumPy · Streamlit — CSE381 Computer Vision, MSA University
