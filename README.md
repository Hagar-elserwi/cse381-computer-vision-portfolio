# CSE381 Computer Vision — Portfolio

Computer vision projects built for the CSE381 / CSE5635 Computer Vision course at MSA University.
Every project has its own README with what it does, how to run it, a short result, its limitations
and what was learned.

| Folder | Projects | Weeks | Status |
|---|---|---|---|
| [cv-tier1-classical-vision](cv-tier1-classical-vision/) | 1–6: document scanner, lane detector, panorama stitcher, coin counter, bubble-sheet grader, court top-down view | 1–6 | Done |
| [cv-tier2-geometry-and-isp](cv-tier2-geometry-and-isp/) | 7, 9, 10, 11: parking counter, ID/tag rectifier, HDR fusion, build-your-own ISP | 8–10 | Done |

Tier 1 uses classical vision only: filtering, edges, Hough transforms, homography and feature
matching. Tier 2 covers the camera pipeline: homography, white balance, HDR, demosaicing and gamma.
A further tier (deep learning) is planned and will be added here when it is finished.

## How to run
Tested with Python 3.14 on Windows (PowerShell).
```powershell
git clone https://github.com/Hagar-elserwi/cse381-computer-vision-portfolio
cd cse381-computer-vision-portfolio/cv-tier1-classical-vision
pip install -r requirements.txt
cd 02_lane_detector
python main.py --demo
```
Project 2 has a built-in `--demo`. All other projects run on photos placed in their `dataset/` folder
(`python main.py`). Tier 2 has its own `requirements.txt`; see its README.

## What has been tested
Projects 1–6 and 7, 9, 10, 11 were run on real photos or pictures (see the status table in each tier's
README). Project 11 also ran on a real phone RAW frame, and Project 10 on a real exposure bracket.

## Data and privacy
Datasets and outputs are not uploaded (see `.gitignore`). No IDs, faces, licence plates or medical
images are committed; only small non-personal sample pictures appear in each project's `samples/`.
Photos from public datasets are credited in the project README that uses them.

## Built with
Python · OpenCV · NumPy · Streamlit — CSE381 Computer Vision, MSA University
