# CSE381 Computer Vision — Portfolio

Computer vision projects built for the CSE381 / CSE5635 Computer Vision course at MSA University.
Every project has its own README with what it does, how to run it, a short result, its limitations
and what was learned.

| Folder | Projects | Weeks | Status |
|---|---|---|---|
| [cv-tier1-classical-vision](cv-tier1-classical-vision/) | 1–6: document scanner, lane detector, panorama stitcher, coin counter, bubble-sheet grader, court top-down view | 1–6 | Done |

Tier 1 uses classical vision only: filtering, edges, Hough transforms, homography and feature
matching. More tiers (camera geometry and deep learning) are planned and will be added here when they
are finished.

## How to run
Tested with Python 3.14 on Windows (PowerShell).
```powershell
git clone https://github.com/Hagar-elserwi/cse381-computer-vision-portfolio
cd cse381-computer-vision-portfolio/cv-tier1-classical-vision
pip install -r requirements.txt
cd 02_lane_detector
python main.py --demo
```
Project 2 has a built-in `--demo`. Projects 1, 3, 4, 5 and 6 have no demo: they run on photos placed in
their `dataset/` folder (`python main.py`).

## What has been tested
Projects 1–6 were run on real photos or pictures (see the Status table in the Tier 1 README).

## Data and privacy
Datasets and outputs are not uploaded (see `.gitignore`). No IDs, faces, licence plates or medical
images are committed; only small non-personal sample pictures appear in each project's `samples/`.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
