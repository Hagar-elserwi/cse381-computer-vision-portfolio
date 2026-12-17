# CV Tier 3 — Deep Vision Systems

Learned models for vision: transfer learning, comparison with a classical baseline, and interpretability.

| # | Project | Core idea | Key metric | Status |
|---|---|---|---|---|
| 13 | [Leaf-Disease Classifier](13_leaf_disease_classifier/) | kNN baseline vs transfer learning | Accuracy difference | Done |

![Result](13_leaf_disease_classifier/samples/demo_output.jpg)

## Result
Project 13 was run on real PlantVillage tomato photos (10 disease classes, 866 unseen test leaves, Kaggle GPU).

| Method | Test accuracy |
|---|---|
| Classical baseline (color + edge histograms, kNN) | 83.4% |
| Frozen MobileNetV2 + new last layer | **93.4%** |

## Shared module
`common/cnn_utils.py` holds the transfer-learning code used by Project 13: dataset splitting by class,
a MobileNetV2 with a frozen pretrained backbone and a new head, training with class weights, metrics and
occlusion maps.

**Transfer learning in one line:** reuse a network that already learned general shapes from millions of
images, and train only a small new last layer for the new classes.

## Files
| Path | What it is |
|---|---|
| `13_leaf_disease_classifier/` | Project 13: code, Kaggle notebook, README, result picture |
| `common/cnn_utils.py` | The shared transfer-learning code |
| `requirements.txt` | The packages to install |

## How to run
Tested with Python 3.14 on Windows (PowerShell).
```powershell
git clone https://github.com/Hagar-elserwi/cse381-computer-vision-portfolio
cd cse381-computer-vision-portfolio/cv-tier3-deep-vision-systems
pip install -r requirements.txt
cd 13_leaf_disease_classifier
python main.py train
```
`python main.py train` needs leaf photos in `dataset/leaves/<disease>/`; the project README explains how
to prepare them. The first run downloads the pretrained MobileNetV2 weights (about 14 MB), so it needs
internet. A GPU is optional: the big network is frozen, so a laptop CPU trains in minutes, and
`kaggle_notebook.ipynb` runs the same method on a free Kaggle GPU.

## Built with
Python · PyTorch · OpenCV · NumPy — CSE381 Computer Vision, MSA University
