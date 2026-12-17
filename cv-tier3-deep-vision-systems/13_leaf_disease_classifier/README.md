# Project 13 — Leaf-Disease Classifier

Names a plant-leaf disease from a photo (tomato leaves in the example). It trains two classifiers on the
same photos, a classical baseline and a transfer-learned neural network, and compares them on photos
neither has seen.

![Result](samples/demo_output.jpg)

*Four test leaves (top) with the attention map of the network (bottom). Red marks the area the decision
depends on most; it lies on the diseased spots. Leaves: PlantVillage.*

## The big idea
Before using a neural network, a simple classical method gives a reference point: if a simple method already
scores 90%, a network that scores 92% is not a big win. The network is not trained from scratch. A
MobileNetV2 that was already trained on millions of photos (ImageNet) is **frozen** and used as a feature
extractor, and only a small new last layer is trained for the disease classes. Every photo passes through the
big network only once, so the training takes minutes on a laptop CPU.

## How it works
| Step | What the program does | tool |
|---|---|---|
| 1. Data | Copies a small balanced subset (for example 150 to 600 photos per class) and splits it into train (70%), validation (15%) and test (15%), class by class | train / validation / test split |
| 2. Baseline | Describes a leaf by an HSV color histogram plus an edge-direction histogram, then lets the 5 most similar training leaves vote | color histograms, Sobel edges, k-nearest neighbours |
| 3. Transfer learning | Frozen MobileNetV2 gives 1280 numbers per photo; a new linear layer is trained on them. Classes with fewer photos get a bigger weight in the loss | transfer learning, cross-entropy loss |
| 4. Comparison | Both are scored on the same unseen test photos: accuracy, confusion matrix, precision and recall per class | confusion matrix, precision, recall |
| 5. Occlusion map | Covers one square of the photo at a time and shows where the probability drops most, so the area the decision depends on is visible | interpretability |

## Files
| File | What it is |
|---|---|
| `leaf_utils.py` | The classical baseline and the subset copier, with plain-language comments |
| `main.py` | The program that is run: `prepare`, `train`, `predict` |
| `../common/cnn_utils.py` | The shared transfer-learning code (split, frozen network, training, scores, occlusion map) |
| `kaggle_notebook.ipynb` | The same method as a notebook for a free Kaggle GPU, written in nine sections, each explained before its code |
| `requirements.txt` | The packages to install |
| `dataset/` | The leaf photos |

## How to run
```bash
pip install -r requirements.txt
python main.py prepare --source <PlantVillage folder> --prefix Tomato --per-class 150
python main.py train                                 # trains on dataset/leaves/<disease>/*.jpg
python main.py predict --image leaf.jpg --occlusion
```
The first training run downloads the pretrained MobileNetV2 weights (about 14 MB), so it needs internet.
Results are saved in `output/`: the model, `test_examples.jpg` (test leaves with the attention map of the
network) and, for `predict`, `occlusion.png`.

## Kaggle notebook
`kaggle_notebook.ipynb` runs the same method on a free Kaggle GPU without any files to upload. It is written
in nine sections, and each section starts with a short explanation of what it does:

1. Libraries and settings
2. Find the dataset
3. Choose the photos and split them into train, validation and test
4. The classical baseline
5. The frozen network
6. Training the new last layer
7. The scores
8. The attention map (occlusion)
9. Run everything and show the result

To use it: create a Kaggle notebook and import the file, add the PlantVillage dataset
(`emmarex/plantdisease`) as input, set the accelerator to GPU, turn Internet on (the pretrained weights are
downloaded once) and press Run All. It writes `test_examples.jpg` and the trained head `leaf_model.pt`.

The notebook is a self-contained copy of the method: it does not import the `.py` files and reads the photos
directly from Kaggle's input folder, so it has no `prepare` or `predict` step. The numbers below come from the
`.py` version and the first run on Kaggle; a rerun of the notebook can differ slightly.

## Data
The PlantVillage leaf images (Hughes and Salathé, 2015), in the Kaggle copy `emmarex/plantdisease`. The 10
tomato classes were used, with up to 600 photos per class (5,773 photos in total). The folder layout is
`dataset/leaves/<disease>/*.jpg`. The dataset is not uploaded to GitHub; the only PlantVillage photos in this
repository are the four small example leaves in the result picture. The dataset keeps the terms of its
authors (Hughes and Salathé, "An open access repository of images on plant health to enable the development
of mobile disease diagnostics", 2015).

## Result
Both classifiers were scored on the same 866 test leaves that neither had seen (10 tomato classes, run on a
Kaggle GPU).

| Method | Test accuracy |
|---|---|
| Classical baseline (color + edge histograms, kNN) | 83.4% |
| Frozen MobileNetV2 + new last layer | **93.4%** |

The network is **10.0 points** better than the baseline. It finds mosaic virus (precision and recall 1.00) and
yellow leaf curl virus (precision 1.00, recall 0.99) almost perfectly. The most frequent mistake is late blight
read as early blight (9 of 90 late-blight leaves); early blight has the lowest precision (0.82). Validation
accuracy was about 91%.

## Limitations
- PlantVillage photos are taken on a plain background, so accuracy on photos taken in a field is usually much
  lower.
- Several photos can show the same leaf, so a random split may put near-duplicates in training and test, which
  makes the scores optimistic.
- The model always picks one of its known classes, even for a photo that is not a leaf of that plant.
- Only tomato classes were used, and only one split was tried, so the scores have no error bars.

## What I learned
A classical baseline gives a fair reference point for judging how much transfer learning really adds. Test
images must stay unseen, and good scores on clean dataset photos do not guarantee good results in a real field.

## Built with
Python · PyTorch · OpenCV · NumPy — CSE381 Computer Vision, MSA University
