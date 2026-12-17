"""
Project 13: Leaf-Disease Classifier - the classical baseline and data preparation.

THE BIG IDEA
  Before using a neural network, we build a simple classical method with the tools
  from the first weeks, so we know how much the network really adds. If a simple
  method already scores 90%, a network that scores 92% is not a big win.

TOOLS USED
  Classical baseline: HSV color histogram + edge-direction histogram (the idea of
  HOG), classified by k-nearest neighbours (cv2.ml.KNearest).

THE STEPS
  Step 1  describe a leaf photo with a short list of numbers   -> features()
  Step 2  find the most similar training leaves and let them vote -> knn_predict()
  Extra   copy a small, balanced subset of a big dataset         -> prepare_subset()
"""

import glob
import os
import random
import shutil

import cv2
import numpy as np


# ==============================================================================
# STEP 1: describe a photo with numbers
# ==============================================================================
def features(image):
    """A short list of numbers (about 160) that describes a leaf photo.

    1) COLOR: a histogram of hue and saturation (HSV). A healthy leaf is green;
       a rusty or spotted leaf has brown, yellow or black areas.
    2) TEXTURE: a histogram of edge directions, weighted by edge strength. Spots
       and lesions create many edges, a smooth leaf creates few.
    Both histograms are divided by their total, so photo size does not matter."""
    image = cv2.resize(image, (128, 128))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    color = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    magnitude, angle = cv2.cartToPolar(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    texture = np.histogram(angle, bins=16, range=(0, 2 * np.pi), weights=magnitude)[0]
    return np.float32(np.concatenate([color / color.sum(), texture / max(texture.sum(), 1)]))


# ==============================================================================
# STEP 2: k-nearest neighbours
# ==============================================================================
def knn_predict(train_items, test_items, k=5):
    """For every test photo: find the k most similar training photos (smallest
    distance between their feature lists) and take a vote. Returns class numbers."""
    x_train = np.stack([features(cv2.imread(p)) for p, _ in train_items])
    y_train = np.float32([l for _, l in train_items])
    x_test = np.stack([features(cv2.imread(p)) for p, _ in test_items])
    knn = cv2.ml.KNearest_create()
    knn.train(x_train, cv2.ml.ROW_SAMPLE, y_train)
    _, result, _, _ = knn.findNearest(x_test, min(k, len(x_train)))
    return result.ravel().astype(int)


# ==============================================================================
# EXTRA: take a small balanced subset of a big dataset
# ==============================================================================
def prepare_subset(source, destination, per_class=150, prefix=None, seed=42):
    """Copy `per_class` random photos from every class folder of `source` into
    `destination`. `prefix` keeps only the classes whose folder name starts with it
    (for example 'Tomato'). A small, balanced set trains fast and keeps the data
    folder small."""
    classes = sorted(d for d in os.listdir(source)
                     if os.path.isdir(os.path.join(source, d)) and (prefix is None or d.startswith(prefix)))
    if not classes:
        raise SystemExit(f"No class folders starting with '{prefix}' in {source}")
    for name in classes:
        photos = sorted(p for p in glob.glob(os.path.join(source, name, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png")))
        random.Random(seed).shuffle(photos)
        target = os.path.join(destination, name)
        os.makedirs(target, exist_ok=True)
        for photo in photos[:per_class]:
            shutil.copy(photo, target)
        print(f"{name}: copied {min(per_class, len(photos))} of {len(photos)}")
    return destination
