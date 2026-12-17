"""
Project 13: Leaf-Disease Classifier - the program you run.

WHAT IT DOES
  It trains two classifiers on leaf photos and compares them on photos neither has
  seen: (1) a classical baseline (color + edge histograms, k-nearest neighbours),
  (2) transfer learning (frozen MobileNetV2 + a new last layer).

HOW TO RUN
  python main.py prepare --source <PlantVillage color folder> --prefix Tomato --per-class 150
  python main.py train                       (uses dataset/leaves/<disease>/*.jpg)
  python main.py predict --image leaf.jpg --occlusion
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import cnn_utils                              # noqa: E402
from leaf_utils import knn_predict, prepare_subset      # noqa: E402


def short(name):
    """'Tomato___Late_blight' or 'Tomato_Late_blight' -> 'Late blight'
    (a leading plant name such as 'Tomato' is dropped)"""
    if name[:1].isupper() and "_" in name:
        name = name.split("_", 1)[1]
    return name.strip("_").replace("_", " ")


# ==============================================================================
# TRAIN: baseline first, then the network, then the comparison
# ==============================================================================
def train(args):
    items, _ = cnn_utils.list_dataset(args.data)
    train_items, _, test_items = cnn_utils.split_dataset(items)
    truth = np.array([l for _, l in test_items])

    baseline = float((knn_predict(train_items, test_items) == truth).mean())
    print(f"Baseline kNN test accuracy: {baseline:.1%}\n")

    result = cnn_utils.train(args.data, args.model, args.epochs)
    print(f"\nCNN: {result['accuracy']:.1%}  vs  kNN baseline: {baseline:.1%}  "
          f"(difference {100 * (result['accuracy'] - baseline):+.1f} points)")

    # a picture of some test leaves with the attention map of the network
    os.makedirs(args.output, exist_ok=True)
    tiles, shown = [], set()
    for (path, label), probs in zip(result["test_items"], result["probs"]):
        if label in shown or len(shown) >= 4:
            continue
        shown.add(label)
        image = cv2.resize(cv2.imread(path), (256, 256))
        guess = int(probs.argmax())
        heat = cnn_utils.occlusion_map(result["model"], image, guess)
        text = f"true: {short(result['classes'][label])[:20]}"
        text2 = f"pred: {short(result['classes'][guess])[:20]} {probs[guess]:.0%}"
        for tile in (image, heat):
            cv2.rectangle(tile, (0, 0), (256, 38), (0, 0, 0), -1)
            cv2.putText(tile, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(tile, text2, (4, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0) if guess == label else (0, 0, 255), 1)
        tiles.append(np.vstack([image, heat]))
    cv2.imwrite(os.path.join(args.output, "test_examples.jpg"), np.hstack(tiles))
    print(f"Saved test_examples.jpg in '{args.output}'")


# ==============================================================================
# PREDICT: one leaf photo
# ==============================================================================
def predict(args):
    model, classes, size = cnn_utils.load_model(args.model)
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    probs = cnn_utils.predict_probs(model, [image], size)[0]
    for i in np.argsort(probs)[::-1][:3]:
        print(f"{short(classes[i]):28s} {probs[i]:.1%}")
    if args.occlusion:
        os.makedirs(args.output, exist_ok=True)
        cv2.imwrite(os.path.join(args.output, "occlusion.png"),
                    cnn_utils.occlusion_map(model, image, int(probs.argmax()), size))
        print(f"Saved occlusion.png in '{args.output}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leaf disease classifier")
    parser.add_argument("command", choices=["prepare", "train", "predict"])
    parser.add_argument("--data", default="dataset/leaves", help="folder with one sub-folder per disease")
    parser.add_argument("--model", default="output/leaf_model.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--source", help="prepare: the full dataset folder (one folder per class)")
    parser.add_argument("--prefix", help="prepare: keep only classes starting with this (e.g. Tomato)")
    parser.add_argument("--per-class", type=int, default=150, help="prepare: photos kept per class")
    parser.add_argument("--image", help="predict: the leaf photo")
    parser.add_argument("--occlusion", action="store_true", help="predict: also save an attention map")
    parser.add_argument("--output", default="output")
    args = parser.parse_args()

    if args.command == "prepare":
        if not args.source:
            parser.error("prepare needs --source")
        prepare_subset(args.source, args.data, args.per_class, args.prefix)
    elif args.command == "train":
        train(args)
    else:
        if not args.image:
            parser.error("predict needs --image")
        predict(args)
