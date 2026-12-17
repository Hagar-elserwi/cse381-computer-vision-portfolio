"""
Shared transfer-learning tools for Tier 3 (Projects 13, 14, 15, 16 and 18).

THE BIG IDEA (transfer learning)
  A network that was already trained on millions of photos (ImageNet) knows general
  shapes, edges and textures. We do NOT train it again. We FREEZE it and use it as a
  feature extractor: every photo becomes a list of 1280 numbers. Then we train only
  a small new last layer that turns these numbers into OUR classes.
  Because the big network is frozen, every photo goes through it only ONCE, and the
  small layer trains in seconds, even on a laptop CPU.

TOOLS USED
  MobileNetV2 (pretrained, frozen) + one new linear layer, softmax, cross-entropy
  loss with class weights, a train / validation / test split, a confusion matrix,
  precision, recall, and an occlusion map.

DATASET LAYOUT
  data/<class_name>/<image files>
"""

import glob
import os
import random

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")
MEAN = np.float32([0.485, 0.456, 0.406])      # the average color the pretrained network expects
STD = np.float32([0.229, 0.224, 0.225])
FEATURES = 1280                               # size of the feature list MobileNetV2 produces


# ==============================================================================
# DATASET: list the images and split them
# ==============================================================================
def list_dataset(root):
    """Return ([(image path, class number), ...], [class names]).
    Every sub-folder of `root` is one class."""
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    items = [(path, i) for i, c in enumerate(classes)
             for path in sorted(glob.glob(os.path.join(root, c, "*"))) if path.lower().endswith(IMAGE_TYPES)]
    if len(classes) < 2 or not items:
        raise SystemExit(f"'{root}' needs at least two class folders containing images.")
    return items, classes


def split_dataset(items, group_of=None, seed=42):
    """Split into train (70%), validation (15%) and test (15%), class by class.

    Test images must be NEVER seen in training, otherwise the score is fake.
    `group_of(path)` names the 'owner' of an image (a leaf, a patient, a video):
    all images of one owner stay in the same split, so near-duplicates cannot
    leak from training into the test set."""
    group_of = group_of or (lambda path: path)
    splits = ([], [], [])                                       # train, validation, test
    for label in sorted({l for _, l in items}):
        groups = {}
        for path, l in items:
            if l == label:
                groups.setdefault(group_of(path), []).append((path, l))
        keys = sorted(groups)
        random.Random(seed).shuffle(keys)
        n = len(keys)
        if n < 3:
            raise SystemExit("Each class needs at least 3 separate images (or videos / patients).")
        n_test, n_val = max(1, round(0.15 * n)), max(1, round(0.15 * n))
        for target, part in zip((2, 1, 0), (keys[:n_test], keys[n_test:n_test + n_val], keys[n_test + n_val:])):
            for key in part:
                splits[target].extend(groups[key])
    return splits


# ==============================================================================
# THE NETWORK: frozen MobileNetV2 + a new linear layer
# ==============================================================================
def to_tensor(image, size=224):
    """OpenCV picture (BGR, 0-255) -> the numbers the network expects:
    resize, BGR -> RGB, scale to 0-1, subtract the mean, divide by the std."""
    rgb = cv2.cvtColor(cv2.resize(image, (size, size)), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


class TransferModel(nn.Module):
    """Frozen pretrained backbone + one new linear layer (the 'head')."""

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.backbone = models.mobilenet_v2(weights=weights).features
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False                     # frozen: never changes
        self.head = nn.Linear(FEATURES, num_classes)            # the only part we train

    def features(self, x):
        """Photo -> list of 1280 numbers (average over the whole picture)."""
        return self.backbone(x).mean(dim=(2, 3))

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def extract_features(model, images, size=224, batch=32):
    """Run the frozen backbone over many photos, one time. Returns an array
    with one row of 1280 numbers per photo. If a GPU is available (for example
    on Kaggle) the big network runs on it; the small head always stays on the CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.backbone.to(device).eval()
    out = []
    for i in range(0, len(images), batch):
        x = torch.stack([to_tensor(im, size) for im in images[i:i + batch]]).to(device)
        out.append(model.features(x).cpu())
    return torch.cat(out)


def read_images(items):
    images = []
    for path, _ in items:
        image = cv2.imread(path)
        if image is None:
            raise SystemExit(f"Cannot read image: {path}")
        images.append(image)
    return images


# ==============================================================================
# PREDICTION AND SCORES
# ==============================================================================
@torch.no_grad()
def predict_probs(model, images, size=224, batch=32):
    """Probability of every class for every photo (each row adds up to 1)."""
    features = extract_features(model, images, size, batch)
    return torch.softmax(model.head(features), 1).numpy()


def report(truth, probs, classes):
    """Print accuracy, the confusion matrix, and precision / recall per class.

    Confusion matrix: row = true class, column = predicted class. A perfect
    model has numbers only on the diagonal.
    Precision = of the photos we called X, how many really are X.
    Recall    = of the photos that really are X, how many did we find."""
    predicted = probs.argmax(1)
    matrix = np.zeros((len(classes), len(classes)), int)
    np.add.at(matrix, (truth, predicted), 1)
    accuracy = float((predicted == truth).mean())
    print(f"Test accuracy: {accuracy:.1%} on {len(truth)} images")
    print("Confusion matrix (rows = truth, columns = predicted):")
    for name, row in zip(classes, matrix):
        print(f"  {name[:22]:>22s} " + " ".join(f"{v:4d}" for v in row))
    for i, name in enumerate(classes):
        precision = matrix[i, i] / max(1, matrix[:, i].sum())
        recall = matrix[i, i] / max(1, matrix[i].sum())
        print(f"  {name[:22]:>22s}  precision {precision:.2f}  recall {recall:.2f}")
    result = {"accuracy": accuracy, "matrix": matrix}
    if len(classes) == 2 and 0 < truth.sum() < len(truth):      # AUC only for two classes
        positive, negative = probs[truth == 1, 1], probs[truth == 0, 1]
        wins = (positive[:, None] > negative[None, :]).mean() + 0.5 * (positive[:, None] == negative[None, :]).mean()
        result["auc"] = float(wins)
        print(f"AUC: {wins:.3f}")
    return result


# ==============================================================================
# TRAINING
# ==============================================================================
def train(data, model_path, epochs=30, lr=1e-2, pretrained=True, size=224, group_of=None):
    """Train the new layer and return the test result.

    1) split the data;  2) run every photo through the frozen backbone ONCE;
    3) train the linear layer on those numbers. A class with fewer photos gets a
    bigger weight in the loss, so rare classes are not ignored;
    4) keep the epoch with the best validation accuracy;  5) score on the test set."""
    torch.manual_seed(42)
    random.seed(42)
    items, classes = list_dataset(data)
    train_items, val_items, test_items = split_dataset(items, group_of)
    print(f"{len(classes)} classes: {len(train_items)} train, {len(val_items)} validation, {len(test_items)} test images")

    model = TransferModel(len(classes), pretrained)
    print("Extracting features with the frozen network (once) ...")
    x_train = extract_features(model, read_images(train_items), size)
    x_val = extract_features(model, read_images(val_items), size)
    y_train = torch.tensor([l for _, l in train_items])
    y_val = np.array([l for _, l in val_items])

    counts = np.bincount(y_train.numpy(), minlength=len(classes))
    weights = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=lr)

    best, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.head.train()
        order = torch.randperm(len(y_train))
        total = 0.0
        for i in range(0, len(order), 32):                      # mini-batches of 32
            pick = order[i:i + 32]
            optimizer.zero_grad()
            loss = loss_fn(model.head(x_train[pick]), y_train[pick])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(pick)
        with torch.no_grad():
            score = float((model.head(x_val).argmax(1).numpy() == y_val).mean())
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch}/{epochs}  loss {total / len(y_train):.3f}  validation accuracy {score:.1%}")
        if score >= best:
            best, best_state = score, {k: v.clone() for k, v in model.head.state_dict().items()}
    model.head.load_state_dict(best_state)

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    torch.save({"head": model.head.state_dict(), "classes": classes, "size": size}, model_path)
    test_images = read_images(test_items)
    probs = predict_probs(model, test_images, size)
    result = report(np.array([l for _, l in test_items]), probs, classes)
    result.update(classes=classes, test_items=test_items, probs=probs,
                  truth=np.array([l for _, l in test_items]), model=model)
    print(f"Model saved to {model_path}")
    return result


def load_model(path):
    """Rebuild the model from a saved file (the backbone comes from the pretrained weights)."""
    if not os.path.exists(path):
        raise SystemExit(f"Model not found: {path}. Train it first.")
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = TransferModel(len(data["classes"]), pretrained=True)
    model.head.load_state_dict(data["head"])
    return model.eval(), data["classes"], data["size"]


# ==============================================================================
# INTERPRETABILITY: occlusion map
# ==============================================================================
def occlusion_map(model, image, target, size=224, grid=8):
    """Which part of the photo did the decision depend on?

    We cover one square of a grid x grid pattern with the average color, one at a
    time, and see how much the probability of the chosen class drops. A big drop
    means that square was important. The drops are drawn as a red-yellow heat map."""
    base = cv2.resize(image, (size, size))
    step = size // grid
    variants = [base]
    for row in range(grid):
        for col in range(grid):
            covered = base.copy()
            covered[row * step:(row + 1) * step, col * step:(col + 1) * step] = base.mean(axis=(0, 1))
            variants.append(covered)
    probs = predict_probs(model, variants, size)[:, target]
    drop = np.clip(probs[0] - probs[1:], 0, None).reshape(grid, grid).astype(np.float32)
    heat = cv2.resize(drop / max(drop.max(), 1e-6), (image.shape[1], image.shape[0]))
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.6, colored, 0.4, 0)
