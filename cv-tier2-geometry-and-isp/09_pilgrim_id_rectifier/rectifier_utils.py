"""
Project 9: ID & Luggage-Tag Rectifier - the vision functions.

THE BIG IDEA
  A tag or ID card photographed outdoors has three problems: it is tilted, the
  sun gives it a color cast (for example orange), and a hard shadow lies across
  it. This project fixes all three, so the text can be read.
  The first part (find the card, flatten it) is exactly Project 1, the document
  scanner, so that code is reused instead of written again.

TOOLS USED 
  Project 1: Gaussian blur, Canny, contours + approxPolyDP, homography.
  New here:  white balance (a simple camera-pipeline step), adaptive threshold.

THE STEPS, IN ORDER
  Step 1  find the 4 corners of the card (Project 1)       -> find_card()
  Step 2  flatten the card with a homography (Project 1)   -> flatten_card()
  Step 3  white balance: remove the color cast             -> white_balance()
  Step 4  adaptive threshold: black text on white,
          even with a shadow across the card               -> make_readable()
  Check   does a shadow still change the result?           -> ink_share_difference()
"""

import os
import sys

import cv2
import numpy as np

# Reuse the Project 1 code (document scanner) from the Tier 1 folder.
SCANNER_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..", "..", "cv-tier1-classical-vision", "01_document_scanner")
sys.path.insert(0, SCANNER_FOLDER)
from scanner_utils import (find_document_corners,                 # noqa: E402
                           rectify_perspective, resize_for_detection)


# ==============================================================================
# STEPS 1 and 2: find the card and flatten it (Project 1)
# ==============================================================================
def find_card(image):
    """The 4 corners of the card in the full photo, or None if it was not found."""
    small, scale = resize_for_detection(image)
    corners = find_document_corners(small, prefer_large=True)      # cards often have big printed text
    return None if corners is None else corners * scale


def flatten_card(image, corners):
    """Stretch the card into a straight rectangle."""
    return rectify_perspective(image, corners)


# ==============================================================================
# STEP 3: white balance
# ==============================================================================
def white_balance(image, percentile=90):
    """Remove the color cast of the light.

    Idea: the brightest pixels of a card are its white paper, and paper should
    be neutral (equal blue, green and red). We take the average color of the
    brightest 10% of the pixels and scale each color channel so that this
    average becomes gray. Orange light, for example, makes red too strong, so
    red is scaled down and blue is scaled up."""
    pixels = image.reshape(-1, 3).astype(np.float32)
    brightness = pixels.sum(axis=1)
    paper = pixels[brightness >= np.percentile(brightness, percentile)].mean(axis=0)
    gains = paper.mean() / np.maximum(paper, 1)                      # one multiplier per channel
    return np.clip(image * gains, 0, 255).astype(np.uint8)


# ==============================================================================
# STEP 4: readable black text on white, even with a shadow
# ==============================================================================
def make_readable(card):
    """Black text on white paper (adaptive threshold, as in the document scanner).
    Every small neighbourhood decides black or white by itself, so a shadow over
    half of the card does not turn that half black."""
    gray = cv2.cvtColor(white_balance(card), cv2.COLOR_BGR2GRAY)
    # The neighbourhood must be bigger than the THICKEST letter strokes, or big
    # letters come out hollow. Tags have large print, so we use 1/8 of the card height.
    block_size = max(21, gray.shape[0] // 8)
    if block_size % 2 == 0:
        block_size += 1                                   # OpenCV needs an odd number
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block_size, 10)


# ==============================================================================
# CHECK: how much does the shadow still matter?
# ==============================================================================
def ink_share_difference(black_and_white):
    """Compare the share of black pixels in the left and right half of the card.
    0% = both halves look the same. A big number means one half (usually the
    shadowed one) came out much darker than the other.
    It is meaningful when the text is spread over the whole card."""
    width = black_and_white.shape[1]
    left = float((black_and_white[:, :width // 2] == 0).mean())
    right = float((black_and_white[:, width // 2:] == 0).mean())
    return abs(left - right)


def global_threshold(card):
    """For comparison only: ONE threshold (Otsu) for the whole card. A shadow
    makes this fail, which is why adaptive threshold is used instead."""
    gray = cv2.GaussianBlur(cv2.cvtColor(white_balance(card), cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return result
