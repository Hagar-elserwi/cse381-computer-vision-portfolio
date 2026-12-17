"""
Project 10: Multi-Exposure HDR Fusion - the vision functions.

THE BIG IDEA
  A camera cannot see a bright sky and a dark shadow in ONE photo: either the
  sky is pure white or the shadow is pure black. So we take several photos of
  the same scene, from dark to bright. In each photo, some parts are exposed
  well. We keep the well-exposed parts of every photo and merge them into one
  picture that shows both the sky and the shadow.

TOOLS USED
  The camera pipeline from the course: gamma (linearize the pixel values),
  then a weighted average, then tone mapping (Reinhard) to show the result on
  a normal screen. The clipped-pixel count is the score.

THE STEPS, IN ORDER
  Step 1  undo the gamma, so pixel values mean "amount of light"   -> linearize()
  Step 2  give each pixel a weight: trust the mid-tones            -> trust_weight()
  Step 3  divide by exposure time and take the weighted average    -> merge()
  Step 4  squeeze the big brightness range into a normal picture   -> tone_map()
  Score   how many pixels are pure black or pure white?            -> clipped_percent()
"""

import cv2
import numpy as np

GAMMA = 2.2        # a normal photo stores brightness with a curve of about 2.2


# ==============================================================================
# STEP 1: undo the gamma
# ==============================================================================
def linearize(image):
    """Turn pixel values (0-255) into amounts of light (0-1).

    Why: a photo stores brightness with a gamma curve, so twice the number does
    NOT mean twice the light. After this step it does, and only then can
    photos with different exposure times be compared and averaged."""
    return (image.astype(np.float32) / 255.0) ** GAMMA


# ==============================================================================
# STEP 2: how much do we trust each pixel?
# ==============================================================================
def trust_weight(image):
    """A weight from almost 0 to 1 for every pixel.

    A pixel close to black (too dark, only noise) or close to white (too bright,
    the information is lost) gets almost no weight. A pixel in the middle of the
    range gets the highest weight. We look at the worst color channel."""
    z = image.astype(np.float32) / 255.0                      # 0 = black, 1 = white
    weight = 1.0 - np.abs(2 * z - 1) ** 4                     # 1 in the middle, 0 at both ends
    return np.maximum(weight, 1e-4).min(axis=2, keepdims=True)


# ==============================================================================
# STEP 3: merge all photos into one picture of light
# ==============================================================================
def merge(images, times):
    """Weighted average of the amount of light in all photos.

    For each photo: light / exposure time = how bright the scene really is.
    A photo taken with a long time collected more light, so dividing by the time
    brings all photos to the same scale. Then each pixel is averaged with its
    trust weight, so every pixel comes mostly from the photos where it was
    exposed well. The result is a 'radiance map' (values can be far above 1)."""
    total, weights = 0, 0
    for image, time in zip(images, times):
        light = linearize(image) / time
        weight = trust_weight(image) * time          # a long exposure has less noise
        total = total + weight * light
        weights = weights + weight
    return (total / weights).astype(np.float32)


# ==============================================================================
# STEP 4: tone mapping (Reinhard)
# ==============================================================================
def tone_map(radiance, key=0.18):
    """Squeeze the huge brightness range into a normal 8-bit picture.

    1) Scale so an average-looking scene gets brightness `key` (0.18 = mid-gray;
       a bigger `key` makes the result brighter).
    2) Reinhard curve: dark values stay almost the same, very bright values are
       pressed gently toward 1, so nothing is cut off.
    3) Put the colors back and apply the gamma again for the screen."""
    luminance = radiance @ np.float32([0.0722, 0.7152, 0.2126])      # BGR -> brightness
    average = float(np.exp(np.log(luminance + 1e-6).mean()))          # typical brightness
    scaled = key / average * luminance
    white = np.percentile(scaled, 99.5)                               # the brightest 0.5% become white
    mapped = scaled * (1 + scaled / white ** 2) / (1 + scaled)        # the Reinhard curve
    color = radiance * (mapped / (luminance + 1e-6))[..., None]       # keep the original colors
    picture = np.clip(color, 0, 1) ** (1 / GAMMA) * 255 + 0.5
    return np.clip(picture, 0, 255).astype(np.uint8)


# ==============================================================================
# THE SCORE: clipped pixels
# ==============================================================================
def clipped_percent(image):
    """Share of pixels that are pure black (<= 5) or pure white (>= 250).
    Those pixels have lost their detail, so a smaller number is better."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(((gray <= 5) | (gray >= 250)).mean() * 100)
