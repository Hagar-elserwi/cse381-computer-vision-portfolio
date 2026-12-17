"""
Project 11: Build-Your-Own ISP - the vision functions.

THE BIG IDEA
  A camera sensor does not record a finished photo. It records raw numbers: every
  pixel sees only ONE color (red, green or blue), through a color filter. The
  camera's "image signal processor" (ISP) turns those numbers into the photo we
  know, in a few simple stages. This project builds those stages ourselves, so
  you can look at the picture after each stage.

  We have no RAW files from a real sensor, so we SIMULATE one: we take a normal
  photo, throw away two of the three colors at every pixel (the RGGB pattern),
  add the sensor's black level and a little noise. Then our ISP must rebuild the
  photo, and we compare it with the original.

TOOLS USED (the camera pipeline from the course)
  black level, demosaicing, gray-world white balance, gamma correction, and
  PSNR for the score.

THE STEPS, IN ORDER
  Step 0  make a fake RAW mosaic from a photo         -> simulate_raw()
  Step 1  subtract the black level                    -> black_level()
  Step 2  demosaic: guess the 2 missing colors        -> demosaic()
  Step 3  white balance (gray-world)                  -> white_balance()
  Step 4  gamma correction for the screen             -> gamma_correct()
  Score   how close is the result to the original?    -> psnr()
"""

import cv2
import numpy as np

BLACK_LEVEL = 64      # a real sensor never reads exactly 0 in the dark
WHITE_LEVEL = 1023    # biggest value of a 10-bit sensor
GAMMA = 2.2           # a normal screen expects brightness with this curve


# ==============================================================================
# STEP 0: simulate the RAW mosaic of a sensor (RGGB pattern)
# ==============================================================================
def simulate_raw(bgr, noise=2.0, seed=0):
    """Turn a normal photo into the numbers a sensor would record.

    Each pixel keeps ONE color, in this repeating 2x2 pattern:
          R G R G ...
          G B G B ...
    1) undo the gamma, because a sensor measures real light (linear), not gamma;
    2) make red and blue weaker than green (a sensor sees green best), so the
       white balance stage has something to fix;
    3) keep one color per pixel; 4) add the black level and some noise."""
    bgr = bgr[: bgr.shape[0] // 2 * 2, : bgr.shape[1] // 2 * 2]       # the pattern needs even sizes
    linear = (bgr.astype(np.float32) / 255) ** GAMMA
    linear = linear * np.float32([0.6, 1.0, 0.5])                     # (blue, green, red) strength

    raw = np.empty(bgr.shape[:2], np.float32)
    raw[0::2, 0::2] = linear[0::2, 0::2, 2]       # R
    raw[0::2, 1::2] = linear[0::2, 1::2, 1]       # G
    raw[1::2, 0::2] = linear[1::2, 0::2, 1]       # G
    raw[1::2, 1::2] = linear[1::2, 1::2, 0]       # B

    raw = raw * (WHITE_LEVEL - BLACK_LEVEL) + BLACK_LEVEL
    raw += np.random.default_rng(seed).normal(0, noise, raw.shape)
    return np.clip(raw, 0, WHITE_LEVEL).astype(np.uint16)


# ==============================================================================
# OPTIONAL: read a REAL RAW file (.dng) from a camera or phone
# ==============================================================================
def load_dng(path):
    """Return (mosaic, black level, white level, pattern) of a real RAW file.

    A real file tells us its own black level, white level and color pattern, so
    we read them instead of using our fixed numbers. This one function needs the
    extra package `rawpy` (it is not part of the course); everything else here
    uses only OpenCV and NumPy."""
    import rawpy                                                # only needed for real RAW files

    with rawpy.imread(path) as raw:
        mosaic = raw.raw_image_visible.copy()
        black = int(np.mean(raw.black_level_per_channel))
        white = int(raw.white_level)
        letters = raw.color_desc.decode()                       # for example 'RGBG'
        colors = [[letters[raw.raw_pattern[y][x]] for x in range(2)] for y in range(2)]
    pattern = "".join(colors[0] + colors[1])                    # top row, then bottom row, e.g. 'BGGR'
    return mosaic, black, white, pattern


# ==============================================================================
# STEP 1: black level
# ==============================================================================
def black_level(raw, black=BLACK_LEVEL, white=WHITE_LEVEL):
    """Subtract the sensor's 'zero' value and scale everything to 0..1.
    Without this, black parts of the photo look gray and washed out."""
    return np.clip((raw.astype(np.float32) - black) / (white - black), 0, 1)


# ==============================================================================
# STEP 2: demosaicing
# ==============================================================================
def demosaic(mosaic, pattern="RGGB"):
    """Each pixel knows only one color. We fill in the two missing colors from the
    neighbours (OpenCV does this). The result has 3 colors at every pixel.
    `pattern` = the colors of the top-left 2x2 block, row by row. OpenCV names
    the patterns differently from us, so RGGB is 'BayerBG', BGGR is 'BayerRG'..."""
    opencv_code = {"RGGB": cv2.COLOR_BayerBG2BGR, "BGGR": cv2.COLOR_BayerRG2BGR,
                   "GRBG": cv2.COLOR_BayerGB2BGR, "GBRG": cv2.COLOR_BayerGR2BGR}[pattern]
    as16 = (mosaic * 65535).astype(np.uint16)
    return cv2.cvtColor(as16, opencv_code).astype(np.float32) / 65535


# ==============================================================================
# STEP 3: white balance (gray-world rule)
# ==============================================================================
def white_balance(image, strength=1.0):
    """Gray-world rule: in a normal scene the average color should be gray.
    So we scale red and blue until their average equals the green average.
    strength 0 = no correction, 1 = full correction."""
    averages = image.reshape(-1, 3).mean(axis=0)                   # average blue, green, red
    gains = averages[1] / np.maximum(averages, 1e-6)               # make every average equal to green
    return np.clip(image * (1 + strength * (gains - 1)), 0, 1).astype(np.float32)


# ==============================================================================
# STEP 4: gamma correction
# ==============================================================================
def gamma_correct(image, gamma=GAMMA):
    """Sensor values are linear, but screens and our eyes want a curve that makes
    the dark tones brighter. Raising to the power 1/gamma does that."""
    return (np.clip(image, 0, 1) ** (1 / gamma) * 255 + 0.5).astype(np.uint8)


# ==============================================================================
# All stages together (returns every stage, so each one can be shown)
# ==============================================================================
def auto_brightness(image, target=0.18):
    """Real RAW data is often dark (the camera under-exposes on purpose to keep
    the sky). We multiply everything by one number, so the average brightness
    becomes 0.18 (mid-gray in linear light)."""
    return np.clip(image * (target / max(float(image.mean()), 1e-6)), 0, 1).astype(np.float32)


def run_pipeline(raw, wb_strength=1.0, gamma=GAMMA, black=BLACK_LEVEL, white=WHITE_LEVEL,
                 pattern="RGGB", brighten=False):
    """Return a list of (name, 8-bit color picture) for every stage.
    The defaults fit our simulated mosaic; a real RAW file brings its own
    black level, white level and pattern (see load_dng)."""
    leveled = black_level(raw, black, white)
    color = demosaic(leveled, pattern)
    balanced = white_balance(color, wb_strength)
    if brighten:
        balanced = auto_brightness(balanced)
    final = gamma_correct(balanced, gamma)

    def to_8bit(x):
        return (x * 255 + 0.5).astype(np.uint8)

    return [
        ("0 RAW mosaic", cv2.cvtColor(to_8bit(raw.astype(np.float32) / white), cv2.COLOR_GRAY2BGR)),
        ("1 Black level", cv2.cvtColor(to_8bit(leveled), cv2.COLOR_GRAY2BGR)),
        ("2 Demosaic", to_8bit(color)),
        ("3 White balance", to_8bit(balanced)),
        ("4 Gamma (final)", final),
    ]


# ==============================================================================
# THE SCORE: PSNR
# ==============================================================================
def psnr(a, b):
    """Peak signal-to-noise ratio in dB: how close two pictures are.
    A higher number means closer (above about 30 dB is already very close)."""
    return float(cv2.PSNR(a, b))
