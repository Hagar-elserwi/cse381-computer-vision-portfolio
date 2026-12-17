"""
Project 4: Coin Counter - the vision functions.

THE BIG IDEA
  Coins are circles. We find every circle in the photo, and that gives the
  COUNT. If we also know the real size of one object in the photo (a paper
  disc, for example), we can turn pixels into millimetres, work out each
  coin's real size, and name it from a table of known coins.

TOOLS USED 
  grayscale, Gaussian blur, Hough circle transform (HoughCircles),
  drawing functions. (The optional color check uses HSV color.)

THE STEPS, IN ORDER
  Step 1  find all the circles                   -> find_circles()
  Step 2  turn pixels into millimetres (optional) -> measure_coins()
  Step 3  name each coin by its size (optional)   -> measure_coins()
  Step 4  draw numbers and the total              -> draw_results()
"""

import cv2
import numpy as np

# Known coins: name -> (diameter in millimetres, value in EGP, two metals?).
# Only used when you give a reference size with --ref-mm.
#
# Sizes taken from coin catalogs (UCoin / Numista pages and Wikipedia, as found by
# a web search; the catalog pages themselves could not be opened by the program):
#   1 pound 2005      bimetal (brass center, copper-nickel ring)  25 mm
#   50 piastres 2005  solid brass                                 24.8 mm
#   5 piastres        copper-aluminium                            23 mm
# 10, 20 and 25 piastres are NOT here because no size was found: measure your own coins
# with a ruler and add them. Old issues have other sizes, so check yours.
COINS = {
    "1 pound": (25.0, 1.00, True),
    "50 piastres": (24.8, 0.50, False),
    "5 piastres": (23.0, 0.05, False),
}


# ==============================================================================
# STEP 1: find all the circles
# ==============================================================================
def find_circles(image, max_radius=0.14):
    """Returns a list of circles, each as (x, y, radius) in pixels.

    Blur first: the engraving on a coin has many tiny edges, and the blur
    smooths them so the coin looks like one round shape.
    Then every edge pixel 'votes' for the circle centers it could belong to;
    places with many votes are real circles.

    max_radius = the biggest coin radius, as a fraction of the photo's short
    side. Keeping it small stops the vote from finding huge false circles that
    span several touching coins. (The reference disc is bigger than the coins,
    so main.py allows a larger value when you use one.)"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    short_side = min(gray.shape)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT,
        dp=1.2,                          # voting grid resolution
        minDist=short_side * 0.12,       # two coin centers cannot be closer than this
        param1=100,                      # Canny edge threshold used inside
        param2=30,                       # votes needed (lower = more circles, more mistakes)
        minRadius=int(short_side * 0.03),
        maxRadius=int(short_side * max_radius))
    if circles is None:
        return np.empty((0, 3))
    return remove_false_circles(circles[0])


def remove_false_circles(circles):
    """Sometimes the vote finds a circle INSIDE a coin (a pattern on its face)
    or one that sits across two coins. A real coin never has its center inside
    a bigger coin, so we drop every circle whose center is inside a bigger circle."""
    keep = []
    for i, (x, y, r) in enumerate(circles):
        inside_bigger = False
        for j, (x2, y2, r2) in enumerate(circles):
            if i != j and r2 > r and np.hypot(x - x2, y - y2) < r2:
                inside_bigger = True
        if not inside_bigger:
            keep.append((x, y, r))
    return np.array(keep, dtype=float).reshape(-1, 3)


# ==============================================================================
# STEPS 2 and 3: real size in millimetres, and the coin's name
# ==============================================================================
def two_tone_score(image, x, y, r):
    """Is the coin's middle a different color from its outer ring?
    (Two-metal coins are.) Compares the color strength (saturation) of the
    center with the ring. A big number = two-metal coin."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    center = np.zeros(hsv.shape[:2], np.uint8)
    ring = np.zeros(hsv.shape[:2], np.uint8)
    cv2.circle(center, (int(x), int(y)), int(r * 0.45), 255, -1)    # filled middle
    cv2.circle(ring, (int(x), int(y)), int(r * 0.9), 255, -1)       # outer disc...
    cv2.circle(ring, (int(x), int(y)), int(r * 0.75), 0, -1)        # ...minus the inside = a ring
    return float(cv2.mean(hsv, center)[1] - cv2.mean(hsv, ring)[1])


def measure_coins(image, circles, ref_mm=None, use_color=False):
    """Returns (reference circle or None, list of coins).

    WITHOUT ref_mm: every circle is a coin. We only know sizes in pixels.
    WITH ref_mm:    the LARGEST circle is a reference disc of that real size
                    (it is not counted as a coin). It gives 'pixels per
                    millimetre', so each coin gets a size in mm and the
                    closest coin in the COINS table as its name."""
    if len(circles) == 0:
        return None, []

    reference, px_per_mm = None, None
    coin_circles = list(circles)
    if ref_mm is not None:
        biggest = int(np.argmax(circles[:, 2]))
        reference = circles[biggest]
        px_per_mm = 2 * reference[2] / ref_mm            # diameter in pixels / real diameter
        coin_circles = [c for i, c in enumerate(circles) if i != biggest]

    # number the coins from top-left to bottom-right so the numbers are easy to follow
    coin_circles.sort(key=lambda c: (round(c[1] / 60), c[0]))

    coins = []
    for number, (x, y, r) in enumerate(coin_circles, start=1):
        coin = {"number": number, "x": float(x), "y": float(y), "r": float(r),
                "diameter_px": float(2 * r), "diameter_mm": None, "name": None, "value": 0.0}
        if px_per_mm is not None:
            diameter = 2 * r / px_per_mm
            coin["diameter_mm"] = float(diameter)
            # Which known coins are possible? With --color, a two-toned coin can only be a
            # two-metal coin, and a one-color coin only a one-metal coin. This separates
            # coins whose sizes are almost the same (1 pound 25 mm, 50 piastres 24.8 mm).
            possible = dict(COINS)
            if use_color:
                two_toned = two_tone_score(image, x, y, r) > 40
                possible = {n: v for n, v in COINS.items() if v[2] == two_toned} or dict(COINS)
            # how far is this size from each possible coin?
            distance = {n: abs(diameter - size) for n, (size, _, _) in possible.items()}
            name = min(distance, key=distance.get)
            if distance[name] > 1.5:
                name = "unknown"                         # not close to any known coin
            coin["name"] = name
            coin["value"] = COINS[name][1] if name in COINS else 0.0
        coins.append(coin)
    return reference, coins


# ==============================================================================
# STEP 4: draw the result
# ==============================================================================
def draw_results(image, reference, coins):
    """Green circle + number on every coin, a blue circle on the reference disc,
    and the count (and total value, when sizes are known) at the top."""
    picture = image.copy()
    size = max(image.shape[:2]) / 700                    # scale text to the photo size

    if reference is not None:
        x, y, r = reference.astype(int)
        cv2.circle(picture, (x, y), r, (255, 0, 0), 3)
        cv2.putText(picture, "reference", (x - r, y - r - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * size, (255, 0, 0), 2)

    for coin in coins:
        x, y, r = int(coin["x"]), int(coin["y"]), int(coin["r"])
        cv2.circle(picture, (x, y), r, (0, 255, 0), 2)
        label = str(coin["number"]) if coin["name"] is None else f'{coin["name"]} {coin["diameter_mm"]:.1f}mm'
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * size, 2)
        cv2.rectangle(picture, (x - w // 2 - 3, y - h // 2 - 4), (x + w // 2 + 3, y + h // 2 + 4), (0, 0, 0), -1)
        cv2.putText(picture, label, (x - w // 2, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * size, (255, 255, 255), 2)

    if coins and coins[0]["name"] is not None:
        text = f"Coins: {len(coins)}   Total: {sum(c['value'] for c in coins):.2f} EGP"
    else:
        text = f"Coins: {len(coins)}"
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * size, 2)
    cv2.rectangle(picture, (5, 5), (25 + w, 25 + h), (0, 0, 0), -1)
    cv2.putText(picture, text, (15, 15 + h), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * size, (255, 255, 255), 2)
    return picture
