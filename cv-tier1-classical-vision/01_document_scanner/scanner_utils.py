"""
Project 1: Automatic Document & ID Scanner - the vision functions.

THE BIG IDEA
  A phone photo of a page is tilted. We find the 4 corners of the page and then
  stretch those 4 corners into a straight rectangle. The page now looks flat,
  like it was scanned.

TOOLS USED 
  resize, grayscale, Gaussian blur, Canny edges, contours + approxPolyDP,
  Hough lines, homography (getPerspectiveTransform + warpPerspective),
  adaptive threshold, and IoU for the score.

THE STEPS, IN ORDER
  Step 1  make a small copy of the photo          -> resize_for_detection()
  Step 2  find the edges in the small copy        -> find_edges()
  Step 3  find the 4 page corners from the edges  -> find_document_corners()
  Step 4  put the corners in order and flatten    -> order_corners(), rectify_perspective()
  Step 5  make it look like a black-and-white scan -> make_scan()
"""

import cv2
import numpy as np

SMALL_HEIGHT = 800        # the small copy is 800 pixels tall
MIN_PAGE_FRACTION = 0.15  # a page must cover at least 15% of the photo, or we ignore it


# ==============================================================================
# STEP 1: make a small copy of the photo
# ==============================================================================
def resize_for_detection(image, target_height=SMALL_HEIGHT):
    """Shrink the photo to 800 pixels tall.

    Why: phones take photos of different sizes. On a small copy, the same blur
    and edge settings work for every phone, and it is faster.
    We also return `scale`, so we can later move corners back to the big photo.
    """
    height, width = image.shape[:2]
    scale = height / float(target_height)       # example: 3200 / 800 = 4
    new_width = int(round(width / scale))
    small = cv2.resize(image, (new_width, target_height), interpolation=cv2.INTER_AREA)
    return small, scale


# ==============================================================================
# STEP 2: find the edges
# ==============================================================================
def find_edges(small_bgr):
    """Return a black image where white lines are places where brightness jumps.

    The page border is a big jump (bright paper next to a darker desk),
    so it shows up as a white line.
    """
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)   # colors are not needed
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)          # blur hides tiny dirt and noise
    return cv2.Canny(blurred, 50, 150)                   # keep only strong jumps


# ==============================================================================
# STEP 3: find the 4 corners (method A: contours, method B: Hough lines)
# ==============================================================================
def paper_contrast(gray, corners):
    """Check each of the 4 sides: is it brighter just INSIDE the side than just
    OUTSIDE it? Paper is brighter than the desk, so every side of a real page
    passes. We return the score of the WEAKEST side, so one wrong side (for
    example one that runs through the desk) makes the whole shape fail."""
    ordered = order_corners(corners)
    center = ordered.mean(axis=0)
    height, width = gray.shape
    gap = 6                                              # look 6 pixels to each side
    side_scores = []

    for i in range(4):
        start, end = ordered[i], ordered[(i + 1) % 4]
        direction = end - start
        length = np.linalg.norm(direction)
        if length < 1:
            return 0.0
        inward = np.array([-direction[1], direction[0]]) / length
        if np.dot(inward, center - (start + end) / 2) < 0:
            inward = -inward                             # make it point toward the page center

        # 40 sample points along the side, one set just inside, one set just outside
        along = start + np.outer(np.linspace(0.1, 0.9, 40), direction)
        inside = np.clip((along + inward * gap).round().astype(int), 0, [width - 1, height - 1])
        outside = np.clip((along - inward * gap).round().astype(int), 0, [width - 1, height - 1])
        side_scores.append(float(gray[inside[:, 1], inside[:, 0]].mean()) -
                           float(gray[outside[:, 1], outside[:, 0]].mean()))

    return min(side_scores)


def candidates_from_contours(edges, gray, tolerances=(0.02,)):
    """Method A. Collect shapes with exactly 4 corners from two places:
      (a) the edge picture, and
      (b) a black/white picture where bright paper is white (Otsu threshold).
    `tolerances` are how loosely the outline is simplified: a bigger number
    also turns a card with rounded corners into a 4-corner shape.
    Returns a list of possible pages. We choose the best one later."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bright_paper = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    candidates = []
    for picture in (edges, bright_paper):
        contours, _ = cv2.findContours(picture, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
            perimeter = cv2.arcLength(contour, True)
            for tolerance in tolerances:
                # approxPolyDP replaces a wiggly outline with a simple polygon
                simple = cv2.approxPolyDP(contour, tolerance * perimeter, True)
                if len(simple) == 4:
                    candidates.append(simple.reshape(4, 2).astype("float32"))
    return candidates


def candidates_from_hough_lines(edges, image_shape):
    """Method B. Find long straight lines. Every pair of horizontal lines and
    every pair of vertical lines gives 4 crossing points = one possible page.
    This works even when the outline has gaps or touches the desk pattern."""
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 100)
    if lines is None:
        return []

    # A line is stored as (rho, theta): the points with x*cos(theta) + y*sin(theta) = rho.
    horizontal, vertical = [], []
    for line in lines[:60]:                              # the strongest lines come first
        rho, theta = line[0]
        group = horizontal if np.pi / 4 < theta < 3 * np.pi / 4 else vertical
        # skip a line that is almost the same as one we already have
        too_similar = any(abs(rho - r) < 15 and abs(theta - t) < np.pi / 18 for r, t in group)
        if not too_similar and len(group) < 10:
            group.append((rho, theta))

    def crossing(line1, line2):
        """Where do two lines cross? Solve the two equations together."""
        (rho1, theta1), (rho2, theta2) = line1, line2
        equations = np.array([[np.cos(theta1), np.sin(theta1)],
                              [np.cos(theta2), np.sin(theta2)]])
        if abs(np.linalg.det(equations)) < 1e-4:
            return None                                  # parallel lines never cross
        return np.linalg.solve(equations, np.array([rho1, rho2]))

    candidates = []
    for i, top in enumerate(horizontal):
        for bottom in horizontal[i + 1:]:
            for j, left in enumerate(vertical):
                for right in vertical[j + 1:]:
                    points = [crossing(top, left), crossing(top, right),
                              crossing(bottom, right), crossing(bottom, left)]
                    if any(point is None for point in points):
                        continue
                    candidates.append(np.array(points, dtype="float32"))
    return candidates


def is_good_page(corners, min_area, image_shape):
    """Safety check: 4 different corners, a normal (convex) shape, big enough,
    and NOT just the border of the whole photo (that is a frame, not a page)."""
    if corners is None:
        return False
    ordered = order_corners(corners)
    if len({tuple(point) for point in ordered}) < 4:
        return False                                     # two corners were the same point
    if not cv2.isContourConvex(ordered.reshape(-1, 1, 2)):
        return False
    if cv2.contourArea(ordered) < min_area:
        return False

    height, width = image_shape
    margin_x, margin_y = 0.04 * width, 0.04 * height
    on_photo_border = [(x < margin_x or x > width - margin_x or
                        y < margin_y or y > height - margin_y) for x, y in ordered]
    return not all(on_photo_border)                      # all 4 on the border = frame


def find_document_corners(small_bgr, prefer_large=False):
    """Return the 4 page corners (on the small copy) or None if no page was found.

    Normally the shape that looks MOST like paper wins. With prefer_large=True,
    the BIGGEST shape that is brighter inside than outside wins. That helps for
    cards with big printed text or dark cards, where a smaller shape that ends
    at a line of text can otherwise win."""
    edges = find_edges(small_bgr)
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    min_area = MIN_PAGE_FRACTION * height * width

    # Collect possible pages from both methods, then keep the one that looks most
    # like paper (brightest compared with what is around it).
    tolerances = (0.02, 0.05) if prefer_large else (0.02,)
    candidates = (candidates_from_contours(edges, gray, tolerances)
                  + candidates_from_hough_lines(edges, (height, width)))

    best, best_contrast = None, 5        # a page must be clearly brighter than around it
    pages = []                           # (contrast, area, corners) of every good page
    for corners in candidates:
        if not is_good_page(corners, min_area, (height, width)):
            continue
        contrast = paper_contrast(gray, corners)
        if contrast > 0:
            pages.append((contrast, cv2.contourArea(order_corners(corners)), corners))
        if contrast > best_contrast:
            best, best_contrast = corners, contrast

    if prefer_large and pages:
        # A dark card on a dark table has only a weak contrast, so here we only
        # ask "brighter inside than outside" and take the biggest such shape.
        best = max(pages, key=lambda page: page[1])[2]
    return None if best is None else order_corners(best)


# ==============================================================================
# STEP 4: put the corners in order, then flatten the page
# ==============================================================================
def order_corners(points):
    """Return the corners as [top-left, top-right, bottom-right, bottom-left].

    Trick with simple arithmetic:
      top-left     has the SMALLEST  x + y
      bottom-right has the BIGGEST   x + y
      top-right    has the SMALLEST  y - x
      bottom-left  has the BIGGEST   y - x
    (It can fail if the page is turned about 45 degrees. Hold the page upright.)
    """
    points = np.asarray(points, dtype="float32").reshape(4, 2)
    x_plus_y = points.sum(axis=1)
    y_minus_x = points[:, 1] - points[:, 0]
    return np.array([points[np.argmin(x_plus_y)],
                     points[np.argmin(y_minus_x)],
                     points[np.argmax(x_plus_y)],
                     points[np.argmax(y_minus_x)]], dtype="float32")


def rectify_perspective(full_photo, corners_on_full_photo):
    """Stretch the page into a straight rectangle (a homography).

    getPerspectiveTransform finds the 3x3 matrix that moves the 4 page corners
    to the 4 corners of a rectangle. warpPerspective then moves every pixel.
    """
    top_left, top_right, bottom_right, bottom_left = order_corners(corners_on_full_photo)

    # Rectangle size = the longer of the two opposite sides.
    width = int(max(np.linalg.norm(top_right - top_left),
                    np.linalg.norm(bottom_right - bottom_left)))
    height = int(max(np.linalg.norm(bottom_left - top_left),
                     np.linalg.norm(bottom_right - top_right)))

    page_corners = np.float32([top_left, top_right, bottom_right, bottom_left])
    flat_corners = np.float32([[0, 0], [width - 1, 0],
                               [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(page_corners, flat_corners)
    return cv2.warpPerspective(full_photo, matrix, (width, height))


# ==============================================================================
# STEP 5: make it look like a scan
# ==============================================================================
def make_scan(flat_page, mode="bw"):
    """bw    = black text on white paper (adaptive threshold)
       gray  = grayscale page
       color = the flat page, unchanged (good for ID cards)

    Adaptive threshold decides black or white separately for every small
    neighbourhood, so a shadow on one side of the page does not ruin the rest.
    """
    if mode == "color":
        return flat_page

    gray = cv2.cvtColor(flat_page, cv2.COLOR_BGR2GRAY)
    if mode == "gray":
        return gray

    # The neighbourhood must be bigger than the letters: use 1/40 of the page
    # height, at least 21, and always an odd number (OpenCV needs odd).
    block_size = max(21, gray.shape[0] // 40)
    if block_size % 2 == 0:
        block_size += 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block_size, 10)


# ==============================================================================
# THE SCORE: IoU (how much two shapes overlap)
# ==============================================================================
def quadrilateral_iou(found_corners, true_corners, image_shape):
    """IoU = (area where both shapes overlap) / (area covered by either shape).
    1.0 means a perfect match, 0.0 means no overlap at all."""
    height, width = image_shape
    found_mask = np.zeros((height, width), np.uint8)
    true_mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(found_mask, [order_corners(found_corners).round().astype(np.int32)], 1)
    cv2.fillPoly(true_mask, [order_corners(true_corners).round().astype(np.int32)], 1)

    both = np.logical_and(found_mask, true_mask).sum()
    either = np.logical_or(found_mask, true_mask).sum()
    return float(both / either) if either else 0.0
