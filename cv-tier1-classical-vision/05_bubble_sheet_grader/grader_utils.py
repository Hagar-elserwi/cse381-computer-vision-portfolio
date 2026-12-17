"""
Project 5: Bubble-Sheet Grader - the vision functions.

THE BIG IDEA
  An answer sheet is a standard, fixed layout: a portrait page of known size
  (here 1000 x 1400 pixels, close to A4 proportions) with bubbles of one
  standard size (circles of radius 18 pixels) placed on a regular grid, plus
  four black squares in the corners as position markers. Because the page size,
  the circle size and the grid are fixed, the position of every bubble on a
  flat sheet is known in advance.
  A photo of the sheet is tilted or shifted, so we first use the four corner
  squares to bring it back to the standard page. After that, every bubble is at
  its known place, and we only have to measure how dark each one is.
  The same method works for any sheet layout: only the numbers in the layout
  section below (page size, bubble size, rows, columns, options) change.

TOOLS USED
  grayscale, Gaussian blur, Otsu threshold, contours + approxPolyDP,
  homography (getPerspectiveTransform + warpPerspective), adaptive threshold.

THE STEPS, IN ORDER
  Step 1  find the 4 corner squares in the photo   -> find_markers()
  Step 2  flatten the sheet with a homography      -> flatten_sheet()
  Step 3  measure how dark each bubble is          -> fill_ratios()
  Step 4  decide the answer of each question       -> read_answers()
  Step 5  compare with the key, draw the result    -> draw_graded_sheet()
  Extra   how many students got each question right -> facility()

THE SHEET 
  20 questions, options A B C D, 4 black squares in the corners.
"""

import cv2
import numpy as np

# ------------------------------------------------------------------------------
# The sheet layout. Every number lives here ONCE and is used both for printing
# the sheet and for reading it, so they can never disagree.
# ------------------------------------------------------------------------------
SHEET_W, SHEET_H = 1000, 1400                      # the flat sheet, in pixels
OPTIONS = "ABCD"
QUESTIONS = 20
MARKER = 50                                        # the corner squares are 50 x 50
MARKER_CENTERS = np.float32([[60, 60], [940, 60], [940, 1340], [60, 1340]])  # TL, TR, BR, BL
BUBBLE_R = 18                                      # bubble radius


def bubble_center(question, option):
    """Where is the bubble for this question (0-19) and option (0-3)?
    Questions 1-10 are in the left column, 11-20 in the right column."""
    column, row = divmod(question, 10)
    return 200 + column * 420 + option * 65, 260 + row * 100


def make_template():
    """Draw the blank answer sheet (a white picture) to print on paper."""
    sheet = np.full((SHEET_H, SHEET_W), 255, np.uint8)
    for x, y in MARKER_CENTERS.astype(int):                       # the 4 black corner squares
        cv2.rectangle(sheet, (x - MARKER // 2, y - MARKER // 2),
                      (x + MARKER // 2, y + MARKER // 2), 0, -1)
    cv2.putText(sheet, "NAME / ID: ______________", (200, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    for q in range(QUESTIONS):
        x, y = bubble_center(q, 0)
        cv2.putText(sheet, f"{q + 1:2d}", (x - 80, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        for o, letter in enumerate(OPTIONS):
            cx, cy = bubble_center(q, o)
            cv2.circle(sheet, (cx, cy), BUBBLE_R, 0, 2)           # the empty bubble
            cv2.putText(sheet, letter, (cx - 7, cy - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1)
    return sheet


# ==============================================================================
# STEP 1: find the 4 corner squares
# ==============================================================================
def find_markers(gray):
    """Find the 4 solid black squares and return their centers as
    [top-left, top-right, bottom-right, bottom-left], or None if they are not all found.

    Method: turn the photo into black and white (Otsu picks the threshold by
    itself), find the outlines, and keep outlines that are small, have 4
    corners, are about as wide as tall, and are solid (not just a frame)."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, black_and_white = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(black_and_white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    centers = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < gray.size * 0.0003:
            continue                                               # too small: dirt or a letter
        corners = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
        x, y, w, h = cv2.boundingRect(contour)
        is_square = min(w, h) / max(w, h) > 0.6                    # about as wide as tall
        is_solid = area / (w * h) > 0.7                            # fills its box
        if len(corners) == 4 and is_square and is_solid:
            centers.append((x + w / 2, y + h / 2))
    if len(centers) < 4:
        return None

    # The sheet is held roughly upright, so the marker nearest each photo corner is that corner's marker.
    centers = np.float32(centers)
    height, width = gray.shape
    photo_corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    chosen = [int(np.argmin(np.linalg.norm(centers - corner, axis=1))) for corner in photo_corners]
    if len(set(chosen)) != 4:
        return None                                                # one marker cannot serve two corners
    return centers[chosen]


# ==============================================================================
# STEP 2: flatten the sheet (homography)
# ==============================================================================
def flatten_sheet(image):
    """Stretch the photo so the 4 markers land exactly on their places in the
    template. Returns the flat grayscale sheet, or None if the markers were not found."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners = find_markers(gray)
    if corners is None:
        return None
    matrix = cv2.getPerspectiveTransform(corners, MARKER_CENTERS)
    return cv2.warpPerspective(gray, matrix, (SHEET_W, SHEET_H), borderValue=255)


# ==============================================================================
# STEP 3: how dark is each bubble?
# ==============================================================================
def fill_ratios(flat):
    """For every bubble: the fraction (0 to 1) of its inside that is dark.
    An empty bubble is near 0, a pencil-filled bubble is near 1.

    Adaptive threshold decides dark or light separately for each small area, so
    a shadow over one side of the sheet does not turn the whole side dark."""
    dark = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 101, 15)
    inside = np.zeros((2 * BUBBLE_R, 2 * BUBBLE_R), np.uint8)
    cv2.circle(inside, (BUBBLE_R, BUBBLE_R), BUBBLE_R - 4, 1, -1)   # ignore the printed ring itself

    ratios = np.zeros((QUESTIONS, len(OPTIONS)))
    for q in range(QUESTIONS):
        for o in range(len(OPTIONS)):
            x, y = bubble_center(q, o)
            patch = dark[y - BUBBLE_R:y + BUBBLE_R, x - BUBBLE_R:x + BUBBLE_R]
            ratios[q, o] = (patch[inside == 1] > 0).mean()
    return ratios


# ==============================================================================
# STEP 4: decide the answer of each question
# ==============================================================================
def read_answers(ratios, filled=0.5, faint=0.25):
    """One answer per question:
      'A'..'D'  exactly one clearly filled bubble
      'BLANK'   nothing filled
      'REVIEW'  two marks, or a faint mark: a human should look at it
    (Better to ask a human than to silently give a wrong grade.)"""
    answers = []
    for row in ratios:
        strong = np.flatnonzero(row >= filled)
        weak = np.flatnonzero((row >= faint) & (row < filled))
        if len(strong) == 1 and len(weak) == 0:
            answers.append(OPTIONS[strong[0]])
        elif len(strong) == 0 and len(weak) == 0:
            answers.append("BLANK")
        else:
            answers.append("REVIEW")
    return answers


# ==============================================================================
# STEP 5: draw the graded sheet
# ==============================================================================
def draw_graded_sheet(flat, answers, key):
    """The flat sheet in color, with a circle on every answer:
      green = correct, red = wrong, and the right bubble in green too,
      orange = blank or needs review (the right bubble is shown in blue)."""
    picture = cv2.cvtColor(flat, cv2.COLOR_GRAY2BGR)
    for q, (answer, right) in enumerate(zip(answers, key)):
        right_center = bubble_center(q, OPTIONS.index(right))
        if answer == right:
            cv2.circle(picture, right_center, BUBBLE_R + 6, (0, 160, 0), 4)
        elif answer in OPTIONS:
            cv2.circle(picture, bubble_center(q, OPTIONS.index(answer)), BUBBLE_R + 6, (0, 0, 255), 4)
            cv2.circle(picture, right_center, BUBBLE_R + 6, (0, 160, 0), 2)
        else:
            cv2.circle(picture, right_center, BUBBLE_R + 6, (255, 128, 0), 3)
    return picture


# ==============================================================================
# EXTRA: item analysis
# ==============================================================================
def facility(all_answers, key):
    """For each question: the fraction of students who answered it correctly.
    A low number means a hard question (or a wrong key)."""
    return [float(np.mean([answers[q] == key[q] for answers in all_answers]))
            for q in range(len(key))]
