"""
Project 6: Court Top-Down View - the vision functions.

THE BIG IDEA
  A sports court is a standard, fixed shape: its outer rectangle has an official
  size (for example a basketball court is 28 m x 15 m). In a photo taken from the
  stands, that rectangle looks like a squeezed four-sided shape. If we find its 4
  corners in the photo, we can compute the homography that turns it back into the
  true rectangle, and then see the court from above.

TOOLS USED (all from the course, nothing else)
  grayscale, Gaussian blur, adaptive threshold, Hough lines (HoughLines),
  homography (getPerspectiveTransform, warpPerspective, perspectiveTransform).

THE STEPS, IN ORDER
  Step 1  keep only thin bright lines (painted lines) -> find_line_paint()
  Step 2  find straight lines with the Hough transform -> find_lines()
  Step 3  take the 4 strongest boundary lines (2 flat, 2 steep)
          and cross them to get 4 corners           -> find_court_corners()
  Step 4  homography: photo corners -> real court    -> court_homography()
  Step 5  warp the photo into the top-down view      -> top_view()
  Extra   turn a player's pixel into metres          -> project_point(), to_metres()
"""

import cv2
import numpy as np

# ------------------------------------------------------------------------------
# The standard court sizes: outer length and width in metres.
# ------------------------------------------------------------------------------
COURTS = {"basketball": (28.0, 15.0), "futsal": (40.0, 20.0)}
SCALE = 25      # pixels per metre in the top-down picture
MARGIN = 40     # empty border around the court in the top-down picture


# ==============================================================================
# STEP 1: keep only the thin bright lines (the painted lines)
# ==============================================================================
def find_line_paint(image):
    """A painted line is a THIN strip that is brighter than the floor around it.
    Adaptive threshold compares every pixel with its small neighborhood, so
    thin bright lines stay, while big bright areas (a pale concrete border, the
    sky) do not, because inside them nothing is brighter than the surroundings.
    Returns a black-and-white picture where white = line paint."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, 15, -15)


# ==============================================================================
# STEP 2: find straight lines (Hough transform)
# ==============================================================================
def find_lines(paint):
    """Hough lines, split into two groups: 'across' lines (more flat than steep)
    and 'along' lines (more steep than flat). Each group is sorted from the
    STRONGEST line (most paint pixels on it) to the weakest.
    Each line is (rho, theta): the distance from the corner and its angle."""
    votes_needed = int(min(paint.shape) * 0.12)
    lines = cv2.HoughLines(paint, 1, np.pi / 360, votes_needed)
    across, along = [], []
    if lines is None:
        return across, along
    for rho, theta in lines[:, 0][:300]:                # HoughLines already sorts by strength
        flat = np.pi / 3 < theta < 2 * np.pi / 3        # theta near 90 degrees = a flat line
        (across if flat else along).append((float(rho), float(theta)))
    return across, along


def two_boundary_lines(lines, position, min_gap):
    """The strongest line, plus the strongest line that is at least `min_gap`
    pixels away from it (the opposite side of the court).
    Returns the two lines ordered by position, or None."""
    first = lines[0]
    for other in lines[1:]:
        if abs(position(other) - position(first)) >= min_gap:
            return sorted([first, other], key=position)
    return None


def cross_point(line_a, line_b):
    """Where two Hough lines cross (x, y), or None if they are parallel."""
    matrix = np.array([[np.cos(line_a[1]), np.sin(line_a[1])],
                       [np.cos(line_b[1]), np.sin(line_b[1])]])
    if abs(np.linalg.det(matrix)) < 1e-3:
        return None
    return np.linalg.solve(matrix, np.array([line_a[0], line_b[0]]))


# ==============================================================================
# STEP 3: the 4 corners of the court
# ==============================================================================
def find_court_corners(image):
    """Return the 4 corners as [top-left, top-right, bottom-right, bottom-left],
    or None if the court outline was not found.

    The court boundary is made of the longest painted lines, so in each
    direction we take the strongest line and the strongest line on the opposite
    side (at least a quarter of the photo away). Position is judged where the
    line passes through the middle of the photo."""
    across, along = find_lines(find_line_paint(image))
    if len(across) < 2 or len(along) < 2:
        return None
    height, width = image.shape[:2]
    y_in_middle = lambda line: (line[0] - (width / 2) * np.cos(line[1])) / np.sin(line[1])
    x_in_middle = lambda line: (line[0] - (height / 2) * np.sin(line[1])) / np.cos(line[1])

    flat_pair = two_boundary_lines(across, y_in_middle, 0.25 * height)
    steep_pair = two_boundary_lines(along, x_in_middle, 0.25 * width)
    if flat_pair is None or steep_pair is None:
        return None
    (top, bottom), (left, right) = flat_pair, steep_pair
    corners = [cross_point(top, left), cross_point(top, right),
               cross_point(bottom, right), cross_point(bottom, left)]
    if any(c is None for c in corners):
        return None

    corners = np.float32(corners)
    is_convex = cv2.isContourConvex(corners.reshape(-1, 1, 2))
    big_enough = cv2.contourArea(corners) >= 0.1 * height * width
    return corners if (is_convex and big_enough) else None


# ==============================================================================
# STEP 4: homography from the photo to the real court
# ==============================================================================
def court_template_corners(court):
    """The real court rectangle in the top-down picture: TL, TR, BR, BL."""
    length, width = COURTS[court]
    return np.float32([[0, 0], [length, 0], [length, width], [0, width]]) * SCALE + MARGIN


def court_homography(corners, court):
    return cv2.getPerspectiveTransform(np.float32(corners), court_template_corners(court))


def draw_court_plan(court):
    """A plain green court plan drawn from the official size: outline, halfway
    line and center circle. Used as the 'tactical board'."""
    length, width = COURTS[court]
    board_w, board_h = int(length * SCALE) + 2 * MARGIN, int(width * SCALE) + 2 * MARGIN
    board = np.full((board_h, board_w, 3), (60, 120, 50), np.uint8)
    top_left, _, bottom_right, _ = court_template_corners(court).astype(int)
    white = (255, 255, 255)
    cv2.rectangle(board, tuple(top_left), tuple(bottom_right), white, 3)
    cv2.line(board, (board_w // 2, top_left[1]), (board_w // 2, bottom_right[1]), white, 3)
    circle_radius_m = 1.8 if court == "basketball" else 3.0
    cv2.circle(board, (board_w // 2, board_h // 2), int(circle_radius_m * SCALE), white, 3)
    return board


# ==============================================================================
# STEP 5: the top-down view
# ==============================================================================
def top_view(image, matrix, court):
    """Warp the photo so the court becomes the true rectangle seen from above."""
    board = draw_court_plan(court)
    return cv2.warpPerspective(image, matrix, (board.shape[1], board.shape[0]))


# ==============================================================================
# EXTRA: where is a player on the court?
# ==============================================================================
def project_point(point, matrix):
    """Move one pixel (x, y) of the photo through the homography to the top-down picture."""
    return cv2.perspectiveTransform(np.float32([[point]]), matrix)[0, 0]


def to_metres(board_point):
    """Top-down picture pixels -> metres from the court's top-left corner."""
    return (board_point - MARGIN) / SCALE
