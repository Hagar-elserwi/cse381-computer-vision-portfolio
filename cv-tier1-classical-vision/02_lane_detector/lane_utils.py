"""
Project 2: Lane Detector - the vision functions.

THE BIG IDEA
  Lane paint is a bright straight stripe on dark asphalt. We find the straight
  stripes, decide which one is the left lane and which one is the right lane,
  and then check whether the car is in the middle.

TOOLS USED 
  grayscale, Gaussian blur, Canny edges, region mask, Hough lines (HoughLinesP),
  a simple average, drawing functions.

THE STEPS, IN ORDER
  Step 1  find edges in the picture            -> find_edges()
  Step 2  keep only the road area              -> keep_road_area()
  Step 3  find straight line pieces            -> find_line_pieces()
  Step 4  choose the left and the right lane   -> pick_lanes()
  Step 5  smooth over time (video only)        -> LaneSmoother
  Step 6  how far from the middle is the car?  -> lane_offset()
  Step 7  draw the result                      -> draw_result()

HOW A LANE IS STORED
  As two numbers (m, b) meaning:  x = m * y + b
  We use "x as a function of y" because lanes are almost vertical in the picture.
  (y is the row, counted from the TOP of the picture.)
"""

import cv2
import numpy as np

# Where is the road in the picture? These are fractions of the picture height.
HORIZON = 0.55   # the road starts below this line (above it: sky, trees, buildings)
HOOD = 0.90      # the road ends above this line (below it: the car's own hood)


# ==============================================================================
# STEP 1: find the edges
# ==============================================================================
def find_edges(frame):
    """White lines in a black picture, wherever brightness changes quickly.
    Lane paint next to dark asphalt is a quick change, so it shows up."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)   # colors are not needed
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)      # blur hides tiny noise
    return cv2.Canny(blurred, 50, 150)               # keep only strong changes


# ==============================================================================
# STEP 2: keep only the road area
# ==============================================================================
def road_shape(width, height, horizon=HORIZON, hood=HOOD):
    """A trapezoid (a triangle with its tip cut off) that covers the road ahead.
    Narrow at the horizon, wide near the car, like a real road looks."""
    top = int(horizon * height)
    bottom = int(hood * height)
    return np.array([[(0, bottom),
                      (int(0.30 * width), top),
                      (int(0.70 * width), top),
                      (width - 1, bottom)]], dtype=np.int32)


def keep_road_area(edges, horizon=HORIZON, hood=HOOD):
    """Paint everything outside the road shape black, so trees, buildings
    and the car hood cannot be mistaken for lanes."""
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, road_shape(edges.shape[1], edges.shape[0], horizon, hood), 255)
    return cv2.bitwise_and(edges, mask)              # keep edges only where mask is white


# ==============================================================================
# STEP 3: find straight line pieces (Hough transform)
# ==============================================================================
def find_line_pieces(edges):
    """Every white edge pixel 'votes' for the straight lines it could be part of.
    Lines with many votes are real lines. Each piece is (x1, y1, x2, y2)."""
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30,
                            minLineLength=25, maxLineGap=120)
    return [] if lines is None else [tuple(line[0]) for line in lines]


# ==============================================================================
# STEP 4: choose the left lane and the right lane
# ==============================================================================
def pick_lanes(pieces, width):
    """Sort the pieces into LEFT and RIGHT, then average each group into 1 lane.

    In the picture, y grows downward. So:
      the left lane goes up and to the right   -> its slope is NEGATIVE
      the right lane goes up and to the left   -> its slope is POSITIVE
    Almost flat pieces are ignored (shadows, cars, the hood edge).
    Returns (left_lane, right_lane); a lane is None if nothing was found.
    """
    left, right = [], []
    for x1, y1, x2, y2 in pieces:
        if x1 == x2 or y1 == y2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.4:
            continue                                   # too flat to be a lane
        middle_x = (x1 + x2) / 2
        if slope < 0 and middle_x < 0.6 * width:
            left.append((x1, y1, x2, y2))
        elif slope > 0 and middle_x > 0.4 * width:
            right.append((x1, y1, x2, y2))

    return average_lane(left), average_lane(right)


def average_lane(pieces):
    """Turn many line pieces into ONE lane (m, b), where x = m * y + b.
    Long pieces count more than short ones (they are more trustworthy)."""
    if not pieces:
        return None
    m_values, b_values, lengths = [], [], []
    for x1, y1, x2, y2 in pieces:
        m = (x2 - x1) / (y2 - y1)                      # how much x changes per row
        b = x1 - m * y1                                # x when y = 0
        m_values.append(m)
        b_values.append(b)
        lengths.append(np.hypot(x2 - x1, y2 - y1))
    return (float(np.average(m_values, weights=lengths)),
            float(np.average(b_values, weights=lengths)))


# ==============================================================================
# STEP 5: smooth over time (only useful for video)
# ==============================================================================
class LaneSmoother:
    """Video lanes jump a little from frame to frame. We blend each new answer
    with the old one: new = 75% old + 25% new. If a lane disappears for a few
    frames we keep the old one, and forget it after `max_missing` frames."""

    def __init__(self, new_weight=0.25, max_missing=8):
        self.new_weight = new_weight
        self.max_missing = max_missing
        self.lanes = [None, None]          # [left, right]
        self.frames_missing = [0, 0]

    def update(self, found_lanes):
        for side, lane in enumerate(found_lanes):
            if lane is None:
                self.frames_missing[side] += 1
                if self.frames_missing[side] > self.max_missing:
                    self.lanes[side] = None
                continue
            self.frames_missing[side] = 0
            lane = np.array(lane)
            old = self.lanes[side]
            self.lanes[side] = lane if old is None else (1 - self.new_weight) * old + self.new_weight * lane
        return tuple(self.lanes)


# ==============================================================================
# STEP 6: how far from the middle of the lane is the car?
# ==============================================================================
def lane_offset(lanes, width, height):
    """The camera sits in the middle of the car, so the car is at the middle of
    the picture. Compare that with the middle between the two lanes, measured
    at the bottom of the road area.
    Returns (offset in pixels, offset as a fraction of the lane width) or None.
    Positive = the car is to the RIGHT of the lane center."""
    left, right = lanes
    if left is None or right is None:
        return None
    y = int(HOOD * height)
    left_x = left[0] * y + left[1]
    right_x = right[0] * y + right[1]
    lane_width = right_x - left_x
    if lane_width < 1:
        return None
    offset = width / 2 - (left_x + right_x) / 2
    return float(offset), float(offset / lane_width)


# ==============================================================================
# STEP 7: draw the result
# ==============================================================================
def draw_result(frame, lanes, offset, warn_fraction=0.15):
    """Red lane lines, a green lane area, and a text with the offset.
    The text turns red and says LANE DEPARTURE when the car is off-center by
    more than 15% of the lane width."""
    height = frame.shape[0]
    y_bottom, y_top = int(HOOD * height), int(0.62 * height)
    picture = frame.copy()

    ends = []
    for lane in lanes:
        if lane is None:
            continue
        m, b = lane
        bottom = (int(m * y_bottom + b), y_bottom)
        top = (int(m * y_top + b), y_top)
        cv2.line(picture, bottom, top, (0, 0, 255), 6)
        ends.append((bottom, top))

    if len(ends) == 2:                                   # both lanes: shade the lane
        area = np.array([ends[0][0], ends[0][1], ends[1][1], ends[1][0]], np.int32)
        shade = picture.copy()
        cv2.fillPoly(shade, [area], (0, 200, 0))
        picture = cv2.addWeighted(shade, 0.3, picture, 0.7, 0)   # 30% green, 70% original

    if offset is None:
        text, color = "need both lanes", (0, 165, 255)
    else:
        drifting = abs(offset[1]) > warn_fraction
        text = f"offset {offset[0]:+.0f}px" + ("  LANE DEPARTURE!" if drifting else "")
        color = (0, 0, 255) if drifting else (255, 255, 255)

    # a dark box behind the text, so it can be read on a bright sky too
    (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(picture, (10, 10), (30 + text_width, 55), (0, 0, 0), -1)
    cv2.putText(picture, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return picture


# ==============================================================================
# ALL THE STEPS FOR ONE PICTURE
# ==============================================================================
def process_frame(frame, smoother=None):
    """Returns (picture with drawing, lanes found in THIS picture, offset).
    For a single photo use smoother=None (nothing to smooth)."""
    edges = keep_road_area(find_edges(frame))
    pieces = find_line_pieces(edges)
    found = pick_lanes(pieces, frame.shape[1])
    lanes = found if smoother is None else smoother.update(found)
    offset = lane_offset(lanes, frame.shape[1], frame.shape[0])
    return draw_result(frame, lanes, offset), found, offset
