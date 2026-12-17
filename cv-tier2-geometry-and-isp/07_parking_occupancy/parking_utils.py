"""
Project 7: Parking Occupancy Counter - the vision functions.

THE BIG IDEA
  A parking bay is a fixed area on the ground, and the camera does not move. So
  we mark each bay once (four corners), and then for every photo or video frame
  we only ask: is something in this area? An empty bay is smooth asphalt with
  almost no edges. A car has outlines, windows and lights, so it has many edges.

TOOLS USED (all from the course, nothing else)
  grayscale, Gaussian blur, Canny edges, drawing polygons.

THE STEPS, IN ORDER
  Step 1  mark every bay as a 4-corner polygon (saved in a JSON file) -> load_bays()
  Step 2  find the edges of the whole picture                         -> edge_map()
  Step 3  measure the share of edge pixels inside each bay            -> bay_densities()
  Step 4  edge share above a threshold = occupied                     -> (in main.py)
  Step 5  draw green = free, red = occupied                           -> draw_bays()
  Video only: vote over the last frames so a passing person does not
  flip a bay                                                          -> OccupancySmoother
"""

import json
from collections import deque

import cv2
import numpy as np


# ==============================================================================
# STEP 1: the bays
# ==============================================================================
def load_bays(path):
    """Read the bays: a list of {name, polygon} where polygon = 4 corner points."""
    with open(path) as file:
        return [{"name": bay["name"], "polygon": np.int32(bay["polygon"])} for bay in json.load(file)]


def save_bays(path, bays):
    with open(path, "w") as file:
        json.dump([{"name": bay["name"], "polygon": np.asarray(bay["polygon"]).tolist()}
                   for bay in bays], file, indent=2)


# ==============================================================================
# STEP 2: edges
# ==============================================================================
def edge_map(image):
    """Blur first (so asphalt grain and rain do not make edges), then Canny.
    Returns a black-and-white picture where white = an edge."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return cv2.Canny(gray, 50, 150)


# ==============================================================================
# STEP 3: how many edges inside each bay?
# ==============================================================================
def bay_densities(edges, bays, shrink=0.85):
    """For every bay: the fraction (0 to 1) of its pixels that are edges.
    The polygon is shrunk a little first, so the painted white lines around the
    bay (which are edges too) are not counted."""
    values = []
    for bay in bays:
        center = bay["polygon"].mean(axis=0)
        inner = ((bay["polygon"] - center) * shrink + center).astype(np.int32)
        mask = np.zeros(edges.shape, np.uint8)
        cv2.fillPoly(mask, [inner], 255)
        values.append(float((edges[mask > 0] > 0).mean()))
    return np.array(values)


# ==============================================================================
# VIDEO ONLY: smoothing over time
# ==============================================================================
class OccupancySmoother:
    """Remember the last few frames of every bay and use the majority.
    A person walking past for one second no longer changes the result."""

    def __init__(self, bay_count, window=15):
        self.history = [deque(maxlen=window) for _ in range(bay_count)]

    def update(self, occupied):
        for memory, value in zip(self.history, occupied):
            memory.append(bool(value))
        return [sum(memory) * 2 > len(memory) for memory in self.history]


# ==============================================================================
# STEP 5: drawing
# ==============================================================================
def draw_bays(image, bays, states):
    """Green outline = free, red outline = occupied, plus the free count."""
    out = image.copy()
    for bay, busy in zip(bays, states):
        color = (0, 0, 255) if busy else (0, 200, 0)
        cv2.polylines(out, [bay["polygon"]], True, color, 3)
        label_at = tuple(int(v) for v in bay["polygon"][0] + [5, 22])
        cv2.putText(out, bay["name"], label_at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    text = f"Free: {len(bays) - sum(states)} / {len(bays)}"
    cv2.rectangle(out, (10, 8), (30 + 16 * len(text), 46), (0, 0, 0), -1)      # dark box so the text is readable
    cv2.putText(out, text, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return out


def occupancy_chart(rates, seconds):
    """Video only: a simple line chart of the occupancy rate (0-100%) over time."""
    width, height, margin = 900, 400, 50
    chart = np.full((height, width, 3), 255, np.uint8)
    cv2.line(chart, (margin, height - margin), (width - margin, height - margin), (0, 0, 0), 2)
    cv2.line(chart, (margin, margin), (margin, height - margin), (0, 0, 0), 2)
    xs = np.linspace(margin, width - margin, len(rates))
    ys = height - margin - np.array(rates) * (height - 2 * margin)
    cv2.polylines(chart, [np.int32(np.stack([xs, ys], 1))], False, (200, 80, 0), 2)
    cv2.putText(chart, "Occupancy rate (0-100%)", (margin, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(chart, f"time: 0 to {seconds:.0f} s", (width // 2 - 80, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return chart
