"""
Project 3: Panorama Stitcher - the vision functions.

THE BIG IDEA
  One photo is too narrow for a whole building. So we take several photos that
  overlap, find the SAME spots in neighbouring photos, and bend the photos
  until those spots sit exactly on top of each other. Then we blend them.

TOOLS USED (all from the course, nothing else)
  SIFT features, ratio test, RANSAC homography, inverse warping,
  feather blending.

THE STEPS, IN ORDER
  Step 1  find special spots in every photo      -> find_features()
  Step 2  match the spots between two photos     -> match_features()
  Step 3  find how photo B must bend onto A      -> find_homography()
  Step 4  work out the order of all the photos   -> place_all_photos()
  Step 5  warp every photo onto one canvas       -> stitch()
  Step 6  blend the overlaps so no seam shows    -> stitch()
"""

import cv2
import numpy as np


# ==============================================================================
# STEP 1: find special spots (SIFT)
# ==============================================================================
def find_features(image):
    """SIFT finds spots that are easy to recognize again, like a window corner.
    For each spot it also stores a 'description' (numbers describing the
    pattern around the spot) so spots can be compared between photos.
    Returns (spots, descriptions)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.SIFT_create(nfeatures=4000).detectAndCompute(gray, None)


# ==============================================================================
# STEP 2: match the spots between two photos (ratio test)
# ==============================================================================
def match_features(descriptions_a, descriptions_b, ratio=0.75):
    """For each spot in photo A, find its 2 most similar spots in photo B.
    Keep the match only if the best one is clearly better than the second best
    (the 'ratio test'). If the two are almost equally good, we are not sure, so
    we throw the match away."""
    if descriptions_a is None or descriptions_b is None:
        return []
    if len(descriptions_a) < 2 or len(descriptions_b) < 2:
        return []
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(descriptions_a, descriptions_b, k=2)
    good = []
    for pair in pairs:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    return good


# ==============================================================================
# STEP 3: how must photo B bend to sit on photo A? (RANSAC homography)
# ==============================================================================
def find_homography(features_a, features_b):
    """Returns (matrix H, number of agreeing matches, number of matches).
    H moves points of photo B to the places where the same spots are in photo A.

    Some matches are still wrong. RANSAC handles that: it tries a matrix made
    from 4 random matches, counts how many other matches agree (the 'inliers'),
    repeats many times, and keeps the matrix with the most agreement."""
    spots_a, descriptions_a = features_a
    spots_b, descriptions_b = features_b
    matches = match_features(descriptions_a, descriptions_b)
    if len(matches) < 12:
        return None, 0, len(matches)

    points_a = np.float32([spots_a[m.queryIdx].pt for m in matches])
    points_b = np.float32([spots_b[m.trainIdx].pt for m in matches])
    H, agree = cv2.findHomography(points_b, points_a, cv2.RANSAC, 4.0)
    inliers = 0 if agree is None else int(agree.sum())
    if H is None or inliers < 10:
        return None, inliers, len(matches)
    return H, inliers, len(matches)


# ==============================================================================
# STEP 4: work out the order (so the file names do not matter)
# ==============================================================================
def place_all_photos(images):
    """Give every photo a matrix that moves it onto ONE shared 'reference' photo.

    How: test every pair of photos. Start from the photo that matches the
    others best (the middle one). Then keep adding the not-yet-placed photo
    that matches best with a photo already placed. A photo placed through a
    neighbour gets its matrix by multiplying the matrices along the way.

    Returns (matrices, index of the reference photo, report of used pairs)."""
    count = len(images)
    features = [find_features(image) for image in images]

    # pair_info[(i, j)] = (H that moves j onto i, number of inliers, number of matches)
    pair_info = {}
    for i in range(count):
        for j in range(i + 1, count):
            H, inliers, total = find_homography(features[i], features[j])
            if H is not None:
                pair_info[(i, j)] = (H, inliers, total)
                pair_info[(j, i)] = (np.linalg.inv(H), inliers, total)   # the other direction

    # The reference = the photo with the most agreeing matches in total
    strength = [sum(info[1] for (a, _), info in pair_info.items() if a == i) for i in range(count)]
    reference = int(np.argmax(strength))

    matrices = {reference: np.eye(3)}
    report = []
    while len(matrices) < count:
        # best link between a placed photo and a photo that is not placed yet
        best = None
        for (placed, new), (H, inliers, total) in pair_info.items():
            if placed in matrices and new not in matrices:
                if best is None or inliers > best[2]:
                    best = (placed, new, inliers, total, H)
        if best is None:
            raise ValueError("Some photos do not overlap enough with the others "
                             "(aim for about 40% overlap).")
        placed, new, inliers, total, H = best
        matrices[new] = matrices[placed] @ H          # new -> placed -> reference
        report.append((placed, new, inliers, total))

    return [matrices[i] for i in range(count)], reference, report


# ==============================================================================
# STEPS 5 and 6: warp every photo onto one canvas and blend
# ==============================================================================
def edge_weight(height, width):
    """Feather weights: 0 at the photo's border, growing toward the middle.
    In an overlap, the photo that is closer to its middle counts more, so the
    change from one photo to the next is smooth and no hard seam shows."""
    rows = np.minimum(np.arange(height), height - 1 - np.arange(height))
    columns = np.minimum(np.arange(width), width - 1 - np.arange(width))
    weight = np.minimum(rows[:, None], columns[None, :]).astype(np.float32)
    return weight / weight.max()


def stitch(images):
    """Returns (panorama, report, index of the reference photo)."""
    matrices, reference, report = place_all_photos(images)

    # Where do the 4 corners of every photo land? That gives the canvas size.
    all_corners = []
    for image, H in zip(images, matrices):
        height, width = image.shape[:2]
        box = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
        all_corners.append(cv2.perspectiveTransform(box, H).reshape(-1, 2))
    all_corners = np.vstack(all_corners)
    left, top = np.floor(all_corners.min(axis=0)).astype(int)
    right, bottom = np.ceil(all_corners.max(axis=0)).astype(int)
    canvas_width, canvas_height = int(right - left), int(bottom - top)
    if canvas_width * canvas_height > 80_000_000:
        raise ValueError("The panorama would be huge. Check that the photos really overlap.")

    # Some photos land at negative positions, so slide everything into view
    slide = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], dtype=float)

    # Add every photo (times its weight), then divide by the total weight
    color_sum = np.zeros((canvas_height, canvas_width, 3), np.float32)
    weight_sum = np.zeros((canvas_height, canvas_width), np.float32)
    for image, H in zip(images, matrices):
        move = slide @ H
        height, width = image.shape[:2]
        # warpPerspective uses INVERSE warping: for each canvas pixel it looks up
        # where that pixel comes from in the photo, so there are no holes.
        warped = cv2.warpPerspective(image, move, (canvas_width, canvas_height))
        weight = cv2.warpPerspective(edge_weight(height, width), move,
                                     (canvas_width, canvas_height)) ** 2
        color_sum += warped.astype(np.float32) * weight[..., None]
        weight_sum += weight

    panorama = color_sum / np.maximum(weight_sum, 1e-8)[..., None]
    return np.clip(panorama, 0, 255).astype(np.uint8), report, reference
