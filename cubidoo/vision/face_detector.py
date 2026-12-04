from dataclasses import dataclass, field

import cv2
import numpy as np

from cubidoo.vision.color_detector import COLOR_NAMES

MIN_STICKER_AREA = 0.0004  # sticker area bounds, as fraction of frame area
MAX_STICKER_AREA = 0.04
MAX_ASPECT = 1.4           # sticker bounding box width/height ratio
MIN_FILL = 0.75            # contour area / bounding box area
GRID_TOLERANCE = 0.35      # max lattice position error, as fraction of spacing
MIN_MATCHED = 8            # stickers (of 9) that must be found to accept a face
MIN_VALID_PATCHES = 8      # patches (of 9) that must look like real stickers (glare/shadow tolerance)
PATCH_FRACTION = 0.35      # sampled patch side as fraction of sticker spacing
FACE_CROP = 48             # side of the rectified face image used by the color network
MAX_FACES = 3              # a cube shows at most 3 faces at once
MIN_FORESHORTENING = 0.35  # faces seen more edge-on than this (short/long side) are too skewed to read
EDGE_MARGIN = 0.2          # sticker centers must be this many spacings inside the image to be read

GRID_OFFSETS = [(i, j) for j in (-1, 0, 1) for i in (-1, 0, 1)]  # row-major


@dataclass(eq=False)
class Face:
    points: np.ndarray   # 9 sticker centers, row-major, in image coordinates
    colors: list         # 9 color names, row-major
    patches: list        # 9 HSV patches used for classification
    spacing: float       # distance between neighboring sticker centers
    probs: np.ndarray = None  # (9, len(COLOR_NAMES)): how likely each color is per sticker
    # Filled in by cube_reader.read_cube when faces are read together as one cube:
    joined: list = field(default_factory=list)  # (side, other Face) for every side shared with another face
    fixed: list = field(default_factory=list)   # stickers whose color was changed to fit their piece


def find_square_candidates(frame):
    """Return list of (center xy, side, angle_deg, contour) for square-ish blobs."""
    h, w = frame.shape[:2]
    frame_area = h * w
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 20, 60)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (MIN_STICKER_AREA * frame_area < area < MAX_STICKER_AREA * frame_area):
            continue
        approx = cv2.approxPolyDP(cnt, 0.1 * cv2.arcLength(cnt, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(cnt)
        if min(rw, rh) == 0 or max(rw, rh) / min(rw, rh) > MAX_ASPECT:
            continue
        if area / (rw * rh) < MIN_FILL:
            continue
        angle = (angle + 45) % 90 - 45  # normalize to [-45, 45)
        candidates.append((np.array([cx, cy]), np.sqrt(rw * rh), angle, approx))

    # Dilated edges produce nested duplicates per sticker; keep one per location.
    candidates.sort(key=lambda c: c[1])
    unique = []
    for cand in candidates:
        if all(np.linalg.norm(cand[0] - u[0]) > 0.5 * u[1] for u in unique):
            unique.append(cand)
    return unique


def fit_grid(candidates):
    """Find the best 3x3 lattice. Returns (9 image points row-major, spacing) or None."""
    if len(candidates) < MIN_MATCHED:
        return None
    centers = np.array([c[0] for c in candidates])
    sides = np.array([c[1] for c in candidates])

    best = None
    for center, side, angle, _ in candidates:
        similar = (sides > 0.6 * side) & (sides < 1.6 * side)
        dists = np.linalg.norm(centers - center, axis=1)
        neighbor = similar & (dists > 0.9 * side) & (dists < 1.8 * side)
        if not neighbor.any():
            continue
        spacing = dists[neighbor].min()
        t = np.deg2rad(angle)
        u = np.array([np.cos(t), np.sin(t)]) * spacing   # roughly "right"
        v = np.array([-np.sin(t), np.cos(t)]) * spacing  # roughly "down"

        for _ in range(2):  # match, then refine lattice with an affine fit
            predicted = np.array([center + i * u + j * v for i, j in GRID_OFFSETS])
            matched, used = {}, set()
            for k, p in enumerate(predicted):
                d = np.linalg.norm(centers - p, axis=1)
                d[~similar] = np.inf
                m = int(np.argmin(d))
                if d[m] < GRID_TOLERANCE * spacing and m not in used:
                    matched[k] = m
                    used.add(m)
            if len(matched) < MIN_MATCHED:
                break
            # Least-squares affine map from grid coords to image coords.
            A = np.array([[GRID_OFFSETS[k][0], GRID_OFFSETS[k][1], 1] for k in matched])
            B = centers[list(matched.values())]
            sol, *_ = np.linalg.lstsq(A, B, rcond=None)
            u, v, center = sol[0], sol[1], sol[2]

        if len(matched) < MIN_MATCHED:
            continue
        points = np.array([centers[matched[k]] if k in matched else predicted[k] for k in range(9)])
        error = np.mean([np.linalg.norm(centers[m] - predicted[k]) for k, m in matched.items()]) / spacing
        score = (len(matched), -error)
        if best is None or score > best[0]:
            best = (score, points, spacing)

    return None if best is None else (best[1], best[2])


def sample_patch(hsv, point, spacing):
    h, w = hsv.shape[:2]
    half = max(2, int(spacing * PATCH_FRACTION / 2))
    x, y = int(point[0]), int(point[1])
    return hsv[max(0, y - half):min(h, y + half), max(0, x - half):min(w, x + half)]


def rectify_face(frame, points, size=FACE_CROP):
    """Warp a face to a size x size image as if seen straight on: exactly the face
    (3x3 sticker cells, row-major like `points`), whatever its tilt or perspective."""
    points = np.asarray(points, np.float32)
    grid = np.array([(i, j) for i, j in GRID_OFFSETS], np.float32)
    H, _ = cv2.findHomography(grid, points)
    if H is None:
        return None
    spacing = np.linalg.norm(points[4] - points[3])
    k = int(np.clip(round(3 * spacing / size), 1, 4))  # warp bigger, then shrink smoothly
    big = size * k
    scale = 3.0 / big
    to_grid = np.array([[scale, 0, -1.5 + scale / 2], [0, scale, -1.5 + scale / 2], [0, 0, 1]])
    crop = cv2.warpPerspective(frame, H @ to_grid, (big, big),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA) if k > 1 else crop


def grid_spacing(points):
    """Mean distance between neighboring sticker centers of a row-major 3x3 grid."""
    grid = np.asarray(points).reshape(3, 3, 2)
    return float(np.mean(np.concatenate([
        np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel(),
        np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel(),
    ])))


def is_readable(points, spacing, frame_shape):
    """Whether a face's colors can be read: fully inside the image and not seen too edge-on."""
    h, w = frame_shape[:2]
    margin = EDGE_MARGIN * spacing
    inside = (points[:, 0] >= margin).all() and (points[:, 0] < w - margin).all() and \
        (points[:, 1] >= margin).all() and (points[:, 1] < h - margin).all()
    grid = points.reshape(3, 3, 2)
    across = np.linalg.norm(grid[1, 2] - grid[1, 0])
    down = np.linalg.norm(grid[2, 1] - grid[0, 1])
    return inside and min(across, down) / max(across, down, 1e-6) >= MIN_FORESHORTENING


def read_face(frame, hsv, points, spacing, color_detector, check_stickers=True):
    """Face with colors, or None if the stickers don't look like stickers."""
    patches = [sample_patch(hsv, p, spacing) for p in points]
    if check_stickers and sum(color_detector.is_sticker(p) for p in patches) < MIN_VALID_PATCHES:
        return None
    probs = color_detector.face_probs(frame, points, patches)
    return Face(points, [COLOR_NAMES[i] for i in probs.argmax(axis=1)], patches, spacing, probs)


def detect_faces(frame, color_detector):
    """Returns (list of Faces, biggest first, square candidates) for a BGR frame.
    Finds up to MAX_FACES grids: after each one, its stickers are removed and the search repeats."""
    candidates = find_square_candidates(frame)
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    faces, remaining = [], list(candidates)
    while len(faces) < MAX_FACES:
        grid = fit_grid(remaining)
        if grid is None:
            break
        points, spacing = grid
        remaining = [c for c in remaining if np.linalg.norm(points - c[0], axis=1).min() > 0.5 * spacing]
        face = read_face(frame, hsv, points, spacing, color_detector)
        if face is not None:
            faces.append(face)
    faces.sort(key=lambda f: -f.spacing)
    return faces, candidates
