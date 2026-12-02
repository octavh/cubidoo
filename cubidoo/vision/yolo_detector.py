"""Cube face detection with a trained YOLO pose model.

The model finds every cube face in the image and, for each one, the 9 sticker
centers as keypoints. Train it with `python -m cubidoo.training.train`.
"""

import cv2
import numpy as np

from cubidoo.paths import FACE_MODEL_PATH
from cubidoo.vision.face_detector import MAX_FACES, grid_spacing, is_readable, read_face

MODEL_PATH = FACE_MODEL_PATH
MIN_CONFIDENCE = 0.5   # face detections below this are ignored
IMG_SIZE = 480          # must match --imgsz used in cubidoo/training/train.py


def canonical_indices(points):
    """Index order that puts 9 sticker centers (any row-major order of the face) so that
    row 0 is the top row and column 0 the left column in the image, same as the classic
    detector: of the 4 possible rotations, pick the one whose 'right' direction is
    closest to the image x axis."""
    grid = np.asarray(points, np.float32).reshape(3, 3, 2)

    def tilt(k):
        g = np.rot90(grid, k)
        right = g[1, 2] - g[1, 0]
        return abs(np.arctan2(right[1], right[0]))

    best = min(range(4), key=tilt)
    return np.rot90(np.arange(9).reshape(3, 3), best).ravel()


def canonical_order(points):
    return np.asarray(points, np.float32)[canonical_indices(points)]


def box_contour(box):
    x0, y0, x1, y1 = box
    return np.array([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]], np.int32)


class YoloFaceDetector:
    def __init__(self, model_path=MODEL_PATH):
        from ultralytics import YOLO  # imported here so the classic detector works without it
        self.model = YOLO(str(model_path))

    def detect(self, frame, color_detector):
        """Returns (list of Faces, biggest first, candidates) like face_detector.detect_faces.
        Candidates are all detected faces, as (center, side, angle, contour) tuples."""
        result = self.model.predict(frame, imgsz=IMG_SIZE, conf=MIN_CONFIDENCE, verbose=False)[0]
        if result.keypoints is None or len(result.boxes) == 0:
            return [], []

        boxes = result.boxes.xyxy.cpu().numpy()
        keypoints = result.keypoints.xy.cpu().numpy()
        candidates = [(None, None, None, box_contour(b)) for b in boxes]

        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        faces = []
        for k in keypoints:
            points = canonical_order(k)
            spacing = grid_spacing(points)
            if not is_readable(points, spacing, frame.shape):
                continue  # cut off by the image edge or seen too edge-on: colors unreliable
            # The HSV sticker check rejects shaded stickers, so only use it without the color network.
            face = read_face(frame, hsv, points, spacing, color_detector, check_stickers=color_detector.net is None)
            if face is not None:
                faces.append(face)
        faces.sort(key=lambda f: -f.spacing)
        return faces[:MAX_FACES], candidates
