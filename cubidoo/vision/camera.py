"""Camera and detector setup shared by the camera apps (face scanner, scramble checker)."""
import sys

import cv2

from cubidoo.paths import COLOR_MODEL_PATH, FACE_MODEL_PATH
from cubidoo.vision.color_detector import ColorDetector
from cubidoo.vision.face_detector import detect_faces

CAMERA_HELP = ("Could not open camera. Is another program using it? On macOS, grant camera access "
               "to your terminal/IDE in System Settings > Privacy & Security > Camera.")


def open_camera():
    # DirectShow opens much faster than the default backend on Windows.
    if sys.platform == "win32":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(0)


def make_detector(classic):
    """Trained YOLO detector if available, otherwise the classic contour-based one."""
    if not classic and FACE_MODEL_PATH.exists():
        try:
            from cubidoo.vision.yolo_detector import YoloFaceDetector
            print(f"Using trained YOLO detector ({FACE_MODEL_PATH.name})")
            return YoloFaceDetector().detect
        except ImportError:
            print("ultralytics is not installed - falling back to the classic detector")
    elif not classic:
        print(f"No trained model at {FACE_MODEL_PATH} (run python -m cubidoo.training.train) "
              "- using the classic detector")
    else:
        print("Using the classic detector")
    return detect_faces


def make_color_detector(hsv_only):
    """Color network if trained, otherwise the HSV rules."""
    if not hsv_only:
        try:
            from cubidoo.vision.color_net import ColorClassifier
            if COLOR_MODEL_PATH.exists():
                print(f"Using color network ({COLOR_MODEL_PATH.name})")
                return ColorDetector(net=ColorClassifier())
            print(f"No color network at {COLOR_MODEL_PATH} (run python -m cubidoo.training.train) - using HSV colors")
        except ImportError:
            print("PyTorch is not installed - using HSV colors")
    else:
        print("Using HSV colors")
    return ColorDetector()
