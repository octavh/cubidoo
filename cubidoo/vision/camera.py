"""Camera and detector setup shared by the camera apps (face scanner, scramble checker, cube copier)."""
import json
import sys

import cv2

from cubidoo.paths import CAMERA_SETTINGS_PATH, COLOR_MODEL_PATH, FACE_MODEL_PATH
from cubidoo.vision.color_detector import ColorDetector
from cubidoo.vision.face_detector import detect_faces

CAMERA_HELP = ("Could not open camera. Is another program using it? On macOS, grant camera access "
               "to your terminal/IDE in System Settings > Privacy & Security > Camera.")


MIN_BRIGHTNESS, MAX_BRIGHTNESS = -6, 3  # brightness steps: below 0 darker, above 0 brighter
EXPOSURE_STEP = 1.0  # camera exposure is set in powers of two (DirectShow): one step halves the light
PICTURE_STEP = 0.8   # without exposure control, each step darkens the picture by this factor
CHECK_FRAMES = 8     # after a change of the camera's exposure, frames to wait before checking it worked
START_FRAMES = 15    # frames to let the camera settle after opening before its exposure is changed
MANUAL_EXPOSURE, AUTO_EXPOSURE = 0.25, 0.75  # OpenCV's values for the camera's automatic exposure off / on
BRIGHTNESS_KEYS = "-: darker  +: brighter"


def open_camera(brightness=None):
    """The camera, with the brightness saved last time (or this one)."""
    # DirectShow opens much faster than the default backend on Windows.
    cap = None
    if sys.platform == "win32":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = None
    return Camera(cap or cv2.VideoCapture(0), load_brightness() if brightness is None else brightness)


def load_brightness():
    try:
        return int(json.loads(CAMERA_SETTINGS_PATH.read_text())["brightness"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def save_brightness(level):
    try:
        CAMERA_SETTINGS_PATH.write_text(json.dumps({"brightness": level}))
    except OSError:
        pass  # not being able to remember it is no reason to stop


class Camera:
    """The camera, with a brightness you can turn down (or up) in steps.

    Darker first uses the camera's own exposure: a shorter exposure keeps bright stickers from
    washing out (white and yellow stay apart), which darkening a washed-out picture can't do.
    Cameras differ in what they allow, so after a change it checks that the picture really got
    darker; if not, it darkens the picture itself instead. Brighter always brightens the picture
    (a longer exposure would blur moving hands)."""

    def __init__(self, cap, brightness=0):
        self.cap = cap
        self.brightness = 0
        self.uses_exposure = None  # None: not tried yet, then whether the camera's exposure works
        self.exposure = None       # the camera's exposure when its automatic exposure was turned off
        self.check = None          # (frames to wait, picture brightness before) after an exposure change
        self.light = None          # how bright the last picture was (as the camera took it), 0..255
        self.frames = 0
        # Until the camera has settled, a darker setting darkens the picture; then the exposure is tried.
        self.brightness = max(MIN_BRIGHTNESS, min(MAX_BRIGHTNESS, int(brightness)))

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        if self.uses_exposure:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_EXPOSURE)  # leave the camera as it was
        self.cap.release()

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return ok, frame
        self.light = float(frame[::16, ::16].mean())
        self.frames += 1
        if self.frames == START_FRAMES and self.brightness < 0:
            self.set_brightness(self.brightness, save=False)
        if self.check:
            frames, before = self.check
            if frames > 0:
                self.check = (frames - 1, before)
            else:
                self.check = None
                if self.light > 0.9 * before:  # the camera took the setting but isn't darker
                    self.give_up_exposure()
        factor = self.picture_factor()
        if factor != 1:
            frame = cv2.convertScaleAbs(frame, alpha=factor)
        return ok, frame

    def picture_factor(self):
        if self.brightness < 0 and self.uses_exposure:
            return 1.0
        return PICTURE_STEP ** -self.brightness

    def give_up_exposure(self):
        self.uses_exposure = False
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_EXPOSURE)

    def set_brightness(self, level, save=True):
        level = max(MIN_BRIGHTNESS, min(MAX_BRIGHTNESS, int(level)))
        self.brightness = level
        if save:
            save_brightness(level)
        if self.uses_exposure is False or self.frames < START_FRAMES:
            return  # the camera doesn't let us (or isn't ready yet): the picture is darkened instead
        if level >= 0:
            if self.uses_exposure:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_EXPOSURE)  # back to the camera's own
                self.exposure = None
            return
        if self.exposure is None:  # take over from the camera's automatic exposure, where it is now
            exposure = self.cap.get(cv2.CAP_PROP_EXPOSURE)
            if not self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, MANUAL_EXPOSURE) or exposure == 0:
                self.give_up_exposure()
                return
            self.exposure = exposure
        if not self.cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure + level * EXPOSURE_STEP):
            self.give_up_exposure()
            return
        if self.uses_exposure is None:  # first time: check that it really works
            self.check = (CHECK_FRAMES, self.light if self.light is not None else 255.0)
        self.uses_exposure = True

    def key(self, key):
        """Handles the brightness keys (- darker, + or = brighter). Returns True if it was one."""
        if key in ("-", "_", ord("-"), ord("_")):
            self.set_brightness(self.brightness - 1)
        elif key in ("+", "=", ord("+"), ord("=")):
            self.set_brightness(self.brightness + 1)
        else:
            return False
        return True

    def label(self):
        """E.g. 'brightness -2 (camera exposure)', for showing on screen."""
        if self.brightness == 0:
            return "brightness: normal"
        how = "camera exposure" if self.brightness < 0 and self.uses_exposure else "picture"
        return f"brightness: {self.brightness:+d} ({how})"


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
