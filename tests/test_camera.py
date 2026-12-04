"""Tests for the camera brightness in cubidoo/vision/camera.py, with a pretend camera.

  python -m tests.test_camera
"""
import tempfile
from pathlib import Path

import cv2
import numpy as np

from cubidoo.vision import camera as cam


class FakeCapture:
    """A camera whose picture gets darker with a shorter exposure, if `works`. `takes`: whether it
    accepts exposure settings at all (some refuse, some accept them and do nothing)."""

    def __init__(self, works=True, takes=True, exposure=-5.0):
        self.works, self.takes = works, takes
        self.props = {cv2.CAP_PROP_AUTO_EXPOSURE: cam.AUTO_EXPOSURE, cv2.CAP_PROP_EXPOSURE: exposure}
        self.auto_exposure_level = exposure
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return self.props.get(prop, 0.0)

    def set(self, prop, value):
        if not self.takes:
            return False
        self.props[prop] = value
        return True

    def read(self):
        light = 200.0
        manual = self.props[cv2.CAP_PROP_AUTO_EXPOSURE] == cam.MANUAL_EXPOSURE
        if self.works and manual:  # each step shorter halves the light
            light *= 2.0 ** (self.props[cv2.CAP_PROP_EXPOSURE] - self.auto_exposure_level)
        return True, np.full((48, 64, 3), min(255, light), np.uint8)

    def release(self):
        self.released = True


def settle(camera, frames=cam.START_FRAMES + cam.CHECK_FRAMES + 2):
    for _ in range(frames):
        ok, frame = camera.read()
    return float(frame.mean())


def with_settings_file(test):
    """Runs a test with the remembered brightness in a temporary file."""
    def run():
        old = cam.CAMERA_SETTINGS_PATH
        with tempfile.TemporaryDirectory() as folder:
            cam.CAMERA_SETTINGS_PATH = Path(folder) / "camera_settings.json"
            try:
                test()
            finally:
                cam.CAMERA_SETTINGS_PATH = old
    run.__name__ = test.__name__
    return run


@with_settings_file
def test_darker_with_the_cameras_exposure():
    capture = FakeCapture()
    camera = cam.Camera(capture)
    assert settle(camera) == 200 and camera.label() == "brightness: normal"
    camera.key("-")
    light = settle(camera)
    assert light == 100 and camera.uses_exposure and "camera exposure" in camera.label()
    camera.key("-")
    assert settle(camera) == 50
    camera.key("+")
    camera.key("+")  # back to normal: the camera's own automatic exposure again
    assert settle(camera) == 200 and capture.props[cv2.CAP_PROP_AUTO_EXPOSURE] == cam.AUTO_EXPOSURE
    camera.key("-")
    camera.release()  # leaves the camera on automatic exposure
    assert capture.released and capture.props[cv2.CAP_PROP_AUTO_EXPOSURE] == cam.AUTO_EXPOSURE


@with_settings_file
def test_camera_that_ignores_the_exposure():
    """It accepts the setting but the picture doesn't get darker: the picture is darkened instead."""
    capture = FakeCapture(works=False)
    camera = cam.Camera(capture)
    settle(camera)
    camera.key("-")
    light = settle(camera)
    assert camera.uses_exposure is False and "picture" in camera.label()
    assert abs(light - 200 * cam.PICTURE_STEP) < 1
    assert capture.props[cv2.CAP_PROP_AUTO_EXPOSURE] == cam.AUTO_EXPOSURE  # given back to the camera


@with_settings_file
def test_camera_that_refuses_the_exposure():
    camera = cam.Camera(FakeCapture(takes=False))
    settle(camera)
    for _ in range(2):
        camera.key("-")
    assert abs(settle(camera) - 200 * cam.PICTURE_STEP ** 2) < 1 and camera.uses_exposure is False


@with_settings_file
def test_brighter_and_limits():
    camera = cam.Camera(FakeCapture())
    settle(camera)
    camera.key("=")
    assert abs(settle(camera) - min(255, 200 / cam.PICTURE_STEP)) < 1 and "picture" in camera.label()
    for _ in range(20):
        camera.key("+")
    assert camera.brightness == cam.MAX_BRIGHTNESS
    for _ in range(40):
        camera.key("-")
    assert camera.brightness == cam.MIN_BRIGHTNESS
    assert not camera.key("q") and not camera.key(ord("m"))
    assert camera.key(ord("-")) and camera.key(ord("+"))  # key codes work too (face scanner)


@with_settings_file
def test_brightness_is_remembered():
    assert cam.load_brightness() == 0  # nothing saved yet
    camera = cam.Camera(FakeCapture(), cam.load_brightness())
    settle(camera)
    camera.key("-")
    camera.key("-")
    assert cam.load_brightness() == -2
    again = cam.Camera(FakeCapture(), cam.load_brightness())
    first = again.read()[1].mean()  # still settling: the picture is darkened meanwhile
    assert abs(first - 200 * cam.PICTURE_STEP ** 2) < 1
    assert settle(again) == 50 and again.uses_exposure  # then the camera's exposure takes over
    cam.CAMERA_SETTINGS_PATH.write_text("not json")
    assert cam.load_brightness() == 0


def main():
    for test in (test_darker_with_the_cameras_exposure, test_camera_that_ignores_the_exposure,
                 test_camera_that_refuses_the_exposure, test_brighter_and_limits, test_brightness_is_remembered):
        test()
        print("ok:", test.__name__, flush=True)


if __name__ == "__main__":
    main()
