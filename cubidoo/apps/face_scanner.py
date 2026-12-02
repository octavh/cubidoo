"""Face scanner: shows the cube faces the camera sees, up to 3 at once, as 3x3 color grids.

  python -m cubidoo.apps.face_scanner            (or start it from main.py)
  --classic      use the contour-based detector instead of the trained one
  --hsv-colors   use the HSV color rules instead of the color network

Keys: q quit, m mirror the picture, w/y/r/o/g/b calibrate a color (HSV colors only), x reset
"""
import argparse

import cv2

from cubidoo.vision.camera import CAMERA_HELP, make_color_detector, make_detector, open_camera
from cubidoo.vision.display import draw_detection, draw_slot_numbers, render_grids
from cubidoo.vision.face_tracker import FaceTracker

CALIBRATION_KEYS = {
    ord("w"): "white",
    ord("y"): "yellow",
    ord("r"): "red",
    ord("o"): "orange",
    ord("g"): "green",
    ord("b"): "blue",
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classic", action="store_true", help="use the contour-based detector instead of YOLO")
    parser.add_argument("--hsv-colors", action="store_true", help="use the HSV rules instead of the color network")
    args = parser.parse_args()
    detect = make_detector(args.classic)
    color_detector = make_color_detector(args.hsv_colors)

    cap = open_camera()
    if not cap.isOpened():
        raise SystemExit(CAMERA_HELP)

    tracker = FaceTracker()
    mirror = True

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        # Detect on the raw (unmirrored) frame so the grids match the real face layout.
        faces, candidates = detect(frame, color_detector)
        tracks = tracker.update(faces)

        preview = frame.copy()
        draw_detection(preview, tracks, candidates)
        if mirror:
            preview = cv2.flip(preview, 1)
        draw_slot_numbers(preview, tracks, mirror)
        cv2.putText(preview, "q: quit  m: mirror  w/y/r/o/g/b: calibrate center  x: reset",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Camera", preview)
        cv2.imshow("Cube Faces", render_grids(tracks))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            mirror = not mirror
        elif key == ord("x"):
            color_detector.reset()
            tracker.clear_votes()
            print("calibration reset")
        elif key in CALIBRATION_KEYS:
            if color_detector.net is not None:
                print("Calibration only affects the HSV colors (run with --hsv-colors).")
            elif not faces:
                print("No face detected - show the cube to calibrate.")
            else:
                # Calibrates from the center sticker of the biggest face in view.
                color_detector.calibrate(CALIBRATION_KEYS[key], faces[0].patches[4])
                tracker.clear_votes()  # old votes used the previous calibration

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
