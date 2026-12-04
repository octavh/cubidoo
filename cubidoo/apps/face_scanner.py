"""Face scanner: shows the cube faces the camera sees, up to 3 at once, as 3x3 color grids.

  python -m cubidoo.apps.face_scanner            (or start it from main.py)
  --classic      use the contour-based detector instead of the trained one
  --hsv-colors   use the HSV color rules instead of the color network
  --separate-faces  read every face on its own, not as part of one cube (also: key c)

Faces seen together are read as one cube (see cubidoo/vision/cube_reader.py): where two faces
meet, the edge is drawn white, and a sticker whose color was fixed to fit its piece gets a white
ring.

Keys: q quit, m mirror the picture, c whole cube on/off, - / + camera darker / brighter,
w/y/r/o/g/b calibrate a color (HSV colors only), x reset
"""
import argparse

import cv2

from cubidoo.vision.camera import BRIGHTNESS_KEYS, CAMERA_HELP, make_color_detector, make_detector, open_camera
from cubidoo.vision.cube_reader import read_cube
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
    parser.add_argument("--separate-faces", action="store_true", help="read every face on its own, not as one cube")
    parser.add_argument("--brightness", type=int, default=None,
                        help="camera brightness steps, below 0 darker (default: the one you chose last)")
    args = parser.parse_args()
    detect = make_detector(args.classic)
    color_detector = make_color_detector(args.hsv_colors)

    cap = open_camera(args.brightness)
    if not cap.isOpened():
        raise SystemExit(CAMERA_HELP)

    tracker = FaceTracker()
    mirror = True
    whole_cube = not args.separate_faces

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        # Detect on the raw (unmirrored) frame so the grids match the real face layout.
        faces, candidates = detect(frame, color_detector)
        if whole_cube:
            read_cube(faces)
        tracks = tracker.update(faces)

        preview = frame.copy()
        draw_detection(preview, tracks, candidates)
        if mirror:
            preview = cv2.flip(preview, 1)
        draw_slot_numbers(preview, tracks, mirror)
        cv2.putText(preview, "q: quit  m: mirror  c: whole cube  w/y/r/o/g/b: calibrate center  x: reset",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        mode = "Whole cube: faces read together (c to turn off)" if whole_cube else \
            "Separate faces (c to read them as one cube)"
        cv2.putText(preview, mode, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(preview, f"{cap.label()}  ({BRIGHTNESS_KEYS})", (10, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Camera", preview)
        cv2.imshow("Cube Faces", render_grids(tracks))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            mirror = not mirror
        elif cap.key(key):
            pass  # camera brightness
        elif key == ord("c"):
            whole_cube = not whole_cube
            tracker.clear_votes()
            print("faces read as one cube" if whole_cube else "faces read separately")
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
