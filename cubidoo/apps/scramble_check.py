"""Gives you a scramble and checks with the camera that you did it correctly.

  python -m cubidoo.apps.scramble_check    (or start it from main.py)

1. Scramble your cube as shown, with white on top and green in front, then press space.
2. Show all six faces to the camera, in any order and any way up. A face turns green in the
   drawing when it is right, and red (with dots in the colors that were seen) when it isn't.
   One misread face doesn't matter if the five others leave only one possibility for it.

  space  done scrambling, start checking        n  new scramble
  r      check again from the beginning         m  mirror the camera picture
  q/Esc  quit
"""
import argparse
import itertools
from collections import Counter, deque

import cv2
import numpy as np

from cubidoo.vision.display import DISPLAY_BGR, draw_detection, draw_slot_numbers
from cubidoo.vision.face_detector import MAX_FACES
from cubidoo.vision.face_tracker import FaceTracker
from cubidoo.vision.camera import CAMERA_HELP, make_color_detector, make_detector, open_camera
from cubidoo.cube.scrambler import ScrambleSource
from cubidoo.cube.solver import EDGE_STICKERS, FACE_NORMALS, MOVE_NAMES, parity
from cubidoo.cube.model import ROTATION_NAMES, Cube, parse_scramble

VOTE_FRAMES = 7     # recent readings of a face that vote on each sticker's color...
MIN_VOTES = 4       # ...and how many of them have to agree
LOST_FRAMES = 8     # frames without a face after which old readings are dropped
WRONG_FRAMES = 20   # a wrong reading has to stay the same this long: the camera can misread too
MAX_LUCKY_FACES = 3 # wrong scrambles (one mistake anywhere) have at most this many faces right
MIN_EXPLAINED = 48  # of the 54 stickers, how many must fit a mistake to name it...
MIN_LEAD = 4        # ...and how many more than any other mistake

PENDING, OK, WRONG = "pending", "ok", "wrong"
WINDOW = "Scramble check"


# ---------------------------------------------------------------- cube as 54 stickers

def _faces_array(cube):
    return np.array([cube.face(n) for n in FACE_NORMALS.values()]).ravel()  # faces U R F D L B


def _permutations():
    """For every move and rotation: where each of the 54 stickers comes from. Much faster than
    turning a virtual cube, so that many possible mistakes can be tried."""
    perms = {}
    for name in MOVE_NAMES + [r + s for r in "xyz" for s in ("", "2", "'")]:
        cube, number = Cube(), 0
        for normal in FACE_NORMALS.values():  # number the stickers in the order of _faces_array
            for spot in _face_spots(cube, normal):
                spot[normal] = number
                number += 1
        for move in parse_scramble(name):
            cube.apply(move)
        perms[name] = _faces_array(cube)
    return perms


def _face_spots(cube, normal):
    """The sticker dicts of one face's cubies, in the order of Cube.face()."""
    found = [c.stickers for c in cube.cubies if tuple(normal) in c.stickers]
    for i, stickers in enumerate(found):
        stickers[normal] = i
    order = cube.face(normal)
    return [found[i] for i in order]


SOLVED = _faces_array(Cube())
PERMS = _permutations()
FACE_LETTER = {f[4]: letter for letter, f in zip(FACE_NORMALS, SOLVED.reshape(6, 9).tolist())}


def stickers_after(moves):
    """All 54 sticker colors after these moves on a solved cube."""
    stickers = SOLVED
    for move in moves:
        stickers = stickers[PERMS[move]]
    return stickers


def faces_by_center(stickers):
    """{center color: the 9 colors of that face}"""
    return {face[4]: list(face) for face in stickers.reshape(6, 9).tolist()}


FACE_ROTATIONS = [np.rot90(np.arange(9).reshape(3, 3), k).ravel().tolist() for k in range(4)]


def best_rotation(colors, expected):
    """The camera doesn't know which way up a face is: returns the colors rotated so that
    they fit `expected` best, and how many of the 9 are right."""
    options = [[colors[i] for i in order] for order in FACE_ROTATIONS]
    hits = [sum(a == b for a, b in zip(option, expected)) for option in options]
    best = int(np.argmax(hits))
    return options[best], hits[best]


def stickers_fitting(stickers, faces):
    """How many stickers of these faces fit, whichever way up each was held."""
    expected = faces_by_center(stickers)
    return sum(best_rotation(colors, expected[center])[1] for center, colors in faces.items())


def same_faces(stickers, faces):
    return stickers_fitting(stickers, faces) == 9 * len(faces)


def is_forced(stickers, center):
    """Whether the other five faces leave only one possibility for the face with this center.
    Its corners always follow from their two other stickers, but edges show only one other
    sticker, so some can be exchanged without any change to the other faces."""
    letter = FACE_LETTER[center]
    edges = []  # (sticker on another face, both stickers) of the face's four edges
    for pair in EDGE_STICKERS:
        a, b = pair.split()
        if letter in (a[0], b[0]):
            mine, other = (a, b) if a[0] == letter else (b, a)
            color, shown = (stickers["URFDLB".index(x[0]) * 9 + int(x[1]) - 1] for x in (mine, other))
            edges.append((shown, {color, shown}))
    ways = [order for order in itertools.permutations(range(4))
            if parity(order) == 0 and all(edges[i][0] in edges[k][1] for i, k in enumerate(order))]
    return len(ways) == 1


# ---------------------------------------------------------------- checking

class FaceCheck:
    def __init__(self, expected):
        self.expected = expected
        self.status = PENDING
        self.seen = None  # the colors that were read, rotated to fit `expected`


class FaceStream:
    """Readings of one face seen frame after frame. The camera can show up to 3 faces at
    once; each gets its own stream (one per tracker slot), so their votes don't mix."""

    def __init__(self):
        self.history = deque(maxlen=VOTE_FRAMES)
        self.missing = 0
        self.steady = (None, 0)  # (last voted reading, for how many frames it has stayed the same)
        self.current = None      # (center color, how many stickers are right) of the face being shown

    def forget(self):
        self.history.clear()
        self.steady = (None, 0)
        self.current = None


class ScrambleChecker:
    """Compares what the camera sees, frame by frame, with how the scramble should look."""

    def __init__(self, scramble):
        self.moves = scramble.split()
        self.restart()

    def restart(self):
        self.stickers = stickers_after(self.moves)
        self.faces = {c: FaceCheck(f) for c, f in faces_by_center(self.stickers).items()}
        self.streams = {}

    @property
    def currents(self):
        """(center color, stickers right) of every face being shown right now."""
        return [s.current for _, s in sorted(self.streams.items()) if s.current]

    @property
    def current(self):
        currents = self.currents
        return currents[0] if currents else None

    def update(self, colors, stream=0):
        """colors: the 9 colors of the face in this frame, or None if there is no face.
        stream: which of the faces in view this is (the tracker slot)."""
        s = self.streams.setdefault(stream, FaceStream())
        if colors is None:
            s.missing += 1
            if s.missing >= LOST_FRAMES:
                s.forget()
            return
        s.missing = 0
        if s.history and s.history[-1][4] != colors[4]:
            s.forget()  # another face
        s.history.append(list(colors))
        if len(s.history) < VOTE_FRAMES:
            return
        votes = [Counter(reading[k] for reading in s.history).most_common(1)[0] for k in range(9)]
        if min(count for _, count in votes) < MIN_VOTES:
            s.steady = (None, 0)
            return
        voted = [color for color, _ in votes]
        face = self.faces[voted[4]]
        seen, hits = best_rotation(voted, face.expected)
        s.current = (voted[4], hits)
        s.steady = (seen, s.steady[1] + 1 if seen == s.steady[0] else 1)
        if hits == 9:
            face.status, face.seen = OK, seen
        elif face.status != OK and s.steady[1] >= WRONG_FRAMES:
            face.status, face.seen = WRONG, seen

    def count(self, status):
        return sum(face.status == status for face in self.faces.values())

    def result(self):
        """OK if the whole cube is right, WRONG if all faces were read and it can't just be a
        misread face or two, else PENDING: more has to be seen."""
        right = self.count(OK)
        missing = [center for center, face in self.faces.items() if face.status != OK]
        if right == 6 or right == 5 and is_forced(self.stickers, missing[0]):
            return OK
        return PENDING if self.count(PENDING) or right > MAX_LUCKY_FACES else WRONG

    def explain(self):
        """What probably went wrong, or None if no single mistake explains the faces clearly."""
        return find_mistake(self.moves, {center: face.seen for center, face in self.faces.items()})


def find_mistake(moves, seen):
    """Try every single mistake; `seen` is {center color: 9 colors} for all six faces. Allows
    for a few misread stickers, but then no other mistake may fit nearly as well."""
    fits = []  # (stickers that fit, description)
    for rotation in ROTATION_NAMES.values():
        if rotation:  # held the cube another way
            start = stickers = stickers_after(rotation)
            for move in moves:
                stickers = stickers[PERMS[move]]
            fits.append((stickers_fitting(stickers, seen), f"you held it with {start[4]} on top and {start[22]} in front"))
    before = SOLVED
    for i, right in enumerate(moves):
        for wrong in [None, *MOVE_NAMES]:
            if wrong == right:
                continue
            stickers = before if wrong is None else before[PERMS[wrong]]
            for move in moves[i + 1:]:
                stickers = stickers[PERMS[move]]
            fits.append((stickers_fitting(stickers, seen), f"move {i + 1} ({right}) was left out" if wrong is None
                         else f"move {i + 1} was {wrong} instead of {right}"))
        before = before[PERMS[right]]
    (best, text), (second, _) = sorted(fits, reverse=True)[:2]
    return text if best >= MIN_EXPLAINED and best - second >= MIN_LEAD else None


# ---------------------------------------------------------------- screen

WIDTH, HEIGHT = 1240, 680
CAMERA_BOX = (16, 96, 720, 540)  # x, y, width, height
NET_POS, CELL, GAP = (770, 110), 34, 8
NET = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
BG, WHITE, GRAY, GREEN, RED = (36, 32, 28), (240, 240, 240), (165, 160, 150), (110, 220, 110), (90, 90, 255)
STATUS_COLOR = {PENDING: (90, 84, 78), OK: GREEN, WRONG: RED}


def put_text(img, text, org, color=WHITE, scale=0.6, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def wrap(text, length=46):
    lines = [""]
    for word in text.split():
        if len(lines[-1]) + len(word) > length:
            lines.append("")
        lines[-1] += word + " "
    return lines


def draw_net(img, checker):
    for center, face in checker.faces.items():
        col, row = NET[FACE_LETTER[center]]
        x0, y0 = NET_POS[0] + col * (3 * CELL + GAP), NET_POS[1] + row * (3 * CELL + GAP)
        for k, color in enumerate(face.expected):
            x, y = x0 + k % 3 * CELL, y0 + k // 3 * CELL
            cv2.rectangle(img, (x, y), (x + CELL, y + CELL), DISPLAY_BGR[color], -1)
            cv2.rectangle(img, (x, y), (x + CELL, y + CELL), (16, 16, 16), 1)
            if face.status == WRONG and face.seen[k] != color:  # what the camera saw instead
                cv2.circle(img, (x + CELL // 2, y + CELL // 2), 10, (16, 16, 16), -1)
                cv2.circle(img, (x + CELL // 2, y + CELL // 2), 8, DISPLAY_BGR[face.seen[k]], -1)
        cv2.rectangle(img, (x0 - 2, y0 - 2), (x0 + 3 * CELL + 2, y0 + 3 * CELL + 2), STATUS_COLOR[face.status], 3)


def status_lines(checker, checking, explanation):
    """(text, color) lines that tell the user what to do."""
    if checker is None:
        return [("Preparing a scramble...", WHITE)]
    if not checking:
        return [("Scramble your cube", WHITE), ("White on top, green in front.", GRAY),
                ("Then press space to check it.", GRAY)]
    result = checker.result()
    if result == OK:
        lines = [("SCRAMBLE CORRECT", GREEN), ("Press n for a new scramble.", GRAY)]
        unread = [center for center, face in checker.faces.items() if face.status != OK]
        if unread:
            lines.insert(1, (f"The {unread[0]} face follows from the five others.", GRAY))
        return lines
    if result == WRONG:
        lines = [("SCRAMBLE IS WRONG", RED)]
        hint = f"Probably {explanation}." if explanation else \
            "If a face was only misread, show it again in better light."
        return lines + [(line, WHITE) for line in wrap(hint)] + [("Press r to check again, n for a new scramble.", GRAY)]
    left = [center for center, face in checker.faces.items() if face.status == PENDING]
    lines = [(f"Checking: {checker.count(OK)} of 6 faces right", WHITE)]
    if left:
        lines.append((f"Show: {', '.join(left)}", GRAY))
    for center, hits in checker.currents:
        lines.append((f"{center} face: {hits} of 9 stickers fit", GREEN if hits == 9 else WHITE))
    if checker.count(WRONG):
        lines.append(("Red faces were maybe misread - show them again", RED))
    return lines


def draw_screen(frame, scramble, checker, checking, explanation):
    img = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    scale = 0.95
    text = scramble or ""
    while cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] > WIDTH - 40:
        scale -= 0.05
    put_text(img, text, (20, 56), WHITE, scale, 2)

    x, y, w, h = CAMERA_BOX
    cv2.rectangle(img, (x, y), (x + w, y + h), (20, 18, 16), -1)
    k = min(w / frame.shape[1], h / frame.shape[0])
    small = cv2.resize(frame, (int(frame.shape[1] * k), int(frame.shape[0] * k)))
    ox, oy = x + (w - small.shape[1]) // 2, y + (h - small.shape[0]) // 2
    img[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small

    if checker:
        draw_net(img, checker)
    for i, (line, color) in enumerate(status_lines(checker, checking, explanation)):
        put_text(img, line, (760, 490 + 30 * i), color, 0.8 if i == 0 else 0.55, 2 if i == 0 else 1)
    put_text(img, "space: check   n: new scramble   r: check again   m: mirror   q: quit", (16, HEIGHT - 14), GRAY, 0.5)
    return img


# ---------------------------------------------------------------- app

def run(cap, detect, color_detector, scrambles):
    scramble = checker = explanation = None
    checking, mirror = False, True
    tracker = FaceTracker()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break
        if checker is None:
            scramble = scrambles.get()
            if scramble:
                checker = ScrambleChecker(scramble)

        # Detect on the unmirrored picture: a mirrored face would never fit.
        faces, candidates = detect(frame, color_detector)
        tracks = tracker.update(faces)
        if checking and checker.result() != OK:
            before = checker.result(), [f.seen for f in checker.faces.values()]
            seen_now = {t.slot: t.face.colors for t in tracks if not t.missed}
            for slot in range(MAX_FACES):  # up to 3 faces at once, each in its own stream
                checker.update(seen_now.get(slot), stream=slot)
            result = checker.result()
            if result != WRONG:
                explanation = None
            elif (result, [f.seen for f in checker.faces.values()]) != before:
                explanation = checker.explain()

        preview = frame.copy()
        draw_detection(preview, tracks, candidates)
        if mirror:
            preview = cv2.flip(preview, 1)
        draw_slot_numbers(preview, tracks, mirror)
        cv2.imshow(WINDOW, draw_screen(preview, scramble, checker, checking, explanation))

        key = cv2.waitKey(1)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break  # window closed with the X button
        key = chr(key & 0xFF).lower() if key != -1 else ""
        if key in ("q", "\x1b"):
            break
        if key == "m":
            mirror = not mirror
        elif key == "n":
            scramble = checker = explanation = None
            checking = False
        elif key == "r" and checking or key == " " and checker and not checking:
            checker.restart()
            checking, explanation = True, None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classic", action="store_true", help="use the contour-based detector instead of YOLO")
    parser.add_argument("--hsv-colors", action="store_true", help="use the HSV rules instead of the color network")
    args = parser.parse_args()
    print(__doc__)
    detect = make_detector(args.classic)
    color_detector = make_color_detector(args.hsv_colors)
    cap = open_camera()
    if not cap.isOpened():
        raise SystemExit(CAMERA_HELP)
    try:
        run(cap, detect, color_detector, ScrambleSource())
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
