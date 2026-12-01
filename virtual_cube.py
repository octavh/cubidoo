"""Virtual 3x3 cube you can turn and spin, like a real one.

Controls (click the window first so it has keyboard focus):
  u d l r f b     turn that face clockwise (as seen when looking at that face)
  m e s           turn a middle slice (M follows L, E follows D, S follows F)
  x y z           rotate the whole cube (x follows R, y follows U, z follows F)
  Shift + letter  turn counter-clockwise (or press ' first, then the letter)
                  Caps Lock has no effect on turn direction
  mouse drag      rotate the whole cube freely (left/right, up/down)
                  if another face is on top or in front afterwards, your next move
                  is listed with the x, y, z rotation that leads there

Turns are relative to how you are holding the cube, like on a real one: "u" turns
whichever face is currently on top of the screen, "f" the one facing you, etc.
  space           new WCA scramble (starts again from a solved cube)
  Enter           type your own scramble (e.g. R U R' U2 F), Enter again to apply, Esc to cancel
  Ctrl+V or p     apply the scramble you copied (while typing, Ctrl+V pastes into the box)
  backspace       undo last turn
  0               reset to solved
  q / Esc         quit

Start from your own scramble:   python virtual_cube.py "R U R' U2 F"
Scrambles use standard notation with white on top and green in front.
"""
import ctypes
import itertools
import math
import multiprocessing
import re
import sys
import time
from collections import deque

import cv2
import numpy as np

import scrambler
from display import DISPLAY_BGR

# Outward face normal -> sticker color (standard scheme: white top, green front).
FACE_COLORS = {
    (0, 1, 0): "white", (0, -1, 0): "yellow",
    (0, 0, 1): "green", (0, 0, -1): "blue",
    (1, 0, 0): "red", (-1, 0, 0): "orange",
}
# Move letter -> (axis 0=x/1=y/2=z, layer coordinate, quarter turns about +axis for a clockwise turn).
# x points right, y up, z toward the viewer (front face).
MOVES = {
    "U": (1, 1, -1), "D": (1, -1, 1), "E": (1, 0, 1),
    "R": (0, 1, -1), "L": (0, -1, 1), "M": (0, 0, 1),
    "F": (2, 1, -1), "B": (2, -1, 1), "S": (2, 0, -1),
    "x": (0, None, -1), "y": (1, None, -1), "z": (2, None, -1),  # layer None: the whole cube
}
# For reading a face as a 3x3 grid: normal -> "up" direction when looking at that face.
FACE_UP = {
    (0, 0, 1): (0, 1, 0), (0, 0, -1): (0, 1, 0), (1, 0, 0): (0, 1, 0), (-1, 0, 0): (0, 1, 0),
    (0, 1, 0): (0, 0, -1), (0, -1, 0): (0, 0, 1),
}

TURN_TIME = 0.14          # seconds per animated quarter turn
SCRAMBLE_TURN_TIME = 0.06
MIN_TURN_TIME = 0.04      # fastest a turn plays when several are waiting in line
WINDOW = "Virtual Cube"
SIZE = 720
CAM_DIST = 9.0
FOCAL = 1.2 * SIZE
BODY_BGR = (25, 25, 25)
BG_BGR = (60, 50, 45)
STICKER_HALF = 0.42       # sticker half-size (cubie half-size is 0.5)
LIGHT = np.array([-0.3, 0.5, 1.0]) / np.linalg.norm([-0.3, 0.5, 1.0])


def axis_rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def parse_move(move):
    """'R' -> (axis, layer, quarter turns); "R'" turns the other way."""
    axis, layer, quarters = MOVES[move[0]]
    return axis, layer, -quarters if move.endswith("'") else quarters


def inverse(move):
    return move[:-1] if move.endswith("'") else move + "'"


def move_labels(history):
    """Names of the moves in history, as you would write them down: two equal turns in a
    row become one (U U -> U2), and where the cube was dragged around between two moves,
    the rotation is added (F, drag, F -> F y F)."""
    labels, holding = [], START_HOLD
    for label, _, hold in history:
        rotation = ROTATION_NAMES[matrix_key(np.array(hold) @ np.array(holding).T)] if hold != holding else ()
        holding = hold
        for name in (*rotation, label):
            if labels and labels[-1] == name and not name.endswith("2"):
                labels[-1] = name[0] + "2"
            else:
                labels.append(name)
    return labels


def count_moves(labels):
    """Rotations of the whole cube don't count as moves."""
    return sum(label[0] not in "xyz" for label in labels)


def snap(v, exclude=()):
    """Nearest world axis direction to vector v, e.g. (0, -1, 0)."""
    axis = max((a for a in range(3) if a not in exclude), key=lambda a: abs(v[a]))
    n = np.zeros(3, int)
    n[axis] = 1 if v[axis] > 0 else -1
    return n


def held(view):
    """How the cube is being held: world directions to the right, up and toward the viewer."""
    up = snap(view.T @ (0, 1, 0))  # world direction currently pointing up on screen
    front = snap(view.T @ (0, 0, 1), exclude=[int(np.argmax(np.abs(up)))])
    return np.array([np.cross(up, front), up, front])


def matrix_key(m):
    return tuple(tuple(int(x) for x in row) for row in m)


def _rotation_names():
    """Shortest way to write each of the 24 rotations of the whole cube with x, y and z."""
    single = {}
    for axis, name in enumerate("xyz"):
        for suffix, quarters in (("", -1), ("'", 1), ("2", 2)):
            single[name + suffix] = np.rint(axis_rotation(axis, quarters * math.pi / 2)).astype(int)
    names = {matrix_key(np.eye(3)): ()}
    for name, m in single.items():
        names[matrix_key(m)] = (name,)
    for (first, a), (second, b) in itertools.product(single.items(), repeat=2):
        names.setdefault(matrix_key(b @ a), (first, second))
    return names


START_HOLD = matrix_key(np.eye(3))  # white on top, green in front
ROTATION_NAMES = _rotation_names()


def view_turn(letter, prime, view):
    """Turn for a move letter relative to the current view -> world (axis, layer, quarters)."""
    right, up, front = held(view)
    face = {"M": "L", "E": "D", "S": "F", "x": "R", "y": "U", "z": "F"}.get(letter, letter)
    n = {"U": up, "D": -up, "F": front, "B": -front, "R": right, "L": -right}[face]
    axis = int(np.argmax(np.abs(n)))
    sign = int(n[axis])
    layer = None if letter in "xyz" else 0 if letter in "MES" else sign
    quarters = -sign  # clockwise seen from outside = -90 degrees about the outward normal
    return axis, layer, -quarters if prime else quarters


def orthonormalize(m):
    u, _, vt = np.linalg.svd(m)
    return u @ vt


class Cubie:
    def __init__(self, pos):
        self.pos = np.array(pos)
        # Sticker normals are stored in world space and rotate with the cubie.
        self.stickers = {n: color for n, color in FACE_COLORS.items() if np.dot(n, pos) == 1}


class Cube:
    def __init__(self):
        self.reset()

    def reset(self):
        self.cubies = [Cubie(p) for p in itertools.product((-1, 0, 1), repeat=3)]

    def apply(self, move):
        """Apply a move in world notation, e.g. "R" or "U'"."""
        self.apply_turn(*parse_move(move))

    def apply_turn(self, axis, layer, quarters):
        rot = np.rint(axis_rotation(axis, quarters * math.pi / 2)).astype(int)
        for c in self.cubies:
            if layer is None or c.pos[axis] == layer:
                c.pos = rot @ c.pos
                c.stickers = {tuple(int(x) for x in rot @ n): col for n, col in c.stickers.items()}

    def is_solved(self):
        faces = {}
        for c in self.cubies:
            for n, color in c.stickers.items():
                faces.setdefault(n, set()).add(color)
        return all(len(colors) == 1 for colors in faces.values())

    def center_color(self, normal):
        """Color of the center sticker on the face pointing in world direction `normal`."""
        normal = tuple(int(x) for x in normal)
        return next(c.stickers[normal] for c in self.cubies if tuple(c.pos) == normal)

    def face(self, normal):
        """9 color names of one face, row-major, as seen looking straight at it
        (same layout the camera detector reports)."""
        n, up = np.array(normal), np.array(FACE_UP[tuple(normal)])
        right = np.cross(up, n)
        by_pos = {tuple(c.pos): c for c in self.cubies}
        return [by_pos[tuple(n + up * (1 - r) + right * (col - 1))].stickers[tuple(normal)]
                for r in range(3) for col in range(3)]


def move_letter(ch):
    """Letters are written U, R, M... for turns and x, y, z for rotations."""
    return ch.lower() if ch.lower() in "xyz" else ch.upper()


def parse_scramble(text):
    """ "R U2 F' M" -> ["R", "U", "U", "F'", "M"]. Raises ValueError on anything unknown."""
    text = text.replace("’", "'").replace("′", "'").replace("`", "'")  # pasted primes
    moves = []
    for token in re.findall(r"[A-Za-z](?:2'|'2|2|')?|\S", text):
        face = move_letter(token[0])
        if face not in MOVES:
            raise ValueError(f"unknown move '{token}' (use U D L R F B M E S x y z with ' or 2)")
        if "2" in token:
            moves += [face, face]
        else:
            moves.append(face + ("'" if "'" in token else ""))
    return moves


# ---------------------------------------------------------------- rendering

# The 6 face directions of a cubie: outward normal and two in-face axes.
DIRS = [(a, s) for a in range(3) for s in (-1, 1)]
DIR_N = np.array([np.eye(3)[a] * s for a, s in DIRS])
DIR_U = np.array([np.eye(3)[(a + 1) % 3] for a, _ in DIRS])
DIR_V = np.array([np.eye(3)[(a + 2) % 3] for a, _ in DIRS])
SQUARE = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)], float)
SHADED = {name: np.array(bgr, float) for name, bgr in DISPLAY_BGR.items()}
BACKGROUND = np.full((SIZE, SIZE, 3), BG_BGR, np.uint8)


def render(cube, view, turning=None):
    """turning: (axis, layer, angle) of a layer (or the whole cube) mid-animation, or None.

    All geometry is computed with a few vectorized numpy calls; only the polygon
    filling loops in Python."""
    img = BACKGROUND.copy()  # much faster than np.full with a color every frame
    cam_world = view.T @ np.array([0.0, 0.0, CAM_DIST])
    axis, layer, angle = turning if turning else (1, None, 0.0)
    turn_rot = axis_rotation(axis, angle)

    # Painter's algorithm: the three slabs along the turning axis are separated by planes,
    # so draw the slabs farthest from the camera first; same idea for cubies inside a slab.
    pos, dirs, moving, colors = [], [], [], []
    for k in sorted((-1, 0, 1), key=lambda k: -abs(k - cam_world[axis])):
        slab_moves = turning is not None and layer in (None, k)
        rot = turn_rot if slab_moves else np.eye(3)
        cam_slab = rot.T @ cam_world
        others = [a for a in range(3) if a != axis]
        group = [c for c in cube.cubies if c.pos[axis] == k]
        group.sort(key=lambda c: -sum(abs(c.pos[a] - cam_slab[a]) for a in others))
        for c in group:
            for d, (a, s) in enumerate(DIRS):
                # Only outer faces can be seen, plus the inner faces a turning layer uncovers.
                if c.pos[a] != s and not (turning and a == axis):
                    continue
                pos.append(c.pos)
                dirs.append(d)
                moving.append(slab_moves)
                n = [0, 0, 0]
                n[a] = s
                colors.append(c.stickers.get(tuple(n)))

    pos, dirs = np.array(pos, float), np.array(dirs)
    mats = np.where(np.array(moving)[:, None, None], view @ turn_rot, view)  # (F, 3, 3)
    n, u, v = DIR_N[dirs], DIR_U[dirs], DIR_V[dirs]
    centers = pos + 0.5 * n

    def corners(center, half):  # (F, 4, 3) in view space
        pts = center[:, None] + half * (SQUARE[None, :, :1] * u[:, None] + SQUARE[None, :, 1:] * v[:, None])
        return np.einsum("fij,fkj->fki", mats, pts)

    def project(p):  # (F, 4, 3) -> (F, 4, 2) pixel coords, x16 for sub-pixel drawing
        d = CAM_DIST - p[..., 2]
        xy = np.stack([SIZE / 2 + FOCAL * p[..., 0] / d, SIZE / 2 - FOCAL * p[..., 1] / d], -1)
        return np.round(xy * 16).astype(np.int32)

    n_view = np.einsum("fij,fj->fi", mats, n)
    c_view = np.einsum("fij,fj->fi", mats, centers)
    visible = np.einsum("fi,fi->f", n_view, np.array([0, 0, CAM_DIST]) - c_view) > 0
    shade = 0.6 + 0.4 * np.clip(n_view @ LIGHT, 0, None)
    body = project(corners(centers, 0.5))
    sticker = project(corners(centers + 0.002 * n, STICKER_HALF))

    for f in np.flatnonzero(visible):
        cv2.fillPoly(img, [body[f]], BODY_BGR, cv2.LINE_AA, shift=4)
        if colors[f]:
            color = tuple(int(x) for x in SHADED[colors[f]] * shade[f])
            cv2.fillPoly(img, [sticker[f]], color, cv2.LINE_AA, shift=4)
    return img


def read_clipboard():
    """Text on the clipboard, or "" if there is none."""
    if sys.platform == "win32":
        k32, u32 = ctypes.windll.kernel32, ctypes.windll.user32
        u32.GetClipboardData.restype = ctypes.c_void_p
        k32.GlobalLock.argtypes = [ctypes.c_void_p]
        k32.GlobalLock.restype = ctypes.c_void_p
        k32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        if not u32.OpenClipboard(None):
            return ""
        try:
            handle = u32.GetClipboardData(13)  # CF_UNICODETEXT
            if not handle:
                return ""
            ptr = k32.GlobalLock(handle)
            try:
                return ctypes.wstring_at(ptr) if ptr else ""
            finally:
                k32.GlobalUnlock(handle)
        finally:
            u32.CloseClipboard()
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        try:
            return root.clipboard_get()
        finally:
            root.destroy()
    except Exception:
        return ""


def clean_pasted(text):
    """One line of plain text: curly primes -> ', newlines/tabs -> single spaces."""
    text = text.replace("’", "'").replace("′", "'").replace("`", "'")
    return " ".join(text.split())


def ctrl_held():
    return sys.platform == "win32" and bool(ctypes.windll.user32.GetKeyState(0x11) & 0x8000)


def caps_lock_on():
    """Whether Caps Lock is on (Windows only; elsewhere assume off)."""
    if sys.platform != "win32":
        return False
    return bool(ctypes.windll.user32.GetKeyState(0x14) & 1)


def put_text(img, text, org, color=(230, 230, 230), scale=0.5):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------- app

def main(scramble=""):
    print(__doc__)
    cube = Cube()
    # World -> view rotation. Starts showing the top, front and right faces.
    view = axis_rotation(0, math.radians(25)) @ axis_rotation(1, math.radians(-35))
    # queue: (label, turn, duration, hold); history: (label, turn, hold). hold is how the cube was
    # held when the move was made, or None for turns that don't belong in the history.
    queue, history = deque(), []
    anim = None  # (label, turn, start time, duration, hold)
    idle_since = time.perf_counter()  # when the last turn ended (or now, if idle)
    prime_next = False
    drag = {"last": None}
    typing = None          # scramble text being typed, or None when not typing
    message = None         # (error text, show until time)
    scramble_label = ""    # the scramble the cube was started from, shown on screen
    want_scramble = False  # space was pressed, waiting for the next scramble to be ready
    # Scrambles are made ahead of time in another process, so the window never freezes.
    scrambles, other_end = multiprocessing.Pipe()
    multiprocessing.Process(target=scrambler.serve, args=(other_end,), daemon=True).start()
    other_end.close()
    scrambles.send(None)  # ask for the first one

    def start_from(text):
        """Reset, then apply a scramble instantly. Raises ValueError if it can't be read."""
        nonlocal anim, scramble_label, want_scramble
        moves = parse_scramble(text)  # parse first, so a typo leaves the cube untouched
        cube.reset()
        for m in moves:
            cube.apply(m)
        queue.clear()
        history.clear()
        anim = None
        want_scramble = False
        scramble_label = " ".join(text.split())

    if scramble.strip():
        start_from(scramble)

    def on_mouse(event, x, y, flags, _):
        nonlocal view
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["last"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            drag["last"] = None
        elif event == cv2.EVENT_MOUSEMOVE and drag["last"] and flags & cv2.EVENT_FLAG_LBUTTON:
            dx, dy = x - drag["last"][0], y - drag["last"][1]
            # Rotate about the screen's vertical and horizontal axes - no limits, any orientation.
            view = axis_rotation(1, dx * 0.01) @ axis_rotation(0, dy * 0.01) @ view
            view = orthonormalize(view)  # keep rounding errors from distorting the cube
            drag["last"] = (x, y)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)

    while True:
        now = time.perf_counter()
        turning = None
        # Finish any turns whose time is up and start the next one in the same frame,
        # timed from when the previous one ended, so queued turns flow without pauses.
        while anim or queue:
            if anim is None:
                label, turn, duration, hold = queue.popleft()
                # Turns waiting in line play faster, so the cube keeps up with fast typing.
                duration = max(MIN_TURN_TIME, duration / (1 + len(queue)))
                anim = (label, turn, max(now - duration, idle_since), duration, hold)
            label, turn, start, duration, hold = anim
            t = (now - start) / duration
            if t < 1:
                axis, layer, quarters = turn
                eased = 1 - (1 - t) ** 3  # ease-out: moves right away, settles gently
                turning = (axis, layer, quarters * math.pi / 2 * eased)
                break
            cube.apply_turn(*turn)
            if hold is not None:
                history.append((label, turn, hold))
            anim = None
            idle_since = start + duration  # next queued turn starts exactly when this ended
        if anim is None and not queue:
            idle_since = now

        if want_scramble and anim is None and not queue and typing is None:
            try:
                text = scrambles.recv() if scrambles.poll() else None
                if text:
                    scrambles.send(None)  # start on the next one
            except (EOFError, OSError):
                text = None
                want_scramble = False
                message = ("The scrambler stopped working - restart the program", now + 4)
            if text:
                start_from("")  # WCA scrambles start from a solved cube
                scramble_label = text
                queue.extend((m, parse_move(m), SCRAMBLE_TURN_TIME, None) for m in parse_scramble(text))

        img = render(cube, view, turning)

        if typing is not None:
            cv2.rectangle(img, (0, SIZE - 130), (SIZE, SIZE - 60), (90, 60, 30), -1)
            cursor = "_" if int(now * 2) % 2 == 0 else " "
            put_text(img, "TYPING A SCRAMBLE - keys won't turn the cube", (12, SIZE - 108),
                     (120, 220, 255), 0.55)
            shown = typing if len(typing) <= 55 else "..." + typing[-52:]  # long pastes: show the end
            put_text(img, f"Scramble: {shown}{cursor}", (12, SIZE - 84), scale=0.6)
            put_text(img, "Enter: apply   Ctrl+V: paste   Esc: cancel   (white top, green front)",
                     (12, SIZE - 66), (200, 200, 200), 0.45)
        elif want_scramble:
            put_text(img, "Preparing a scramble...", (12, SIZE - 70), (120, 220, 255), 0.55)
        elif message and now < message[1]:
            put_text(img, message[0], (12, SIZE - 70), (100, 100, 255), 0.55)

        busy = anim is not None or bool(queue)
        made = move_labels(history)
        if cube.is_solved() and not busy:
            put_text(img, "SOLVED", (12, 30), (120, 255, 120), 0.8)
        else:
            put_text(img, f"moves: {count_moves(made)}", (12, 30), scale=0.7)
        put_text(img, " ".join(made[-14:]), (12, 58), (190, 190, 190))
        _, top, front = held(view)
        put_text(img, f"top: {cube.center_color(top)}   front: {cube.center_color(front)}",
                 (SIZE - 260, 30), (190, 190, 190))
        if scramble_label:
            put_text(img, f"scramble: {scramble_label}", (12, 84), (170, 170, 170), 0.45)
        if prime_next:
            put_text(img, "next turn: counter-clockwise", (12, 110), (120, 200, 255))
        put_text(img, "udlrfb mes: turn  xyz / drag: rotate cube  Shift: reverse  Ctrl+V / p: paste scramble",
                 (12, SIZE - 36), scale=0.45)
        put_text(img, "space: WCA scramble  Enter: type scramble  backspace: undo  0: reset  q: quit",
                 (12, SIZE - 14), scale=0.45)
        cv2.imshow(WINDOW, img)

        key = cv2.waitKey(1)  # short wait = more frames per second = smoother motion
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break  # window closed with the X button
        if key == -1:
            continue
        key &= 0xFF
        ch = chr(key)
        # Ctrl+V arrives as code 22, or as "v" with Ctrl held, depending on the system.
        paste = key == 22 or (ch.lower() == "v" and ctrl_held())

        if typing is not None:  # typing a scramble: keys type text instead of turning
            if paste:
                typing += clean_pasted(read_clipboard())
            elif key in (13, 10):  # Enter
                try:
                    start_from(typing)
                except ValueError as e:
                    message = (str(e), now + 4)
                typing = None
            elif key == 27:  # Esc
                typing = None
            elif key == 8:  # Backspace
                typing = typing[:-1]
            elif 32 <= key < 127:
                typing += ch
            continue

        if key == 27 or ch.lower() == "q":
            break
        if key in (13, 10):  # Enter: start typing a scramble
            typing = ""
        elif paste or ch.lower() == "p":  # apply the copied scramble right away
            pasted = clean_pasted(read_clipboard())
            if not pasted:
                message = ("Clipboard is empty - copy a scramble first", now + 4)
            else:
                try:
                    start_from(pasted)
                except ValueError as e:
                    message = (f"Pasted text isn't a scramble: {e}", now + 4)
        elif move_letter(ch) in MOVES:
            # Shift makes the letter uppercase, but Caps Lock flips the case too,
            # so undo the Caps Lock flip: only Shift decides the direction.
            shifted = ch.isupper() != caps_lock_on()
            prime = shifted != prime_next
            letter = move_letter(ch)
            label = letter + ("'" if prime else "")
            queue.append((label, view_turn(letter, prime, view), TURN_TIME, matrix_key(held(view))))
            prime_next = False
        elif ch == "'":
            prime_next = not prime_next
        elif ch == " " and not busy:
            want_scramble = True
        elif key == 8 and history and not busy:  # backspace
            label, (axis, layer, quarters), _ = history.pop()
            queue.append((inverse(label), (axis, layer, -quarters), TURN_TIME, None))
        elif ch == "0":
            cube.reset()
            queue.clear()
            history.clear()
            anim = None
            want_scramble = False
            scramble_label = ""

    cv2.destroyAllWindows()


if __name__ == "__main__":
    scramble = " ".join(sys.argv[1:])
    try:
        parse_scramble(scramble)
    except ValueError as e:
        raise SystemExit(f"Invalid scramble: {e}")
    main(scramble)
