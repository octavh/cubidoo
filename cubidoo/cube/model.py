"""The cube itself: 27 cubies, moves in standard notation and how to read its faces.

No drawing or camera here - this is shared by the solver, scrambler, apps and training.
Standard orientation: white on top, green in front.
"""
import itertools
import math
import re

import numpy as np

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
