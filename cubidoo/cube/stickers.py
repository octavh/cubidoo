"""The cube as 54 sticker colors, and moves as reorderings of them.

Much faster than turning a model.Cube, so that many possible states can be tried per camera
frame (scramble checker, cube copier). Faces in the order U R F D L B, each row-major as
Cube.face() shows it.
"""
import numpy as np

from cubidoo.cube.model import Cube, parse_scramble
from cubidoo.cube.solver import FACE_NORMALS, MOVE_NAMES


def faces_array(cube):
    """All 54 sticker colors of a model.Cube."""
    return np.array([cube.face(n) for n in FACE_NORMALS.values()]).ravel()  # faces U R F D L B


def _permutations():
    """For every move and rotation: where each of the 54 stickers comes from. Much faster than
    turning a virtual cube, so that many possible mistakes can be tried."""
    perms = {}
    for name in MOVE_NAMES + [r + s for r in "xyz" for s in ("", "2", "'")]:
        cube, number = Cube(), 0
        for normal in FACE_NORMALS.values():  # number the stickers in the order of faces_array
            for spot in _face_spots(cube, normal):
                spot[normal] = number
                number += 1
        for move in parse_scramble(name):
            cube.apply(move)
        perms[name] = faces_array(cube)
    return perms


def _face_spots(cube, normal):
    """The sticker dicts of one face's cubies, in the order of Cube.face()."""
    found = [c.stickers for c in cube.cubies if tuple(normal) in c.stickers]
    for i, stickers in enumerate(found):
        stickers[normal] = i
    order = cube.face(normal)
    return [found[i] for i in order]


SOLVED = faces_array(Cube())
PERMS = _permutations()


def apply(stickers, moves):
    """The 54 sticker colors after these moves (names from PERMS, e.g. "R", "U2", "F'")."""
    for move in moves:
        stickers = stickers[PERMS[move]]
    return stickers


def stickers_after(moves):
    """All 54 sticker colors after these moves on a solved cube."""
    return apply(SOLVED, moves)


def to_faces(stickers):
    """{face letter: 9 colors} for the solver."""
    return {letter: list(stickers[9 * i:9 * i + 9]) for i, letter in enumerate(FACE_NORMALS)}


def from_faces(faces):
    """54 sticker colors from {face letter: 9 colors}."""
    return np.array([color for letter in FACE_NORMALS for color in faces[letter]])
