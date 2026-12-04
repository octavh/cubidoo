"""Tests for cubidoo/vision/cube_reader.py (reading the faces in view as one cube), no camera needed.

  python -m tests.test_cube_reader

Faces are made by looking at a scrambled virtual cube through a simple pinhole camera.
"""
import math
import random

import numpy as np

from cubidoo.cube.model import FACE_UP, Cube
from cubidoo.vision import cube_reader as cr
from cubidoo.vision.color_detector import COLOR_NAMES
from cubidoo.vision.face_detector import Face, grid_spacing
from cubidoo.vision.yolo_detector import canonical_indices

RNG = random.Random(3)
SURE = 0.97  # probability of the right color for a clearly seen sticker


def rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    m = np.eye(3)
    a, b = [i for i in range(3) if i != axis]
    m[a, a], m[a, b], m[b, a], m[b, b] = c, -s, s, c
    return m


def corner_view(signs=None):
    """World -> camera rotation (camera: x right, y down, z forward) that shows a corner of the
    cube (random, or the one at these x, y, z signs), so that three faces are in view, at a random roll."""
    signs = signs or [RNG.choice((-1, 1)) for _ in range(3)]
    corner = np.array(signs, float) / math.sqrt(3)
    # Turn the corner direction onto -z (toward the camera), then roll about z.
    z = -corner
    x = np.cross([0.3, 1, 0.1], z)
    x /= np.linalg.norm(x)
    to_camera = np.array([x, np.cross(z, x), z])
    tilt = rotation(0, RNG.uniform(-0.25, 0.25)) @ rotation(1, RNG.uniform(-0.25, 0.25))
    return tilt @ rotation(2, RNG.uniform(0, 2 * math.pi)) @ to_camera


def edge_view():
    """Shows two faces: looks at the middle of a random edge."""
    a, b = RNG.sample(range(3), 2)
    direction = np.zeros(3)
    direction[a], direction[b] = RNG.choice((-1, 1)), RNG.choice((-1, 1))
    z = -direction / np.linalg.norm(direction)
    x = np.cross(np.eye(3)[3 - a - b], z)
    to_camera = np.array([x, np.cross(z, x), z])
    return rotation(2, RNG.uniform(0, 2 * math.pi)) @ to_camera


def see(cube, R, distance=9.0, focal=600.0):
    """Faces of `cube` turned toward the camera: [(Face with sure colors, true colors)]."""
    t = np.array([0, 0, distance])

    def project(p):
        q = R @ p + t
        return focal * q[:2] / q[2] + 320

    seen = []
    for normal, up in FACE_UP.items():
        n, up = np.array(normal, float), np.array(up, float)
        if (R @ n) @ (R @ (1.5 * n) + t) >= -0.5:
            continue  # facing away, or too edge-on to read
        right = np.cross(up, n)
        points = np.array([project(1.5 * n + up * (1 - k // 3) + right * (k % 3 - 1)) for k in range(9)])
        order = canonical_indices(points)
        points, colors = points[order], [cube.face(normal)[i] for i in order]
        probs = np.full((9, len(COLOR_NAMES)), (1 - SURE) / (len(COLOR_NAMES) - 1))
        if all(c in COLOR_NAMES for c in colors):
            probs[np.arange(9), [COLOR_NAMES.index(c) for c in colors]] = SURE
        seen.append((Face(points, list(colors), [None] * 9, grid_spacing(points), probs), colors))
    return seen


def scrambled():
    cube = Cube()
    for _ in range(25):
        cube.apply(RNG.choice("UDLRFB") + RNG.choice(("", "'")))
    return cube


def blur(face, k, probs):
    """The sticker k of this face was hard to see: the reading is unsure (and maybe wrong)."""
    face.probs[k] = probs
    face.colors[k] = COLOR_NAMES[int(np.argmax(probs))]


def unsure(*likely):
    """Probabilities that favor these colors (first most), with a bit left for every color."""
    probs = np.full(len(COLOR_NAMES), 0.02)
    for weight, name in zip((0.45, 0.35, 0.2), likely):
        probs[COLOR_NAMES.index(name)] += weight
    return probs / probs.sum()


def test_real_cube_is_left_alone():
    """Correct readings are never changed: the rules fit every real cube, seen from any side."""
    for _ in range(300):
        cube = scrambled()
        for view in (corner_view(), edge_view()):
            seen = see(cube, view)
            faces = [f for f, _ in seen]
            cr.read_cube(faces)
            for face, colors in seen:
                assert face.colors == list(colors) and not face.fixed
                assert len(face.joined) == len(faces) - 1, (len(face.joined), len(faces))


def test_pieces_join_the_right_stickers():
    """Every group of stickers taken as one piece really is one piece (same cubie)."""
    for _ in range(200):
        cube = Cube()
        for c in cube.cubies:  # name every sticker after its cubie
            c.stickers = {n: tuple(c.pos) for n in c.stickers}
        seen = see(cube, corner_view())
        faces = [f for f, _ in seen]
        placed = cr.place_faces(faces)
        assert len(placed) == 3
        by_position = {}
        for i, (_, _, positions) in placed.items():
            for k in range(9):
                by_position.setdefault(tuple(positions[k]), set()).add(seen[i][1][k])
        assert len(by_position) == 19 and all(len(v) == 1 for v in by_position.values())


def test_corner_sticker_from_the_other_two():
    """A misread sticker of the corner seen from three sides follows from the other two."""
    fixed = 0
    for _ in range(100):
        cube = scrambled()
        seen = see(cube, corner_view())
        faces = [f for f, _ in seen]
        place = cr.place_faces(faces)
        for f in faces:
            f.joined = []
        others = [tuple(p) for i in (1, 2) for p in place[i][2]]
        corner = next(k for k in (0, 2, 6, 8) if others.count(tuple(place[0][2][k])) == 2)
        truth = seen[0][1][corner]
        wrong = RNG.choice([c for c in COLOR_NAMES if c != truth])
        blur(faces[0], corner, unsure(wrong, truth))
        cr.read_cube(faces)
        assert faces[0].colors[corner] == truth
        assert faces[0].fixed == [corner]
        fixed += 1
    assert fixed == 100


def test_edge_sticker():
    """An edge sticker read as a color its edge can't have (e.g. its own partner's color)."""
    for _ in range(100):
        cube = scrambled()
        seen = see(cube, edge_view())
        faces = [f for f, _ in seen]
        (i, (_, _, pos_i)), (j, (_, _, pos_j)) = cr.place_faces(faces).items()
        for f in faces:
            f.joined = []
        k = next(k for k in (1, 3, 5, 7) if any((pos_j[m] == pos_i[k]).all() for m in range(9)))
        m = next(m for m in range(9) if (pos_j[m] == pos_i[k]).all())
        truth, partner = seen[i][1][k], seen[j][1][m]
        blur(faces[i], k, unsure(partner, truth))  # same color twice on an edge: impossible
        cr.read_cube(faces)
        assert faces[i].colors[k] == truth, (faces[i].colors[k], truth, partner)


def test_unclear_center():
    """The centers of faces next to each other can't be the same or opposite colors."""
    for _ in range(50):
        seen = see(scrambled(), corner_view())
        faces = [f for f, _ in seen]
        truth = seen[1][1][4]
        opposite = {"white": "yellow", "yellow": "white", "red": "orange", "orange": "red",
                    "green": "blue", "blue": "green"}
        blur(faces[1], 4, unsure(opposite[seen[0][1][4]], truth))
        cr.read_cube(faces)
        assert faces[1].colors[4] == truth


def test_no_piece_twice():
    """Two edges read with the same colors: the unsure one is changed to a piece not in view."""
    changed = 0
    for _ in range(300):
        seen = see(scrambled(), corner_view())
        faces = [f for f, _ in seen]
        placed = cr.place_faces(faces)
        for f in faces:
            f.joined = []
        shared = {}  # position -> [(face, sticker)] for the edges seen from two sides
        for i, (_, _, positions) in placed.items():
            for k in (1, 3, 5, 7):
                shared.setdefault(tuple(positions[k]), []).append((i, k))
        edges = [v for v in shared.values() if len(v) == 2]
        (a, b), (c, d) = edges[:2]
        colors_ab = {seen[a[0]][1][a[1]], seen[b[0]][1][b[1]]}
        colors_c, colors_d = seen[c[0]][1][c[1]], seen[d[0]][1][d[1]]
        if colors_c not in colors_ab:
            continue
        # Read edge (c, d) as a copy of edge (a, b), with c unsure.
        copy = (colors_ab - {colors_c}).pop()
        if copy == colors_d or {colors_c, copy} != colors_ab:
            continue
        blur(faces[d[0]], d[1], unsure(copy, colors_d))
        cr.read_cube(faces)
        assert faces[d[0]].colors[d[1]] == colors_d
        changed += 1
    assert changed > 5, changed


def test_clearly_seen_impossible_piece_is_kept():
    """A sticker peeled off and put back wrong, seen clearly, is not 'fixed': the cube is impossible."""
    for _ in range(50):
        seen = see(scrambled(), corner_view())
        faces = [f for f, _ in seen]
        placed = cr.place_faces(faces)
        for f in faces:
            f.joined = []
        others = [tuple(p) for i in (1, 2) for p in placed[i][2]]
        corner = next(k for k in (0, 2, 6, 8) if others.count(tuple(placed[0][2][k])) == 2)
        truth = seen[0][1][corner]
        wrong = RNG.choice([c for c in COLOR_NAMES if c != truth])
        sure = np.full(len(COLOR_NAMES), (1 - SURE) / (len(COLOR_NAMES) - 1))
        sure[COLOR_NAMES.index(wrong)] = SURE
        blur(faces[0], corner, sure)
        cr.read_cube(faces)
        assert faces[0].colors[corner] == wrong and not any(f.fixed for f in faces)


def test_far_apart_faces_are_not_joined():
    """Faces of two cubes, or a face on its own, are read just as before."""
    for _ in range(50):
        one, other = see(scrambled(), corner_view()), see(scrambled(), corner_view())
        for f, _ in other:
            f.points = f.points + 400
        faces = [f for f, _ in one[:1] + other[:1]]
        blur(faces[0], 0, unsure("red", "orange"))
        cr.read_cube(faces)
        assert faces[0].colors[0] == "red" and not faces[0].fixed and not faces[0].joined


def test_hsv_probabilities():
    from cubidoo.vision.color_detector import ColorDetector
    detector = ColorDetector()
    for hue in range(0, 180, 3):
        for sat in (20, 50, 80, 200):
            patch = np.full((6, 6, 3), (hue, sat, 200), np.uint8)
            probs = detector.color_probs(patch)
            assert abs(probs.sum() - 1) < 1e-6
            assert COLOR_NAMES[int(np.argmax(probs))] == detector.classify(patch), (hue, sat)


def main():
    for test in (test_real_cube_is_left_alone, test_pieces_join_the_right_stickers,
                 test_corner_sticker_from_the_other_two, test_edge_sticker, test_unclear_center,
                 test_no_piece_twice, test_clearly_seen_impossible_piece_is_kept, test_far_apart_faces_are_not_joined,
                 test_hsv_probabilities):
        test()
        print("ok:", test.__name__, flush=True)


if __name__ == "__main__":
    main()
