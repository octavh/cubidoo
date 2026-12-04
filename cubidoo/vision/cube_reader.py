"""Read the faces in view as one cube, not as separate 3x3 grids.

Two or three faces seen at once belong to the same cube, and where two faces meet they share
pieces: the stickers along the shared edge are the two sides of the same edge and corner
pieces. A real cube has only 12 edges and 8 corners, each with its own fixed colors, so most
color mixes can't happen: no edge is white and yellow, no corner has two greens or red next to
orange, a corner's three colors always go around it in the same direction, and no piece is
there twice. Even a corner with one sticker hidden tells which corner it is.

read_cube finds which faces touch, puts every sticker on its piece, and then picks the colors
that the color reading finds most likely *and* that make real pieces. A sticker that was hard to
see (shadow, glare, a finger) then gets its color from the other stickers of its piece: e.g. of
a corner seen from three sides, two clear stickers decide the third. Stickers that were read
clearly are never changed, so a cube that really is impossible stays impossible.

Assumes the standard color scheme (white opposite yellow, green opposite blue, red opposite
orange, and white-green-red going counterclockwise around their corner), like the rest of Cubidoo.
"""
import itertools
from functools import lru_cache

import numpy as np

from cubidoo.cube.model import FACE_COLORS
from cubidoo.vision.color_detector import COLOR_NAMES

SIDES = [(0, 1, 2), (2, 5, 8), (8, 7, 6), (6, 3, 0)]  # top, right, bottom, left: clockwise around a face
JOIN_TOLERANCE = 0.15  # max distance between two faces' sides to be the same edge, as fraction of the edge length
PROB_FLOOR = 1e-4      # the color reading alone never rules a color out completely
# A sticker read at least this sure is never changed. Real misreads are much less sure, and a cube
# that really is impossible (stickers peeled off and swapped) has to stay impossible.
SURE_READING = 0.97
MAX_SEARCH = 20000     # search steps for making all pieces different (a few dozen are normally enough)

HOME = {COLOR_NAMES.index(color): np.array(normal) for normal, color in FACE_COLORS.items()}  # solved cube
GRID = np.array([(k % 3 - 1, k // 3 - 1) for k in range(9)])  # sticker -> (column, row) from the center


# ---------------------------------------------------------------- which faces touch

def side_outline(points, side):
    """Start corner, middle and end corner of one side of a face's outer edge in the image,
    clockwise around the face: half a sticker step beyond the outer stickers."""
    center = points[4]
    return np.array([points[i] + 0.5 * (points[i] - center) for i in SIDES[side]])


def find_joins(faces):
    """Face sides that lie on the same edge of the cube: [(error, face i, side, face j, side)],
    best fitting first."""
    outlines = [[side_outline(face.points, side) for side in range(4)] for face in faces]
    joins = []
    for i, j in itertools.combinations(range(len(faces)), 2):
        for si, sj in itertools.product(range(4), repeat=2):
            # Seen from outside, two faces go around their shared edge in opposite directions.
            a, b = outlines[i][si], outlines[j][sj][::-1]
            length = max(np.linalg.norm(a[2] - a[0]), np.linalg.norm(b[2] - b[0]), 1e-6)
            error = np.linalg.norm(a - b, axis=1).max() / length
            if error < JOIN_TOLERANCE:
                joins.append((error, i, si, j, sj))
    return sorted(joins)


def neighbor_positions(normal, positions, side, other_side):
    """Placement of a face whose side `other_side` lies on side `side` of a placed face
    (normal, 9 cubie positions): returns the new face's (normal, 9 cubie positions)."""
    edge = positions[list(SIDES[side])][::-1]  # the placed face's edge stickers, in the order of other_side
    toward = GRID[SIDES[other_side][1]]
    along = (GRID[SIDES[other_side][2]] - GRID[SIDES[other_side][0]]) // 2
    new = [edge[GRID[k] @ along + 1] - normal * (1 - GRID[k] @ toward) for k in range(9)]
    return positions[SIDES[side][1]] - positions[4], np.array(new)


def place_faces(faces):
    """Where the faces' stickers are on the cube, for faces that share an edge with another face:
    {face index: (group, outward normal, 9 cubie positions)}. Positions are in a frame of the
    cube with x right, y up and z toward the camera, the cube's center at 0 and its faces at
    +-1; each group of touching faces has its own frame. Also fills in Face.joined."""
    joins = find_joins(faces)
    links = {}
    for error, i, si, j, sj in joins:
        links.setdefault(i, []).append((si, j, sj))
        links.setdefault(j, []).append((sj, i, si))

    placed = {}
    for root in sorted(links):
        if root in placed:
            continue
        group = root
        front = np.array([(c, -r, 1) for c, r in GRID])
        placed[root] = (group, np.array([0, 0, 1]), front)
        queue = [root]
        while queue:
            i = queue.pop(0)
            _, normal, positions = placed[i]
            for side, j, other_side in links[i]:
                new_normal, new_positions = neighbor_positions(normal, positions, side, other_side)
                if j in placed:
                    if placed[j][0] != group or not (placed[j][2] == new_positions).all():
                        continue  # doesn't fit how the faces were put together so far
                else:
                    taken = [n for g, n, _ in placed.values() if g == group]
                    if any((abs(n) == abs(new_normal)).all() for n in taken):
                        continue  # two faces in the same place, or opposite faces both in view
                    placed[j] = (group, new_normal, new_positions)
                    queue.append(j)
                if not any(other is faces[j] for _, other in faces[i].joined):
                    faces[i].joined.append((side, faces[j]))
                    faces[j].joined.append((other_side, faces[i]))
    return placed


# ---------------------------------------------------------------- which colors a piece can have

def fits(normals, colors):
    """Whether stickers facing these directions (those of one piece, or the centers of faces
    next to each other) can have these colors on a real cube."""
    homes = [HOME[c] for c in colors]
    if len(set(colors)) < len(colors) or any((a == -b).all() for a, b in itertools.combinations(homes, 2)):
        return False
    # A corner can't be mirrored: its colors go around it the same way as on a solved cube.
    return len(colors) < 3 or round(np.linalg.det(np.array(normals))) == round(np.linalg.det(np.array(homes)))


@lru_cache(maxsize=None)
def piece_options(normals, shown):
    """The colors a piece can show. normals: the directions of all its stickers; shown: those
    in view. Returns [(colors of the shown stickers, piece)], where piece is the full set of the
    piece's colors, or None if the shown stickers don't tell which piece it is."""
    pieces = {}
    for colors in itertools.permutations(range(len(COLOR_NAMES)), len(normals)):
        if fits(normals, colors):
            seen = tuple(colors[normals.index(n)] for n in shown)
            pieces.setdefault(seen, set()).add(frozenset(colors))
    return [(seen, next(iter(p)) if len(p) == 1 else None) for seen, p in pieces.items()]


def sticker_normals(position):
    """Directions of all stickers of the piece at this cubie position."""
    return tuple(tuple(int(position[a]) if b == a else 0 for b in range(3)) for a in range(3) if position[a])


# ---------------------------------------------------------------- picking the colors

def best_choice(options):
    """One option per piece, [(score, colors, piece)] each sorted best first, so that the total
    score is highest and no piece is used twice. Returns the chosen option of every piece."""
    remaining = np.cumsum([opts[0][0] for opts in options][::-1])[::-1].tolist() + [0.0]
    best = [-np.inf, None]
    steps = [0]

    def search(i, used, total, chosen):
        steps[0] += 1
        if i == len(options):
            best[:] = [total, list(chosen)]
            return
        for option in options[i]:
            score, _, piece = option
            if total + score + remaining[i + 1] <= best[0] or steps[0] > MAX_SEARCH:
                return  # options are sorted: the rest can't do better
            if piece is not None and piece in used:
                continue
            chosen.append(option)
            search(i + 1, used | {piece} if piece else used, total + score, chosen)
            chosen.pop()

    search(0, frozenset(), 0.0, [])
    return best[1]


def as_key(vector):
    return tuple(int(v) for v in vector)


def read_group(faces, members):
    """Corrects the colors of a group of touching faces. members: {face index: (normal, positions)}."""
    log_probs = {i: np.log(np.maximum(faces[i].probs, PROB_FLOOR)) for i in members}
    stickers_at = {}
    for i, (_, positions) in members.items():
        for k in range(9):
            if k != 4:
                stickers_at.setdefault(tuple(positions[k]), []).append((i, k))
    units = []  # (stickers, their normals, options): pieces seen from more than one side, and the centers
    for position, stickers in stickers_at.items():
        if len(stickers) > 1:
            shown = tuple(as_key(members[i][0]) for i, _ in stickers)
            units.append((stickers, piece_options(sticker_normals(position), shown)))
    centers = [(i, 4) for i in members]
    normals = tuple(as_key(members[i][0]) for i in members)
    units.append((centers, [(colors, None) for colors, _ in piece_options(normals, normals)]))  # no piece to repeat

    options, kept = [], []
    for stickers, choices in units:
        read = [int(np.argmax(faces[i].probs[k])) for i, k in stickers]
        sure = [faces[i].probs[k].max() >= SURE_READING for i, k in stickers]
        choices = [(colors, piece) for colors, piece in choices
                   if all(c == r or not s for c, r, s in zip(colors, read, sure))]
        if not choices:
            continue  # clearly seen as it is: maybe the cube really is impossible
        scored = [(sum(log_probs[i][k, c] for (i, k), c in zip(stickers, colors)), colors, piece)
                  for colors, piece in choices]
        options.append(sorted(scored, key=lambda o: -o[0]))
        kept.append((stickers, choices))
    chosen = best_choice(options)
    if chosen is None:
        return
    for (stickers, _), (_, colors, _) in zip(kept, chosen):
        for (i, k), c in zip(stickers, colors):
            if COLOR_NAMES[c] != faces[i].colors[k]:
                faces[i].colors[k] = COLOR_NAMES[c]
                faces[i].fixed.append(k)


def read_cube(faces):
    """Reads faces that share edges together, as parts of one cube, and corrects their colors
    so that they make real pieces. Changes the faces: colors, fixed (the stickers whose color
    was changed) and joined (the sides shared with other faces). Faces without color
    probabilities, or that touch no other face, are left as they are."""
    for face in faces:
        face.joined, face.fixed = [], []
    faces_read = [f for f in faces if f.probs is not None]
    placed = place_faces(faces_read)
    for group in {g for g, _, _ in placed.values()}:
        read_group(faces_read, {i: (n, p) for i, (g, n, p) in placed.items() if g == group})
    return faces
