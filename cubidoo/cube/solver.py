"""Rubik's cube solver: finds a short solution for any valid 3x3 cube.

  python -m cubidoo.cube.solver "R U R' U2 F"     solve this scramble (white on top, green in front)
  python -m cubidoo.cube.solver                   solve a random scramble
  python -m cubidoo.cube.solver --time 10 "..."   search longer for a shorter solution

From other code:
  solve_cube(cube)      a cubidoo.cube.model.Cube
  solve_faces(faces)    {"U": [9 color names], "R": ..., "F": ..., "D": ..., "L": ..., "B": ...},
                        each face row-major as seen looking straight at it
                        (U with B at its top edge, D with F at its top edge, the others with U)
Both return a list of moves such as ["R", "U2", "F'"], and raise ValueError when no real
cube can look like that.

How it works (Kociemba's two-phase algorithm):
  phase 1  orient all corners and edges and bring the 4 middle-layer edges into their layer
  phase 2  solve the rest using only U, D and half turns of R, L, F, B
Both are depth-first searches that use lookup tables to skip dead ends. The first solution
found is not always short, so the search continues until the time limit.
"""
import argparse
import hashlib
import itertools
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from cubidoo.paths import SOLVER_TABLES_PATH

TABLES_PATH = SOLVER_TABLES_PATH  # made on the first run; safe to delete

FACES = "URFDLB"
MOVE_NAMES = [face + suffix for face in FACES for suffix in ("", "2", "'")]
PHASE2_MOVES = [m for m, name in enumerate(MOVE_NAMES) if name[0] in "UD" or name.endswith("2")]
TIME_LIMIT = 2.0        # seconds spent looking for shorter solutions
MAX_PHASE2 = 12         # longest phase 2 tried; below 12 a few cubes (e.g. the superflip) take very long
GOOD_ENOUGH = 18        # stop early at this length; most cubes can't be solved in fewer moves

# Cubie positions. Corners list their stickers clockwise starting with the U/D sticker.
CORNERS = ["URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB"]
EDGES = ["UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR"]
# Where each position's stickers are: (face, number 1-9 row-major), same order as the names.
CORNER_STICKERS = ["U9 R1 F3", "U7 F1 L3", "U1 L1 B3", "U3 B1 R3",
                   "D3 F9 R7", "D1 L9 F7", "D7 B9 L7", "D9 R9 B7"]
EDGE_STICKERS = ["U6 R2", "U8 F2", "U4 L2", "U2 B2", "D6 R8", "D2 F8", "D4 L8", "D8 B8",
                 "F6 R4", "F4 L6", "B6 L4", "B4 R6"]

# A cube state is (cp, co, ep, eo): which corner/edge sits in each position, and its twist/flip.
SOLVED = (tuple(range(8)), (0,) * 8, tuple(range(12)), (0,) * 12)
NO_TWIST, NO_FLIP = (0,) * 8, (0,) * 12
QUARTER_TURNS = {
    "U": ((3, 0, 1, 2, 4, 5, 6, 7), NO_TWIST, (3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11), NO_FLIP),
    "R": ((4, 1, 2, 0, 7, 5, 6, 3), (2, 0, 0, 1, 1, 0, 0, 2), (8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0), NO_FLIP),
    "F": ((1, 5, 2, 3, 0, 4, 6, 7), (1, 2, 0, 0, 2, 1, 0, 0), (0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11),
          (0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0)),
    "D": ((0, 1, 2, 3, 5, 6, 7, 4), NO_TWIST, (0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11), NO_FLIP),
    "L": ((0, 2, 6, 3, 4, 1, 5, 7), (0, 1, 2, 0, 0, 2, 1, 0), (0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11), NO_FLIP),
    "B": ((0, 1, 3, 7, 4, 5, 2, 6), (0, 0, 1, 2, 0, 0, 2, 1), (0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7),
          (0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1)),
}
# Rotation of the whole cube by 120 degrees about the URF corner, as a state.
ROTATE_URF = ((0, 4, 5, 1, 3, 7, 6, 2), (1, 2, 1, 2, 2, 1, 2, 1),
              (1, 8, 5, 9, 3, 11, 7, 10, 0, 4, 6, 2), (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1))


# ---------------------------------------------------------------- cube states

def multiply(a, b):
    """State a followed by b."""
    acp, aco, aep, aeo = a
    bcp, bco, bep, beo = b
    return (tuple(acp[i] for i in bcp), tuple((aco[i] + t) % 3 for i, t in zip(bcp, bco)),
            tuple(aep[i] for i in bep), tuple((aeo[i] + f) % 2 for i, f in zip(bep, beo)))


def invert(a):
    cp, co, ep, eo = [0] * 8, [0] * 8, [0] * 12, [0] * 12
    for i, (c, t) in enumerate(zip(a[0], a[1])):
        cp[c], co[c] = i, -t % 3
    for i, (e, f) in enumerate(zip(a[2], a[3])):
        ep[e], eo[e] = i, f
    return tuple(cp), tuple(co), tuple(ep), tuple(eo)


def _all_moves():
    moves = []
    for face in FACES:
        quarter = QUARTER_TURNS[face]
        half = multiply(quarter, quarter)
        moves += [quarter, half, multiply(half, quarter)]
    return moves


MOVES = _all_moves()


def apply_moves(state, names):
    for name in names:
        state = multiply(state, MOVES[MOVE_NAMES.index(name)])
    return state


def parity(perm):
    return sum(perm[i] > perm[j] for i in range(len(perm)) for j in range(i + 1, len(perm))) % 2


def _read_piece(stickers, index):
    """Find which piece has these stickers: (piece index, rotation) or None."""
    for turn in range(len(stickers)):
        name = "".join(stickers[turn:] + stickers[:turn])
        if name in index:
            return index[name], turn
    return None


def state_from_faces(faces):
    """Cube state from {"U": [9 colors], ...}. Raises ValueError if the cube is impossible."""
    missing = [f for f in FACES if f not in faces]
    if missing:
        raise ValueError(f"missing faces: {', '.join(missing)}")
    for f in FACES:
        if len(faces[f]) != 9:
            raise ValueError(f"face {f} has {len(faces[f])} stickers instead of 9")

    face_of = {faces[f][4]: f for f in FACES}  # center color -> face letter
    if len(face_of) != 6:
        raise ValueError("two faces have the same center color")
    stickers = [color for f in FACES for color in faces[f]]
    for color in stickers:
        if color not in face_of:
            raise ValueError(f"color {color!r} is not the color of any center")
    for color in face_of:
        if stickers.count(color) != 9:
            raise ValueError(f"there are {stickers.count(color)} {color} stickers instead of 9")

    def read(places, names, kind):
        index = {name: i for i, name in enumerate(names)}
        which, turns = [], []
        for place, position in zip(places, names):
            colors = [faces[s[0]][int(s[1]) - 1] for s in place.split()]
            found = _read_piece([face_of[c] for c in colors], index)
            if found is None:
                raise ValueError(f"the {kind} at {position} has colors {'/'.join(colors)}, "
                                 f"but no such {kind} exists")
            if found[0] in which:
                raise ValueError(f"the {'/'.join(colors)} {kind} appears twice")
            which.append(found[0])
            turns.append(found[1])
        return tuple(which), tuple(turns)

    cp, co = read(CORNER_STICKERS, CORNERS, "corner")
    ep, eo = read(EDGE_STICKERS, EDGES, "edge")
    if sum(co) % 3:
        raise ValueError("a corner is twisted - this cube can't be solved by turning faces")
    if sum(eo) % 2:
        raise ValueError("an edge is flipped - this cube can't be solved by turning faces")
    if parity(cp) != parity(ep):
        raise ValueError("two pieces are swapped - this cube can't be solved by turning faces")
    return cp, co, ep, eo


# ---------------------------------------------------------------- lookup tables

def _rank_perms(perms):
    """Index of each row in itertools.permutations order."""
    n = perms.shape[1]
    rank = np.zeros(len(perms), np.int64)
    for i in range(n):
        rank = rank * (n - i) + (perms[:, i + 1:] < perms[:, i:i + 1]).sum(axis=1)
    return rank


def _rank_perm(perm):
    n, rank = len(perm), 0
    for i in range(n):
        rank = rank * (n - i) + sum(p < perm[i] for p in perm[i + 1:])
    return rank


def _orientation_table(base, n, which, turns):
    """Move table for twist (base 3, 8 corners) or flip (base 2, 12 edges). The last
    piece follows from the others, so it is not part of the number."""
    weights = base ** np.arange(n - 2, -1, -1)
    digits = (np.arange(base ** (n - 1))[:, None] // weights) % base
    full = np.concatenate([digits, -digits.sum(axis=1, keepdims=True) % base], axis=1)
    return np.stack([((full[:, m[which]] + np.array(m[turns])) % base)[:, :n - 1] @ weights for m in MOVES], axis=1)


SLICE_SETS = list(itertools.combinations(range(12), 4))  # positions of the 4 middle-layer edges
SLICE_INDEX = {s: i for i, s in enumerate(SLICE_SETS)}
SLICE_SOLVED = SLICE_INDEX[(8, 9, 10, 11)]


def _slice_table():
    return np.array([[SLICE_INDEX[tuple(i for i in range(12) if m[2][i] in s)] for m in MOVES]
                     for s in SLICE_SETS])


def _perm_table(items, which):
    """Move table (phase 2 moves only) for the arrangement of the pieces in these positions."""
    perms = np.array(list(itertools.permutations(range(len(items)))))
    return np.stack([_rank_perms(perms[:, [MOVES[m][which][i] - items[0] for i in items]])
                     for m in PHASE2_MOVES], axis=1)


def _distance_table(move_a, move_b, start):
    """Fewest moves from every combination of coordinates a and b to the start one."""
    size_b = len(move_b)
    dist = np.full(len(move_a) * size_b, -1, np.int8)
    frontier = np.array([start])
    dist[frontier] = depth = 0
    while len(frontier):
        depth += 1
        a, b = np.divmod(frontier, size_b)
        found = []
        for m in range(move_a.shape[1]):
            new = move_a[a, m] * size_b + move_b[b, m]
            new = np.unique(new[dist[new] < 0])
            dist[new] = depth
            found.append(new)
        frontier = np.concatenate(found)
    return dist


MOVE_TABLES = ["twist", "flip", "slices", "corners", "ud_edges", "slice_edges"]
DISTANCE_TABLES = ["twist_slice", "flip_slice", "twist_flip", "corner_slice", "edge_slice"]


def build_tables():
    twist = _orientation_table(3, 8, 0, 1)
    flip = _orientation_table(2, 12, 2, 3)
    slices = _slice_table()
    corners = _perm_table(range(8), 0)
    ud_edges = _perm_table(range(8), 2)
    slice_edges = _perm_table(range(8, 12), 2)
    moves = dict(zip(MOVE_TABLES, (twist, flip, slices, corners, ud_edges, slice_edges)))
    return {name: table.astype(np.uint16) for name, table in moves.items()} | {
        "twist_slice": _distance_table(twist, slices, SLICE_SOLVED),
        "flip_slice": _distance_table(flip, slices, SLICE_SOLVED),
        "twist_flip": _distance_table(twist, flip, 0),
        "corner_slice": _distance_table(corners, slice_edges, 0),
        "edge_slice": _distance_table(ud_edges, slice_edges, 0),
    }


def _fingerprint():
    """Changes whenever this file does, so tables saved by different code are never used."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def load_tables():
    """The saved tables, or None if there are none or they are damaged or out of date."""
    try:
        with np.load(TABLES_PATH, allow_pickle=False) as saved:
            if saved["fingerprint"].item() != _fingerprint():
                return None
            return {name: saved[name] for name in MOVE_TABLES + DISTANCE_TABLES}
    except Exception:  # whatever is wrong with the file, the tables can be built again
        return None


def save_tables(arrays):
    # Written under another name first, so another program never reads a half-written file.
    part = TABLES_PATH.with_name(f"{TABLES_PATH.stem}.{os.getpid()}.part")
    try:
        with open(part, "wb") as f:
            np.savez(f, fingerprint=_fingerprint(), **arrays)
        os.replace(part, TABLES_PATH)
    except OSError:  # e.g. read-only folder: works without saving, just starts slower
        part.unlink(missing_ok=True)


class Tables:
    def __init__(self, arrays):
        # Plain lists and bytes are much faster to index than numpy arrays.
        for name in MOVE_TABLES:
            setattr(self, name, arrays[name].tolist())
        for name in DISTANCE_TABLES:
            setattr(self, name, arrays[name].tobytes())


@lru_cache(maxsize=None)
def get_tables():
    """Loaded (or built, the first time ever) when first needed, then kept in memory."""
    arrays = load_tables()
    if arrays is None:
        arrays = build_tables()
        save_tables(arrays)
    return Tables(arrays)


# ---------------------------------------------------------------- search

def _allowed_after(moves):
    """Moves worth trying after one on face f (6 = none yet): never the same face again,
    and opposite faces only in one order, because U D and D U do the same thing."""
    table = []
    for last in range(7):
        ok = [(k, m, m // 3) for k, m in enumerate(moves)
              if last == 6 or (m // 3 != last and m // 3 + 3 != last)]
        table.append(ok)
    return table


AFTER1 = _allowed_after(range(18))
AFTER2 = _allowed_after(PHASE2_MOVES)
IS_PHASE2 = [m in PHASE2_MOVES for m in range(18)]


class _TimeUp(Exception):
    pass


class _Search:
    def __init__(self, state, deadline, max_length):
        self.t = get_tables()
        self.deadline = deadline
        self.max_length = max_length
        self.best = None      # move numbers of the shortest solution so far
        self.variants = []    # (state, how to turn its solution into one for the real cube)
        rotation = SOLVED
        for _ in range(3):    # the same cube seen along 3 axes, and the inverse of each
            back = invert(rotation)
            names = [MOVES.index(multiply(multiply(rotation, m), back)) for m in MOVES]
            rotated = multiply(multiply(back, state), rotation)
            self.variants += [(rotated, names, False), (invert(rotated), names, True)]
            rotation = multiply(rotation, ROTATE_URF)

    def run(self, good_enough):
        starts = []
        for state, *_ in self.variants:
            cp, co, ep, eo = state
            twist = flip = 0
            for c in co[:7]:
                twist = twist * 3 + c
            for e in eo[:11]:
                flip = flip * 2 + e
            starts.append((twist, flip, SLICE_INDEX[tuple(i for i in range(12) if ep[i] >= 8)]))
        try:
            for depth in itertools.count():
                for variant, (twist, flip, slices) in enumerate(starts):
                    if self.best is not None and (depth >= len(self.best) or len(self.best) <= good_enough):
                        return self.best
                    self.variant, self.path = variant, []
                    if self._estimate(twist, flip, slices) <= depth:
                        self._phase1(twist, flip, slices, depth, 6)
        except _TimeUp:
            return self.best

    def _estimate(self, twist, flip, slices):
        t = self.t
        return max(t.twist_slice[twist * 495 + slices], t.flip_slice[flip * 495 + slices],
                   t.twist_flip[twist * 2048 + flip])

    def _phase1(self, twist, flip, slices, left, last):
        if left == 0:
            # A phase 1 ending in a phase 2 move was already tried at a smaller depth.
            if not self.path or not IS_PHASE2[self.path[-1]]:
                self._phase2_start()
            return
        if (self.best is not None and len(self.best) <= self.max_length
                and time.perf_counter() > self.deadline):
            raise _TimeUp
        t = self.t
        left -= 1
        twists, flips, slice_row = t.twist[twist], t.flip[flip], t.slices[slices]
        twist_slice, flip_slice, twist_flip = t.twist_slice, t.flip_slice, t.twist_flip
        for _, m, face in AFTER1[last]:
            tw, sl = twists[m], slice_row[m]
            if twist_slice[tw * 495 + sl] > left:
                continue
            fl = flips[m]
            if flip_slice[fl * 495 + sl] > left or twist_flip[tw * 2048 + fl] > left:
                continue
            self.path.append(m)
            self._phase1(tw, fl, sl, left, face)
            self.path.pop()

    def _phase2_start(self):
        # Only a solution shorter than the best one is interesting.
        limit = MAX_PHASE2 if self.best is None else min(MAX_PHASE2, len(self.best) - 1 - len(self.path))
        cp, _, ep, _ = self.variants[self.variant][0]
        for m in self.path:
            move = MOVES[m]
            cp = [cp[i] for i in move[0]]
            ep = [ep[i] for i in move[2]]
        corners = _rank_perm(cp)
        slices = _rank_perm(ep[8:])
        low = self.t.corner_slice[corners * 24 + slices]
        if low > limit:
            return
        edges = _rank_perm(ep[:8])
        low = max(low, self.t.edge_slice[edges * 24 + slices])
        last = self.path[-1] // 3 if self.path else 6
        for depth in range(low, limit + 1):
            tail = []
            if self._phase2(corners, edges, slices, depth, last, tail):
                self._found(self.path + tail)
                return

    def _phase2(self, corners, edges, slices, left, last, tail):
        if left == 0:
            return corners == edges == slices == 0
        t = self.t
        left -= 1
        corner_row, edge_row, slice_row = t.corners[corners], t.ud_edges[edges], t.slice_edges[slices]
        for k, m, face in AFTER2[last]:
            co, sl = corner_row[k], slice_row[k]
            if t.corner_slice[co * 24 + sl] > left:
                continue
            ed = edge_row[k]
            if t.edge_slice[ed * 24 + sl] > left:
                continue
            tail.append(m)
            if self._phase2(co, ed, sl, left, face, tail):
                return True
            tail.pop()
        return False

    def _found(self, moves):
        _, names, inverted = self.variants[self.variant]
        moves = [names[m] for m in moves]
        if inverted:  # solved the inverse: play it backwards with every turn reversed
            moves = [m - m % 3 + 2 - m % 3 for m in reversed(moves)]
        self.best = moves


def solve_state(state, time_limit=TIME_LIMIT, good_enough=GOOD_ENOUGH, max_length=99):
    """Goes over the time limit if that's needed to get a solution of at most max_length moves."""
    get_tables()  # loading or building the tables doesn't count toward the time limit
    moves = _Search(state, time.perf_counter() + time_limit, max_length).run(good_enough)
    names = [MOVE_NAMES[m] for m in moves]
    if apply_moves(state, names) != SOLVED:
        raise RuntimeError("solver bug: the solution does not solve the cube")
    return names


def solve_faces(faces, time_limit=TIME_LIMIT):
    """Solution for {"U": [9 color names], ...}; see the top of this file."""
    return solve_state(state_from_faces(faces), time_limit)


FACE_NORMALS = {"U": (0, 1, 0), "R": (1, 0, 0), "F": (0, 0, 1),
                "D": (0, -1, 0), "L": (-1, 0, 0), "B": (0, 0, -1)}


def solve_cube(cube, time_limit=TIME_LIMIT):
    """Solution for a cubidoo.cube.model.Cube (it is not changed)."""
    return solve_faces({f: cube.face(n) for f, n in FACE_NORMALS.items()}, time_limit)


def main():
    # Imported here: scrambler.py imports this module, so a top-level import would be circular.
    from cubidoo.cube.model import Cube, parse_scramble
    from cubidoo.cube.scrambler import wca_scramble

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scramble", nargs="*", help="scramble to solve (default: a random one)")
    parser.add_argument("--time", type=float, default=TIME_LIMIT, help="seconds to look for shorter solutions")
    args = parser.parse_args()
    try:
        scramble = " ".join(args.scramble) or wca_scramble()
        moves = parse_scramble(scramble)
    except ValueError as e:
        raise SystemExit(f"Invalid scramble: {e}")

    cube = Cube()
    for move in moves:
        cube.apply(move)
    print("Scramble:", scramble)
    get_tables()
    start = time.perf_counter()
    solution = solve_cube(cube, args.time)
    print("Solution:", " ".join(solution) or "(already solved)")
    print(f"{len(solution)} moves, found in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    from cubidoo.cube import solver  # the same module scrambler.py uses, so the tables are built only once
    solver.main()
