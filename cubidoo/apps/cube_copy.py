"""Cube copier: reads a scrambled cube with the camera, solves it, then follows you solving it.

  python -m cubidoo.apps.cube_copy     (or start it from main.py)

1. Scan. The virtual cube starts gray, and every face fades in to its colors as the camera reads
   it. Hold the cube with a corner toward the camera (three faces in view), then turn it to show
   the opposite corner. A face is placed on the cube by the faces next to it, and followed while
   the cube moves. The cube is worked out piece by piece, not sticker by sticker: the 8 corners
   and 12 edges (each with all its stickers together) that fit everything the camera saw best,
   taking for granted that the cube can be solved (every piece there once, corner twists and
   edge flips adding up, no two pieces swapped). So a sticker that was hard to read gets its color
   from its piece, and a piece seen only partly is worked out from the pieces that are left.
   Once five faces are read, the sixth follows from them.
2. Decide. When the copy has stayed the same for a moment (or you press Enter), it is decided:
   from then on it no longer changes. You get the scramble that makes it and its solution.
3. Follow. Solve the cube in front of the camera. Each move is named by its face's color too
   ("R - red face clockwise"), so it doesn't matter how you hold the cube. The app checks every
   turn: it moves on when you do the next move, tells you how to undo a wrong turn, works out a
   new solution if you get further off, and reads the cube again if it lost track of it.

  Enter  decide now     r  start over (scan a new cube)     v  open the cube in the virtual cube
  m  mirror the camera picture (the virtual cube is never mirrored: a mirrored cube isn't a real one)
  - / +  camera darker / brighter (remembered for next time; also in the home window)
  drag the virtual cube with the mouse to look at its other sides     q/Esc  quit
"""
import argparse
import math
import subprocess
import sys
import time
from collections import deque
import heapq
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from cubidoo.apps.virtual_cube import render
from cubidoo.cube.model import FACE_COLORS, FACE_UP, Cube, axis_rotation, orthonormalize
from cubidoo.cube.stickers import PERMS, SOLVED, from_faces, to_faces
from cubidoo.cube.solver import CORNER_STICKERS, CORNERS, EDGE_STICKERS, EDGES, FACE_NORMALS, parity, solve_faces
from cubidoo.paths import ROOT
from cubidoo.vision.camera import CAMERA_HELP, make_color_detector, make_detector, open_camera
from cubidoo.vision.color_detector import COLOR_NAMES
from cubidoo.vision.cube_reader import SIDES, read_cube
from cubidoo.vision.display import DISPLAY_BGR, draw_detection, draw_slot_numbers
from cubidoo.vision.face_tracker import FaceTracker

HISTORY = 20         # latest readings of each face that count
KNOWN_READINGS = 4   # a face is read (shown in full color) after this many readings
FACES_NEEDED = 5     # once this many faces are read, the last one follows from them
PROB_FLOOR = 0.02    # one bad reading can't rule a color out: a reading counts like a vote, not a veto
LONE_MARGIN = 3      # a face seen on its own: its best way up must fit this many more stickers than any other
FOLLOW_FRAMES = 8    # a face placed this few frames ago keeps its place while the camera follows it...
FOLLOW_SHAPE = 0.5   # ...if its stickers moved at most this much (in sticker steps) around its center
FOLLOW = 0.25        # how fast the virtual cube turns to the real cube's pose (share per frame)
MANUAL_SECONDS = 3   # after turning the virtual cube with the mouse, it stays put this long
SOLVE_SECONDS = 0.3  # time to look for a short solution (longer hardly finds shorter ones)
MAX_ASSIGNMENTS = 300  # most piece assignments tried per solve (normally a handful is enough)
DECIDE_SECONDS = 1.5   # the copy must stay the same this long to be decided
FOLLOW_SURE = 15.0     # a turn counts once the camera favors the turned cube by this much (log probability)...
FOLLOW_KEEP = 0.6      # ...collected over frames, keeping this share from one frame to the next
FOLLOW_AHEAD = 3       # solution moves ahead that are checked too, for turns made between two frames
FACE_VOTE = 10.0       # most one face in view adds to that per frame
MISFIT_FRAMES = 30     # if the cube it follows disagrees with the camera for this many frames with faces,
MISFIT = 2.5           # ...by this many stickers per face on average, with no turn noticed: it lost track
GRAY = np.array((115, 115, 115), float)

LETTER_COLOR = {letter: FACE_COLORS[n] for letter, n in FACE_NORMALS.items()}
COLOR_FACE = {color: letter for letter, color in LETTER_COLOR.items()}  # center color -> face letter
ROTATIONS = [np.rot90(np.arange(9).reshape(3, 3), k).ravel() for k in range(4)]
START_VIEW = axis_rotation(0, math.radians(25)) @ axis_rotation(1, math.radians(-35))


def _face_layout():
    """For every face letter: the faces at its top, right, bottom and left side (with the face
    the way up Cube.face shows it), and the cubie position of each of its 9 stickers."""
    letter_of = {n: letter for letter, n in FACE_NORMALS.items()}
    neighbors, spots = {}, {}
    for letter, normal in FACE_NORMALS.items():
        n, up = np.array(normal), np.array(FACE_UP[normal])
        right = np.cross(up, n)
        neighbors[letter] = [letter_of[tuple(int(v) for v in d)] for d in (up, right, -up, -right)]
        spots[letter] = [tuple(int(v) for v in n + up * (1 - k // 3) + right * (k % 3 - 1)) for k in range(9)]
    return neighbors, spots


NEIGHBORS, SPOTS = _face_layout()


def _pieces(names, places):
    """Where the stickers of each piece position are, [(face letter, index)] per position, and the
    color of each sticker for every piece and twist: array (piece, twist, sticker) of color
    indices. Same convention as the solver: piece `i` with twist `t` in a position shows on its
    sticker j the color of face name[i][(j - t) % n]."""
    places = [[(s[0], int(s[1]) - 1) for s in place.split()] for place in places]
    n = len(names[0])
    colors = np.array([[[COLOR_NAMES.index(LETTER_COLOR[name[(j - t) % n]]) for j in range(n)]
                        for t in range(n)] for name in names])
    return places, colors


CORNER_PLACES, CORNER_COLORS = _pieces(CORNERS, CORNER_STICKERS)
EDGE_PLACES, EDGE_COLORS = _pieces(EDGES, EDGE_STICKERS)


def turned(seen_side, side):
    """Index order that turns a face so that its side `seen_side` becomes side `side`."""
    return next(order for order in ROTATIONS if order[SIDES[side][1]] == SIDES[seen_side][1])


# ---------------------------------------------------------------- the most likely cube

def ranked_assignments(cost):
    """Every way to give each position its own piece, cheapest first (Murty's method on top of
    scipy's linear_sum_assignment): yields (total cost, piece per position). cost: (position, piece)."""
    def solve(forced, banned):
        c = cost.copy()
        for row, col in banned:
            c[row, col] = np.inf
        for row, col in forced:
            keep = c[row, col]
            c[row, :], c[:, col] = np.inf, np.inf
            c[row, col] = keep
        try:
            rows, cols = linear_sum_assignment(c)
        except ValueError:  # no assignment left that keeps to these rules
            return None
        return c[rows, cols].sum(), cols

    first = solve((), ())
    heap, count = [(first[0], 0, first[1], (), ())], 1
    while heap:
        total, _, pieces, forced, banned = heapq.heappop(heap)
        yield total, pieces
        # Split the remaining assignments into groups that each differ from this one in a new way.
        free = [row for row in range(len(cost)) if row not in dict(forced)]
        for k, row in enumerate(free):
            sub_forced = forced + tuple((r, pieces[r]) for r in free[:k])
            sub_banned = banned + ((row, pieces[row]),)
            found = solve(sub_forced, sub_banned)
            if found is not None:
                heapq.heappush(heap, (found[0], count, found[1], sub_forced, sub_banned))
                count += 1


def best_twists(cost):
    """Twist per position so that the twists add up to 0 (mod the number of twists), as cheap as
    possible. cost: (position, twist). Returns (extra cost over the cheapest twists, twists)."""
    n, m = cost.shape
    extra = cost - cost.min(axis=1, keepdims=True)
    total = np.full(m, np.inf)  # twist sum so far -> cheapest extra cost
    total[0] = 0.0
    back = np.zeros((n, m), int)
    for p in range(n):
        options = total[None, :] + extra[p][:, None]  # (twist here, sum before)
        sums = (np.arange(m)[:, None] + np.arange(m)[None, :]) % m
        new = np.full(m, np.inf)
        for t in range(m):
            for before in range(m):
                if options[t, before] < new[sums[t, before]]:
                    new[sums[t, before]] = options[t, before]
                    back[p, sums[t, before]] = t
        total = new
    twists, s = [], 0
    for p in reversed(range(n)):
        twists.append(int(back[p, s]))
        s = (s - twists[-1]) % m
    return float(total[0]), twists[::-1]


def best_arrangements(cost):
    """Puts one piece in every position, each piece once, with twists that add up to 0 (mod the
    number of twists). cost: array (position, piece, twist). Returns the cheapest arrangement for
    each permutation parity: {parity: (total cost, piece per position, twist per position)}.
    Goes through the assignments with each piece at its best twist, cheapest first, and fixes the
    twists of each; stops when no assignment left can be cheaper than the best found."""
    n = len(cost)
    best = {0: (np.inf, None, None), 1: (np.inf, None, None)}
    for tried, (bound, pieces) in enumerate(ranked_assignments(cost.min(axis=2))):
        if bound >= max(best[0][0], best[1][0]) or tried >= MAX_ASSIGNMENTS:
            break
        q = parity(pieces)
        if bound >= best[q][0]:
            continue
        extra, twists = best_twists(cost[np.arange(n), pieces])
        if bound + extra < best[q][0]:
            best[q] = (float(bound + extra), [int(i) for i in pieces], twists)
    return best


def piece_costs(evidence, places, colors):
    """cost (position, piece, twist): minus how well that piece, twisted that way, fits the
    readings of the position's stickers. evidence: {face letter: (9, colors) summed log probabilities}."""
    seen = np.array([[evidence[letter][k] for letter, k in place] for place in places])  # (position, sticker, color)
    cost = np.zeros((len(places), len(colors), colors.shape[1]))
    for j in range(colors.shape[2]):
        cost -= seen[:, j, :][:, colors[:, :, j]]
    return cost


def most_likely_cube(evidence):
    """The solvable cube that fits the evidence best: {face letter: 9 colors, as Cube.face shows them}."""
    corners = best_arrangements(piece_costs(evidence, CORNER_PLACES, CORNER_COLORS))
    edges = best_arrangements(piece_costs(evidence, EDGE_PLACES, EDGE_COLORS))
    parity = min((0, 1), key=lambda q: corners[q][0] + edges[q][0])  # corners and edges: same parity
    faces = {letter: [None] * 4 + [color] + [None] * 4 for letter, color in LETTER_COLOR.items()}
    for (_, pieces, twists), places, colors in ((corners[parity], CORNER_PLACES, CORNER_COLORS),
                                                (edges[parity], EDGE_PLACES, EDGE_COLORS)):
        for place, i, t in zip(places, pieces, twists):
            for (letter, k), c in zip(place, colors[i, t]):
                faces[letter][k] = COLOR_NAMES[c]
    return faces


# ---------------------------------------------------------------- collecting what the camera sees

def orient(face):
    """Which face of the cube this is, by its center, and which way up, by the faces next to it
    in view: (face letter, index order that turns it the way Cube.face shows it). The order is
    None for a face seen without neighbors. None if the centers don't fit together (misread)."""
    letter = COLOR_FACE.get(face.colors[4])
    if letter is None:
        return None
    orders = set()
    for side, other in face.joined:
        other_letter = COLOR_FACE.get(other.colors[4])
        if other_letter not in NEIGHBORS[letter]:
            return None  # these centers can't be next to each other: something was misread
        orders.add(tuple(turned(side, NEIGHBORS[letter].index(other_letter))))
    if len(orders) > 1:
        return None
    return letter, np.array(orders.pop()) if orders else None


class CubeCopy:
    """Collects readings of all six faces, frame after frame, and works out the cube from them."""

    def __init__(self):
        # Per face letter: latest readings, each (9, colors) log probabilities, in Cube.face order.
        self.readings = {letter: deque(maxlen=HISTORY) for letter in FACE_NORMALS}
        self._cube = None  # the most likely cube, worked out again after new readings (a few ms)
        self.frame = 0
        self.last = {}  # face letter -> (frame, sticker points in Cube.face order) where it was last placed

    def strength(self, letter):
        """How far a face is read, 0..1 (1: read)."""
        return min(1.0, len(self.readings[letter]) / KNOWN_READINGS)

    def faces_read(self):
        return [letter for letter in FACE_NORMALS if self.strength(letter) >= 1]

    def complete(self):
        return len(self.faces_read()) >= FACES_NEEDED

    def cube(self):
        """The most likely cube from all readings so far (stickers of faces not seen yet are a guess)."""
        if self._cube is None:
            evidence = {letter: sum(r) if r else np.zeros((9, len(COLOR_NAMES)))
                        for letter, r in self.readings.items()}
            self._cube = most_likely_cube(evidence)
        return self._cube

    def reading(self):
        """The copied cube {face letter: 9 colors} once enough faces are read, else None."""
        return self.cube() if self.complete() else None

    def sticker(self, letter, k):
        """(color or None, how far read 0..1, guessed) for showing sticker k of a face. Faces fade
        in as they are read; once the cube is complete, a face never read is shown as guessed."""
        s = self.strength(letter)
        if s == 0 and not self.complete():
            return None, 0.0, False
        guessed = s < 1 and self.complete()
        return self.cube()[letter][k], 1.0 if guessed else s, guessed

    def place(self, face):
        """Which face of the cube this is and which way up: (face letter, index order that turns
        the face the way Cube.face shows it), or None if that isn't clear."""
        where = orient(face)
        if where is None:
            return None
        letter, order = where
        if order is not None:
            return letter, order
        return self.follow(face, letter) or self.place_alone(face, letter)

    def follow(self, face, letter):
        """A face placed a moment ago, now without its neighbors in view (e.g. they turned too far
        away): the way up that keeps its stickers where they were, if the face hardly turned."""
        if letter not in self.last or self.frame - self.last[letter][0] > FOLLOW_FRAMES:
            return None
        before = self.last[letter][1] - self.last[letter][1][4]
        moves = [(np.linalg.norm(face.points[order] - face.points[order][4] - before, axis=1).mean(), i)
                 for i, order in enumerate(ROTATIONS)]
        shift, i = min(moves)
        return (letter, ROTATIONS[i]) if shift < FOLLOW_SHAPE * face.spacing else None

    def place_alone(self, face, letter):
        """A face seen on its own: the way up that fits the face as read before, if it is clear."""
        if self.strength(letter) < 1:
            return None
        known = self.cube()[letter]
        fits = {}  # different ways up can give the same colors (e.g. a solved face): count those once
        for order in ROTATIONS:
            colors = tuple(face.colors[i] for i in order)
            fits[colors] = (sum(colors[k] == known[k] for k in range(9) if k != 4), order)
        ranked = sorted(fits.values(), key=lambda f: -f[0])
        if ranked[0][0] < 7 or len(ranked) > 1 and ranked[0][0] - ranked[1][0] < LONE_MARGIN:
            return None  # doesn't fit what was read before (allowing one misread), or fits several ways
        return letter, ranked[0][1]

    def see(self, faces):
        """Adds the faces of one frame (after cube_reader.read_cube). Returns the faces it could
        place, as (letter, order, face)."""
        self.frame += 1
        placed = []
        for face in faces:
            where = self.place(face) if face.probs is not None else None
            if where is None:
                continue
            letter, order = where
            self.readings[letter].append(np.log(np.maximum(face.probs[order], PROB_FLOOR)))
            self.last[letter] = (self.frame, face.points[order])
            placed.append((letter, order, face))
        if placed:
            self._cube = None
        return placed


def undo(moves):
    """The moves that undo these moves: an inverted solution is a scramble that makes the cube."""
    return [m if m.endswith("2") else m[:-1] if m.endswith("'") else m + "'" for m in reversed(moves)]


def camera_view(placed):
    """World -> view rotation that shows the virtual cube the way the camera sees the real one,
    from the faces placed in this frame (letter, order, face). Fits a camera without
    perspective, which is close enough to look the same."""
    world, image = [], []
    for letter, order, face in placed:
        for k in range(9):
            world.append(np.array(SPOTS[letter][k]) + 0.5 * np.array(FACE_NORMALS[letter]))
            image.append(face.points[order[k]])
    world, image = np.array(world, float), np.array(image, float)
    A, *_ = np.linalg.lstsq(world - world.mean(0), image - image.mean(0), rcond=None)
    rows = np.array([A[:, 0], -A[:, 1]])  # picture y points down, view y up
    u, _, vt = np.linalg.svd(rows, full_matrices=False)
    right, up = u @ vt
    return np.array([right, up, np.cross(right, up)])


def sticker_bgr(color, strength):
    return GRAY if color is None else GRAY * (1 - strength) + np.array(DISPLAY_BGR[color]) * strength


def warm_up():
    from cubidoo.cube.solver import get_tables
    get_tables()


def solve(faces):
    return solve_faces(faces, SOLVE_SECONDS)


class BackgroundSolver:
    """Solves the copy in another process (so the camera never stalls), one solve at a time.
    While the cube is in view, the copy can still change a little; then only the newest copy is
    solved next. Solving every change in turn would make you wait for all of them."""

    def __init__(self, executor):
        self.executor = executor
        self.faces = None     # the copy to solve
        self.solution = None  # its solution, once found
        self.job = None       # (future, the copy it solves) while solving
        self.failed = None    # a copy that couldn't be solved: not tried again

    @property
    def busy(self):
        return self.job is not None

    def update(self, faces):
        """Call every frame with the current copy (None while it isn't complete). Returns the
        solution of this copy, or None while it is still being solved."""
        if faces != self.faces:
            self.faces, self.solution = faces, None
        if self.job and self.job[0].done():
            future, solved = self.job
            self.job = None
            try:
                moves = future.result()
            except Exception as e:  # noqa: BLE001 - show any solver problem instead of crashing
                print(f"Could not solve the copy: {e}")
                self.failed, moves = solved, None
            if solved == self.faces:
                self.solution = moves  # else it is the solution of an older copy: solve the new one
        if self.faces and self.solution is None and self.job is None and self.faces != self.failed:
            self.job = (self.executor.submit(solve, self.faces), self.faces)
        return self.solution


# ---------------------------------------------------------------- following the solve

QUARTER_TURNS = [face + turn for face in "URFDLB" for turn in ("", "'")]
COLOR_INDEX = {color: i for i, color in enumerate(COLOR_NAMES)}
FACE_START = {letter: 9 * i for i, letter in enumerate(FACE_NORMALS)}  # where a face starts in the 54 stickers
SOLVED_STATE = np.array([COLOR_INDEX[c] for c in SOLVED])


def to_state(faces):
    """{face letter: 9 colors} -> 54 color indices (the state the follower works with)."""
    return np.array([COLOR_INDEX[c] for c in from_faces(faces)])


def state_faces(state):
    """54 color indices -> {face letter: 9 colors}."""
    return to_faces(np.array(COLOR_NAMES)[state])


def inverse(move):
    return move if move.endswith("2") else move[:-1] if move.endswith("'") else move + "'"


def move_words(move):
    """'R' -> 'red face clockwise': which face to turn by its color, so it doesn't matter how the
    cube is held. Clockwise as seen when looking straight at that face."""
    turn = "half turn" if move.endswith("2") else "counterclockwise" if move.endswith("'") else "clockwise"
    return f"{LETTER_COLOR[move[0]]} face {turn}"


def fit(state, seen):
    """How well a cube state fits each face in view in one frame: summed log probabilities of its
    colors. seen: [(where the face starts, possible index orders, (9, colors) log probabilities)]."""
    return np.array([max(log_probs[order, state[start:start + 9]].sum() for order in orders)
                     for start, orders, log_probs in seen])


class SolveFollower:
    """Follows the real cube while it is solved in front of the camera, move by move.

    It knows the cube at every step of the solution. Every frame it checks which state close to
    the one it believes the cube is in fits the camera best: the same, one step further (or a few:
    fast hands), or a quarter turn of any face (a wrong turn). It only believes that a turn was
    made once the camera favored the new state clearly, over a couple of frames, so a frame in
    the middle of a turn or a misread doesn't count. Turning the whole cube changes nothing: the
    state goes by the center colors."""

    def __init__(self, start, moves):
        self.state = np.asarray(start)  # the real cube, as far as the camera can tell
        self.misfit = deque(maxlen=MISFIT_FRAMES)  # stickers per face that disagree with the camera
        self.new_path(moves)

    def new_path(self, moves):
        """Follow these moves from the current state."""
        self.moves = list(moves)
        self.steps = [self.state]  # the cube after each move
        for move in self.moves:
            self.steps.append(self.steps[-1][PERMS[move]])
        # A half turn is two quarter turns, either way round: the cube in between is fine too.
        self.halfway = [{self.steps[j][PERMS[m[0]]].tobytes(), self.steps[j][PERMS[m[0] + "'"]].tobytes()}
                        if m.endswith("2") else set() for j, m in enumerate(self.moves)]
        self.done = 0          # moves of the solution done
        self.half = False      # halfway through a half turn
        self.on_path = self.state
        self.wrong = None      # a quarter turn that left the solution: to be undone
        self.lost = False      # off the solution by more than one turn: needs a new solution
        self.evidence = {}

    @property
    def lost_track(self):
        """The camera keeps seeing a different cube (e.g. several turns made out of view)."""
        return len(self.misfit) == self.misfit.maxlen and float(np.mean(self.misfit)) >= MISFIT

    @property
    def solved(self):
        return bool((self.state == SOLVED_STATE).all())

    @property
    def next_move(self):
        if self.wrong:
            return inverse(self.wrong)
        return None if self.lost or self.done >= len(self.moves) else self.moves[self.done]

    def candidates(self):
        """States the cube could be in now: as it was, any quarter turn away, and the solution's
        states around the step it is at (also after a wrong turn: maybe it was misjudged).
        {key: (state, about how many turns away)}."""
        found = {self.state.tobytes(): (self.state, 0)}
        for turn in QUARTER_TURNS:
            state = self.state[PERMS[turn]]
            found.setdefault(state.tobytes(), (state, 1))
        off = 2 if self.lost else 1 if self.wrong else 0  # turns away from the solution's states
        for j in range(max(0, self.done - 1), min(len(self.steps), self.done + FOLLOW_AHEAD + 1)):
            found.setdefault(self.steps[j].tobytes(), (self.steps[j], max(1, abs(j - self.done) + off)))
        return found

    def see(self, faces):
        """Adds one frame (after cube_reader.read_cube). Returns True if a turn was noticed."""
        seen = []
        for face in faces:
            where = orient(face) if face.probs is not None else None
            if where is not None:
                letter, order = where
                orders = ROTATIONS if order is None else [order]  # alone: any way up may fit
                seen.append((FACE_START[letter], orders, np.log(np.maximum(face.probs, PROB_FLOOR))))
        if not seen:
            return False
        candidates = self.candidates()
        now = fit(self.state, seen)
        # Each face in view adds at most FACE_VOTE per frame: a single face read the wrong way up
        # (it happens) can't make it believe a turn on its own; two faces or two frames can.
        self.evidence = {key: FOLLOW_KEEP * self.evidence.get(key, 0.0)
                         + np.clip(fit(state, seen) - now, -FACE_VOTE, FACE_VOTE).sum()
                         for key, (state, away) in candidates.items() if away}
        # The state that fits best wins, once it fits well enough for how far away it is: several
        # turns between two frames are less likely than one, so they need more. (Taking the first
        # state that is sure enough would pick half of two quick turns, which fits a bit too.)
        best = max(self.evidence, key=self.evidence.get, default=None)
        if best is None or self.evidence[best] < FOLLOW_SURE * candidates[best][1]:
            self.misfit.append(np.mean([min((log_probs[order].argmax(axis=1) != self.state[start:start + 9]).sum()
                                             for order in orders) for start, orders, log_probs in seen]))
            return False
        self.turned_to(candidates[best][0])
        return True

    def turned_to(self, state):
        self.state, self.evidence = state, {}
        key = state.tobytes()
        on = [j for j, step in enumerate(self.steps) if step.tobytes() == key]
        half = [j for j, states in enumerate(self.halfway) if key in states]
        if on or half:  # on the way (or back on it, after undoing a wrong turn)
            self.done = min(on, key=lambda j: abs(j - self.done)) if on else half[0]
            self.half, self.wrong, self.lost, self.on_path = not on, None, False, state
            self.misfit.clear()  # it is keeping up
            return
        turn = next((t for t in QUARTER_TURNS if self.on_path[PERMS[t]].tobytes() == key), None)
        if turn and not self.lost:
            self.wrong = turn  # one wrong turn: undo it
        else:
            self.wrong, self.lost = None, True  # more than that: a new solution from here


# ---------------------------------------------------------------- screen

WIDTH, HEIGHT = 1280, 720
CAMERA_BOX = (16, 64, 640, 480)   # x, y, width, height
CUBE_BOX = (700, 20, 470, 470)
NET_POS, CELL, GAP = (700, 510), 15, 5
NET = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
BG, WHITE, GRAY_TEXT, GREEN, RED = (36, 32, 28), (240, 240, 240), (165, 160, 150), (110, 220, 110), (90, 90, 255)
GUESSED_TEXT, NEXT_MOVE = (120, 200, 255), (60, 220, 255)


def put_text(img, text, org, color=WHITE, scale=0.6, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def wrap(text, length=58):
    lines = [""]
    for word in text.split():
        if len(lines[-1]) + len(word) > length:
            lines.append("")
        lines[-1] += word + " "
    return lines


class Session:
    """The copier's steps: scan the cube, decide what it is, solve it, then follow the solving."""

    def __init__(self, executor, clock=time.perf_counter):
        self.clock = clock
        self.copier = CubeCopy()
        self.solver = BackgroundSolver(executor)    # the solution of the decided cube
        self.resolver = BackgroundSolver(executor)  # a new solution after losing the way
        self.decided = None   # the cube, once decided: {face letter: 9 colors}
        self.scramble = None  # a scramble that makes it (its solution backwards)
        self.follower = None  # follows the solving, once there is a solution
        self.copy, self.copy_since = None, 0.0  # the copy while scanning, and since when it is the same
        self.rescanning = False  # reading the cube again after losing track of it

    def hold_still(self):
        """0..1 while the complete copy stays the same before it is decided."""
        if self.copy is None or self.decided is not None:
            return 0.0
        return min(1.0, (self.clock() - self.copy_since) / DECIDE_SECONDS)

    def see(self, faces, decide_now=False):
        """One frame (after cube_reader.read_cube). Returns the faces whose place on the cube is
        known, as (letter, order, face), to turn the virtual cube like the real one."""
        if self.decided is None:
            placed = self.copier.see(faces)
            copy = self.copier.reading()
            if copy != self.copy:
                self.copy, self.copy_since = copy, self.clock()
            if copy and (decide_now or self.hold_still() >= 1):
                self.decided = copy  # from now on the copy no longer changes
            return placed
        if self.follower is None:
            moves = self.solver.update(self.decided)
            if moves is not None:
                self.scramble = undo(moves)
                self.follower = SolveFollower(to_state(self.decided), moves)
        else:
            self.follower.see(faces)
            if self.follower.lost_track:  # read the cube again, then solve it from there
                self.copier, self.decided, self.scramble, self.follower = CubeCopy(), None, None, None
                self.copy, self.rescanning = None, True
                self.resolver.update(None)
            elif self.follower.lost:
                moves = self.resolver.update(state_faces(self.follower.state))
                if moves is not None:
                    self.follower.new_path(moves)
            else:
                self.resolver.update(None)
        return [(where[0], where[1], face) for face in faces
                for where in [orient(face)] if where is not None and where[1] is not None]

    def sticker(self, letter, k):
        """(color, how far read 0..1, guessed) of sticker k of a face, for drawing."""
        if self.follower is not None:
            return COLOR_NAMES[self.follower.state[FACE_START[letter] + k]], 1.0, False
        if self.decided is not None:
            return self.decided[letter][k], 1.0, False
        return self.copier.sticker(letter, k)


def status_lines(session):
    """(text, color) lines that tell the user what to do, before the solving starts."""
    copier = session.copier
    read = copier.faces_read()
    if session.decided is not None:
        return [("Decided! Working out the solution...", GREEN)]
    if session.rescanning and not copier.complete():
        return [("Lost track of your cube - show it again", GUESSED_TEXT),
                ("Several turns out of view? Show one corner, then the opposite one.", GRAY_TEXT)]
    if not copier.complete():
        if not any(copier.readings.values()):
            return [("Show the cube to the camera", WHITE),
                    ("Hold it with a corner toward the camera, so three faces are in view.", GRAY_TEXT)]
        todo = [LETTER_COLOR[letter] for letter in FACE_NORMALS if letter not in read]
        return [(f"Reading: {len(read)} of 6 faces", WHITE),
                (f"Still to see: {', '.join(todo)}", GRAY_TEXT),
                ("Turn the cube to show the opposite corner.", GRAY_TEXT)]
    lines = [(f"Copied - hold still to decide ({int(session.hold_still() * 100)}%)", GREEN),
             ("Enter: decide now", GRAY_TEXT)]
    guessed = [LETTER_COLOR[letter] for letter in FACE_NORMALS if letter not in read]
    if guessed:
        lines.append((f"The {guessed[0]} face was worked out from the others - show it to be sure.", GUESSED_TEXT))
    return lines


def follow_headline(session):
    """(text, color) of what to do next while solving."""
    follower = session.follower
    if follower.solved:
        return "SOLVED!", GREEN
    if follower.lost:
        return "Lost the way - working out a new solution from here...", GUESSED_TEXT
    if follower.wrong:
        undo_turn = inverse(follower.wrong)
        return f"Wrong turn ({follower.wrong}). Undo it: {undo_turn} - {move_words(undo_turn)}", RED
    move = follower.next_move
    rest = " (second quarter)" if follower.half else ""
    return f"Next: {move}{rest} - {move_words(move)}", WHITE


def draw_moves(img, moves, done, org, width):
    """The solution, moves done in gray, the next one highlighted. Returns the y below it."""
    x0, y = org
    x = x0
    for i, move in enumerate(moves):
        color = GRAY_TEXT if i < done else NEXT_MOVE if i == done else WHITE
        size = cv2.getTextSize(move + " ", cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
        if x + size > x0 + width:
            x, y = x0, y + 28
        put_text(img, move, (x, y), color, 0.7, 2 if i == done else 1)
        x += size
    return y + 30


def draw_following(img, session):
    follower = session.follower
    text, color = follow_headline(session)
    lines = wrap(text, 52)[:2]
    for i, line in enumerate(lines):
        put_text(img, line, (16, 580 + 28 * i), color, 0.7, 2)
    y = 580 + 28 * len(lines) + 4
    if follower.moves and not follower.lost:
        y = draw_moves(img, follower.moves, -1 if follower.wrong else follower.done, (16, y), 640)
        put_text(img, f"Move {min(follower.done + 1, len(follower.moves))} of {len(follower.moves)}",
                 (16, y), GRAY_TEXT, 0.5)


def draw_net(img, session):
    for letter, (col, row) in NET.items():
        x0, y0 = NET_POS[0] + col * (3 * CELL + GAP), NET_POS[1] + row * (3 * CELL + GAP)
        for k in range(9):
            color, strength, guessed = session.sticker(letter, k)
            x, y = x0 + k % 3 * CELL, y0 + k // 3 * CELL
            cv2.rectangle(img, (x, y), (x + CELL, y + CELL), tuple(int(v) for v in sticker_bgr(color, strength)), -1)
            cv2.rectangle(img, (x, y), (x + CELL, y + CELL), (16, 16, 16), 1)
            if guessed:
                cv2.circle(img, (x + CELL // 2, y + CELL // 2), 2, (16, 16, 16), -1)


def draw_side(img, session):
    """Next to the net: how far each face is read, or the scramble of the decided cube."""
    x, y = NET_POS[0] + 4 * (3 * CELL + GAP) + 24, NET_POS[1] + 12
    if session.scramble is not None:
        put_text(img, "Your cube is this scramble:", (x, y), GRAY_TEXT, 0.5)
        put_text(img, "(white on top, green in front)", (x, y + 20), GRAY_TEXT, 0.45)
        for i, line in enumerate(wrap(" ".join(session.scramble), 34)):
            put_text(img, line, (x, y + 48 + 22 * i), WHITE, 0.55)
        return
    copier = session.copier
    complete = copier.complete()
    for i, letter in enumerate(FACE_NORMALS):
        s = 1.0 if session.decided is not None else copier.strength(letter)
        state = "read" if s >= 1 else "guessed" if complete else f"{int(s * 100)}%"
        color = GREEN if s >= 1 else GUESSED_TEXT if complete else GRAY_TEXT
        put_text(img, f"{LETTER_COLOR[letter]:<7} {state}", (x + i // 3 * 160, y + i % 3 * 26), color, 0.55)


def display_cube(session):
    """A cube to draw: gray stickers, fading in to the colors read (or the cube being solved)."""
    cube = Cube()
    at = {tuple(int(v) for v in c.pos): c for c in cube.cubies}
    for c in cube.cubies:
        c.stickers = {}
    for letter, normal in FACE_NORMALS.items():
        for k in range(9):
            color, strength, _ = session.sticker(letter, k)
            at[SPOTS[letter][k]].stickers[normal] = tuple(sticker_bgr(color, strength))
    return cube


def draw_screen(preview, session, view, camera_label=""):
    img = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    title = "Cube copier - follow the solution" if session.follower else "Cube copier"
    put_text(img, title, (16, 44), WHITE, 0.95, 2)

    x, y, w, h = CAMERA_BOX
    cv2.rectangle(img, (x, y), (x + w, y + h), (20, 18, 16), -1)
    k = min(w / preview.shape[1], h / preview.shape[0])
    small = cv2.resize(preview, (int(preview.shape[1] * k), int(preview.shape[0] * k)))
    ox, oy = x + (w - small.shape[1]) // 2, y + (h - small.shape[0]) // 2
    img[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small

    # Never mirrored, also when the camera picture is: in a mirror image every corner's colors go
    # around it the wrong way, so it would show pieces no real cube has.
    x, y, w, h = CUBE_BOX
    img[y:y + h, x:x + w] = cv2.resize(render(display_cube(session), view), (w, h), interpolation=cv2.INTER_AREA)
    draw_net(img, session)
    draw_side(img, session)

    if session.follower:
        draw_following(img, session)
        keys = "r: scan a new cube   v: open in virtual cube   m: mirror   -/+: darker/brighter   q: quit"
    else:
        for i, (line, color) in enumerate(status_lines(session)):
            put_text(img, line, (16, 580 + 27 * i), color, 0.75 if i == 0 else 0.55, 2 if i == 0 else 1)
        keys = "Enter: decide now   r: start over   m: mirror   -/+: darker/brighter   q: quit"
    put_text(img, keys, (16, HEIGHT - 12), GRAY_TEXT, 0.5)
    put_text(img, camera_label, (CUBE_BOX[0], HEIGHT - 12), GRAY_TEXT, 0.5)
    return img


# ---------------------------------------------------------------- app

WINDOW = "Cube copier"


def run(cap, detect, color_detector):
    tracker = FaceTracker()
    executor = ProcessPoolExecutor(max_workers=1)
    executor.submit(warm_up)  # the solver tables load while the cube is being read
    session = Session(executor)
    # The picture starts unmirrored, so it matches the virtual cube (which is never mirrored).
    view, mirror = START_VIEW, False
    state = {"drag": None, "manual_until": 0.0}
    decide_now = False

    def on_mouse(event, mx, my, flags, _):
        nonlocal view
        x, y, w, h = CUBE_BOX
        if event == cv2.EVENT_LBUTTONDOWN and x <= mx < x + w and y <= my < y + h:
            state["drag"] = (mx, my)
        elif event == cv2.EVENT_LBUTTONUP:
            state["drag"] = None
        elif event == cv2.EVENT_MOUSEMOVE and state["drag"] and flags & cv2.EVENT_FLAG_LBUTTON:
            dx, dy = mx - state["drag"][0], my - state["drag"][1]
            view = orthonormalize(axis_rotation(1, dx * 0.01) @ axis_rotation(0, dy * 0.01) @ view)
            state["drag"] = (mx, my)
            state["manual_until"] = time.perf_counter() + MANUAL_SECONDS

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from camera.")
                break
            faces, candidates = detect(frame, color_detector)
            read_cube(faces)
            tracks = tracker.update(faces)
            placed = session.see(faces, decide_now)
            decide_now = False
            if placed and time.perf_counter() > state["manual_until"]:
                view = orthonormalize(view + FOLLOW * (camera_view(placed) - view))

            preview = frame.copy()
            draw_detection(preview, tracks, candidates)
            if mirror:
                preview = cv2.flip(preview, 1)
            draw_slot_numbers(preview, tracks, mirror)
            cv2.imshow(WINDOW, draw_screen(preview, session, view, cap.label()))

            key = cv2.waitKey(1)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the X button
            enter = key in (13, 10)
            key = chr(key & 0xFF).lower() if key != -1 else ""
            if key in ("q", "\x1b"):
                break
            if enter:
                decide_now = True
            elif key == "m":
                mirror = not mirror
            elif cap.key(key):
                pass  # camera brightness
            elif key == "r":
                session = Session(executor)
            elif key == "v" and session.scramble is not None:
                subprocess.Popen([sys.executable, "-m", "cubidoo.apps.virtual_cube", " ".join(session.scramble)],
                                 cwd=ROOT)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classic", action="store_true", help="use the contour-based detector instead of YOLO")
    parser.add_argument("--hsv-colors", action="store_true", help="use the HSV rules instead of the color network")
    parser.add_argument("--brightness", type=int, default=None,
                        help="camera brightness steps, below 0 darker (default: the one you chose last)")
    args = parser.parse_args()
    print(__doc__)
    detect = make_detector(args.classic)
    color_detector = make_color_detector(args.hsv_colors)
    cap = open_camera(args.brightness)
    if not cap.isOpened():
        raise SystemExit(CAMERA_HELP)
    try:
        run(cap, detect, color_detector)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
