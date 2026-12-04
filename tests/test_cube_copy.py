"""Tests for cubidoo/apps/cube_copy.py (copying a real cube onto the virtual cube), no camera needed.

  python -m tests.test_cube_copy

The camera is replaced by looking at a virtual cube (see tests/test_cube_reader.py).
"""
import itertools
import random
from concurrent.futures import Future

import cv2
import numpy as np

from cubidoo.apps import cube_copy as cc
from cubidoo.cube.model import Cube, parse_scramble
from cubidoo.cube import solver
from cubidoo.cube.solver import FACE_NORMALS
from cubidoo.vision.color_detector import COLOR_NAMES
from cubidoo.vision.cube_reader import read_cube
from tests import test_cube_reader as view

RNG = random.Random(5)


def scrambled():
    cube = Cube()
    for _ in range(30):
        cube.apply(RNG.choice("UDLRFB") + RNG.choice(("", "'")))
    return cube


def truth(cube):
    return {letter: cube.face(n) for letter, n in FACE_NORMALS.items()}


def frame(cube, camera):
    """The faces the camera sees in one frame, read together like the app does."""
    faces = [f for f, _ in view.see(cube, camera)]
    read_cube(faces)
    return faces


def show_two_corners(copier, cube, frames=cc.KNOWN_READINGS):
    signs = [RNG.choice((-1, 1)) for _ in range(3)]
    for corner in (signs, [-s for s in signs]):
        for _ in range(frames):
            copier.see(frame(cube, view.corner_view(corner)))


def test_two_corners_copy_the_cube():
    for _ in range(40):
        cube, copier = scrambled(), cc.CubeCopy()
        show_two_corners(copier, cube)
        assert copier.reading() == truth(cube)


def test_colors_appear_gradually():
    cube, copier = scrambled(), cc.CubeCopy()
    assert copier.sticker("U", 0) == (None, 0.0, False)
    camera = view.corner_view([1, 1, 1])  # shows U, R and F
    strengths = []
    for _ in range(cc.KNOWN_READINGS):
        copier.see(frame(cube, camera))
        strengths.append(copier.sticker("U", 0)[1])
    assert strengths == sorted(strengths) and strengths[0] < 0.5 and strengths[-1] == 1
    assert copier.faces_read() == ["U", "R", "F"] and copier.reading() is None
    assert copier.sticker("D", 0) == (None, 0.0, False)  # not seen yet: still gray


def test_a_face_alone_needs_the_cube_first():
    cube, copier = scrambled(), cc.CubeCopy()
    # The front face from a corner view, but on its own (not read together with the faces next to it).
    face = next(f for f, _ in view.see(cube, view.corner_view([1, 1, 1])) if f.colors[4] == "green")
    assert copier.place(face) is None  # nothing read yet: can't tell which way up it is
    show_two_corners(copier, cube)
    letter, order = copier.place(face)
    assert letter == "F" and [face.colors[i] for i in order] == cube.face((0, 0, 1))


def test_misread_is_replaced():
    cube, copier = scrambled(), cc.CubeCopy()
    show_two_corners(copier, cube)
    for _ in range(cc.KNOWN_READINGS):  # a wrong reading of U for a while...
        faces = frame(cube, view.corner_view([1, 1, 1]))
        top = next(f for f in faces if f.colors[4] == "white")
        top.probs[0] = top.probs[0][::-1]
        copier.see(faces)
    show_two_corners(copier, cube, cc.HISTORY)  # ...then shown again correctly
    assert copier.reading() == truth(cube)


def reference_arrangements(cost):
    """Puts one piece in every position, each piece once, with twists that add up to 0 (mod the
    number of twists). cost: array (position, piece, twist). Returns the cheapest arrangement for
    each permutation parity: {parity: (total cost, piece per position, twist per position)}.
    Dynamic programming over the set of pieces used so far: slow, but exact by construction."""
    n, _, m = cost.shape
    size = 1 << n
    bits = np.array([bin(x).count("1") for x in range(size)])
    best = np.full((size, m, 2), np.inf)  # pieces used -> twist sum, parity -> cheapest cost
    best[0, 0, 0] = 0.0
    choice = np.zeros((size, m, 2, 2), np.int8)  # the (piece, twist) put in the last position
    for p in range(n):  # positions are filled in order, so position p gets a set of p pieces
        layer = np.flatnonzero(bits == p)
        for i in range(n):
            before = layer[(layer >> i) & 1 == 0]
            after = before | (1 << i)
            # Parity: putting piece i after bigger pieces adds that many inversions.
            flips = bits[before >> (i + 1)] % 2 == 1
            here = best[before]
            here = np.where(flips[:, None, None], here[:, :, ::-1], here)
            for t in range(m):
                cand = np.roll(here, t, axis=1) + cost[p, i, t]
                old = best[after]
                better = cand < old
                best[after] = np.where(better, cand, old)
                picked = choice[after]
                picked[better] = (i, t)
                choice[after] = picked

    result = {}
    for parity in (0, 1):
        mask, twist, par = size - 1, 0, parity
        pieces, twists = [], []
        for _ in range(n):
            i, t = (int(v) for v in choice[mask, twist, par])
            mask ^= 1 << i
            par ^= int(bits[mask >> (i + 1)] % 2)
            twist = (twist - t) % m
            pieces.append(i)
            twists.append(t)
        result[parity] = (float(best[size - 1, 0, parity]), pieces[::-1], twists[::-1])
    return result



def brute_force(cost):
    n, _, m = cost.shape
    best = {0: np.inf, 1: np.inf}
    for perm in itertools.permutations(range(n)):
        for twists in itertools.product(range(m), repeat=n):
            if sum(twists) % m == 0:
                total = sum(cost[p, perm[p], twists[p]] for p in range(n))
                q = solver.parity(perm)
                best[q] = min(best[q], total)
    return best


def test_best_arrangements():
    rng = np.random.default_rng(0)
    for n, m in ((4, 3), (5, 2), (5, 3)):
        for _ in range(20):
            cost = rng.normal(size=(n, n, m))
            found = cc.best_arrangements(cost)
            wanted = brute_force(cost)
            for q in (0, 1):
                total, pieces, twists = found[q]
                assert abs(total - wanted[q]) < 1e-9 and sorted(pieces) == list(range(n))
                assert solver.parity(pieces) == q and sum(twists) % m == 0
                assert abs(sum(cost[p, pieces[p], twists[p]] for p in range(n)) - total) < 1e-9


def test_same_as_reference():
    """Full-size corners and edges: the fast search finds the same cheapest arrangements as the
    exact dynamic program, for readings of real cubes (any misreads, faces never seen) and random costs."""
    rng = np.random.default_rng(3)
    costs = []
    for misread in (0.0, 0.1, 0.3, 0.6):
        for _ in range(8):
            evidence = read_with_noise(scrambled(), rng, misread)
            for letter in rng.choice(list(evidence), rng.integers(3), replace=False):
                evidence[letter] = np.zeros_like(evidence[letter])  # not seen yet
            costs.append(cc.piece_costs(evidence, cc.CORNER_PLACES, cc.CORNER_COLORS))
            costs.append(cc.piece_costs(evidence, cc.EDGE_PLACES, cc.EDGE_COLORS))
    costs += [rng.normal(size=(8, 8, 3)) for _ in range(5)] + [rng.normal(size=(12, 12, 2)) for _ in range(5)]
    for cost in costs:
        found, wanted = cc.best_arrangements(cost), reference_arrangements(cost)
        for q in (0, 1):
            assert abs(found[q][0] - wanted[q][0]) < 1e-6, (q, found[q][0], wanted[q][0])
            total, pieces, twists = found[q]
            assert solver.parity(pieces) == q and sum(twists) % cost.shape[2] == 0
            assert abs(sum(cost[p, pieces[p], twists[p]] for p in range(len(cost))) - total) < 1e-6


def read_with_noise(cube, rng, misread=0.0):
    """Evidence for every face as if read once: sure readings, but some stickers misread."""
    evidence = {}
    for letter, colors in truth(cube).items():
        probs = np.full((9, len(COLOR_NAMES)), 0.01)
        for k, c in enumerate(colors):
            if rng.random() < misread:
                probs[k, rng.integers(len(COLOR_NAMES))] += 0.6
                probs[k, COLOR_NAMES.index(c)] += 0.3
            else:
                probs[k, COLOR_NAMES.index(c)] += 0.9
        evidence[letter] = np.log(probs / probs.sum(1, keepdims=True))
    return evidence


def test_pieces_fix_misread_stickers():
    """Single misread stickers are fixed from their pieces, and the result is always solvable."""
    rng = np.random.default_rng(1)
    right = 0
    for _ in range(100):
        cube = scrambled()
        found = cc.most_likely_cube(read_with_noise(cube, rng, misread=0.05))
        solver.state_from_faces(found)  # raises if not a solvable cube
        right += found == truth(cube)
    assert right >= 90, right
    for _ in range(20):  # whatever is read, the copy can be solved
        cube = scrambled()
        solver.state_from_faces(cc.most_likely_cube(read_with_noise(cube, rng, misread=0.5)))


def test_sixth_face_from_the_other_five():
    rng = np.random.default_rng(2)
    right = 0
    for _ in range(100):
        cube = scrambled()
        evidence = read_with_noise(cube, rng)
        hidden = rng.choice(list(evidence))
        evidence[hidden] = np.zeros_like(evidence[hidden])
        found = cc.most_likely_cube(evidence)
        assert all(found[f] == truth(cube)[f] for f in evidence if f != hidden)
        right += found[hidden] == truth(cube)[hidden]
    assert right >= 60, right  # some edges of the last face can be swapped without any other sign


def test_copier_with_a_face_never_shown():
    cube, copier = scrambled(), cc.CubeCopy()
    for camera in (view.corner_view([1, 1, 1]), view.corner_view([-1, -1, 1])):  # U R F, then D L F: no B
        for _ in range(cc.KNOWN_READINGS):
            copier.see(frame(cube, camera))
    assert copier.complete() and "B" not in copier.faces_read()
    assert copier.sticker("B", 0)[2]  # shown as guessed
    solver.state_from_faces(copier.reading())


def test_solution_makes_the_copy():
    for _ in range(5):
        cube = scrambled()
        faces = truth(cube)
        moves = cc.solve(faces)
        copy = Cube()
        for move in parse_scramble(" ".join(cc.undo(moves))):
            copy.apply(move)
        assert truth(copy) == faces


def test_virtual_cube_turns_like_the_camera_sees():
    for _ in range(50):
        cube, copier = scrambled(), cc.CubeCopy()
        camera = view.corner_view()
        placed = copier.see(frame(cube, camera))
        assert len(placed) == 3
        wanted = np.diag([1.0, -1, -1]) @ camera  # camera: y down, z away; view: y up, z toward you
        got = cc.camera_view(placed)
        angle = np.degrees(np.arccos(np.clip((np.trace(got.T @ wanted) - 1) / 2, -1, 1)))
        assert angle < 10, angle


class FakeWorker:
    """Stands in for the solver process: solves only when the test says so."""

    def __init__(self):
        self.jobs = []

    def submit(self, fn, faces):
        future = Future()
        self.jobs.append((future, faces))
        return future

    def finish(self, fail=False):
        future, faces = next((f, faces) for f, faces in self.jobs if not f.done())
        if fail:
            future.set_exception(RuntimeError("solver bug"))
        else:
            future.set_result(["solution of", faces["U"][0]])


def test_solving_never_queues_up():
    """While a solve runs, the copy changes five times: only the newest copy is solved next,
    and the old solution is never shown for the new copy."""
    worker = FakeWorker()
    solver = cc.BackgroundSolver(worker)
    copies = [{"U": [f"copy {i}"]} for i in range(6)]
    assert solver.update(None) is None and not worker.jobs
    assert solver.update(copies[0]) is None and len(worker.jobs) == 1 and solver.busy
    for copy in copies[1:]:  # the copy keeps changing while solving
        assert solver.update(copy) is None
    assert len(worker.jobs) == 1  # nothing queued up behind the running solve
    worker.finish()  # the solution of copy 0 arrives: too late, copy 5 is shown now
    assert solver.update(copies[5]) is None and len(worker.jobs) == 2 and worker.jobs[1][1] == copies[5]
    worker.finish()
    assert solver.update(copies[5]) == ["solution of", "copy 5"] and not solver.busy
    assert solver.update(copies[5]) == ["solution of", "copy 5"] and len(worker.jobs) == 2  # not solved again
    assert solver.update(None) is None  # started over


def test_solver_failure_is_not_retried_forever():
    worker = FakeWorker()
    solver = cc.BackgroundSolver(worker)
    copy = {"U": ["copy"]}
    solver.update(copy)
    worker.finish(fail=True)
    for _ in range(5):
        assert solver.update(copy) is None
    assert len(worker.jobs) == 1 and not solver.busy


def corner_order(cube_image):
    """The colors white, red and green going clockwise around the corner where they meet, as
    drawn (from the pixels). On a real cube with white on top and green in front, red is on the
    right: clockwise it is white, red, green. A mirrored drawing shows them the other way round."""
    hsv = cv2.cvtColor(cube_image, cv2.COLOR_BGR2HSV).astype(int)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    masks = {"white": (sat < 40) & (val > 120),
             "red": ((hue < 8) | (hue > 170)) & (sat > 100),
             "green": (abs(hue - 60) < 15) & (sat > 100)}
    centers = {color: np.argwhere(mask).mean(axis=0)[::-1] for color, mask in masks.items()}  # (x, y)
    corner = np.mean(list(centers.values()), axis=0)
    angle = {color: np.arctan2(p[1] - corner[1], p[0] - corner[0]) for color, p in centers.items()}
    order = sorted(angle, key=angle.get)  # picture y points down: rising angle is clockwise
    start = order.index("white")
    return order[start:] + order[:start]


def test_copy_is_never_drawn_mirrored():
    clock = FakeClock()
    session = cc.Session(InlineWorker(), clock)
    scan(session, Cube(), clock)  # a solved cube: white on top, green in front, red on the right
    img = cc.draw_screen(np.zeros((480, 640, 3), np.uint8), session, cc.START_VIEW)
    x, y, w, h = cc.CUBE_BOX
    assert corner_order(img[y:y + h, x:x + w]) == ["white", "red", "green"]


class InlineWorker:
    """Stands in for the solver process: solves right away, in this process."""

    def submit(self, fn, faces):
        future = Future()
        future.set_result(fn(faces))
        return future


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def show(session, cube, clock, frames, corner=None):
    """Frames of the (virtual) real cube, from a corner (random each frame unless given)."""
    for _ in range(frames):
        session.see(frame(cube, view.corner_view(corner)))
        clock.now += 1 / 30


def scan(session, cube, clock):
    """Shows the cube until it is decided and solved."""
    signs = [RNG.choice((-1, 1)) for _ in range(3)]
    for corner in (signs, [-s for s in signs]):
        show(session, cube, clock, cc.KNOWN_READINGS, corner)
    show(session, cube, clock, int(cc.DECIDE_SECONDS * 30) + 2)  # hold still
    assert session.decided == truth(cube)
    show(session, cube, clock, 2)  # the solution arrives
    assert session.follower is not None


def turn(session, cube, clock, moves, frames=4):
    """Turns the real cube, then shows it for a few frames."""
    for move in parse_scramble(" ".join(moves)):
        cube.apply(move)
    show(session, cube, clock, frames)


def test_decides_once_the_copy_holds_still():
    clock, cube = FakeClock(), scrambled()
    session = cc.Session(InlineWorker(), clock)
    signs = [1, 1, 1]
    for corner in (signs, [-1, -1, -1]):
        show(session, cube, clock, cc.KNOWN_READINGS, corner)
    assert session.copier.complete() and session.decided is None and session.hold_still() < 1
    show(session, cube, clock, int(cc.DECIDE_SECONDS * 30) + 2)
    assert session.decided == truth(cube)
    cube.apply("R")  # turning it now doesn't change the decided cube
    show(session, cube, clock, 30)
    assert session.decided != truth(cube) and session.scramble is not None
    # Its scramble makes exactly the decided cube.
    copy = Cube()
    for move in parse_scramble(" ".join(session.scramble)):
        copy.apply(move)
    assert truth(copy) == session.decided


def test_enter_decides_right_away():
    clock, cube = FakeClock(), scrambled()
    session = cc.Session(InlineWorker(), clock)
    session.see([], decide_now=True)
    assert session.decided is None  # nothing read yet: nothing to decide
    for corner in ([1, 1, 1], [-1, -1, -1]):
        show(session, cube, clock, cc.KNOWN_READINGS, corner)
    session.see([], decide_now=True)
    assert session.decided == truth(cube)


def test_follows_the_solution_to_the_end():
    for _ in range(5):
        clock, cube = FakeClock(), scrambled()
        session = cc.Session(InlineWorker(), clock)
        scan(session, cube, clock)
        follower = session.follower
        for i, move in enumerate(list(follower.moves)):
            assert follower.next_move == move
            turn(session, cube, clock, [move])
            assert follower.done == i + 1 and not follower.wrong and not follower.lost, (i, move)
        assert follower.solved and cube.is_solved()


def test_half_turn_in_two_quarters():
    clock, cube = FakeClock(), scrambled()
    session = cc.Session(InlineWorker(), clock)
    scan(session, cube, clock)
    follower = session.follower
    for i, move in enumerate(list(follower.moves)):
        if move.endswith("2"):
            quarter = move[0] + RNG.choice(("", "'"))  # either way round
            turn(session, cube, clock, [quarter])
            assert follower.half and follower.done == i and not follower.wrong
            turn(session, cube, clock, [quarter])
        else:
            turn(session, cube, clock, [move])
        assert follower.done == i + 1 and not follower.half
    assert follower.solved


def test_fast_hands():
    """Two moves between two frames are still followed."""
    clock, cube = FakeClock(), scrambled()
    session = cc.Session(InlineWorker(), clock)
    scan(session, cube, clock)
    follower = session.follower
    turn(session, cube, clock, follower.moves[:2], frames=8)  # bigger leaps need a little longer
    assert follower.done == 2


def test_turning_the_whole_cube_is_no_move():
    clock, cube = FakeClock(), scrambled()
    session = cc.Session(InlineWorker(), clock)
    scan(session, cube, clock)
    follower = session.follower
    turn(session, cube, clock, [follower.moves[0]])
    for rotation in ("y", "x'", "z2"):
        turn(session, cube, clock, [rotation], frames=10)
        assert follower.done == 1 and not follower.wrong and not follower.lost


def wrong_turn(follower):
    """A quarter turn that isn't (part of) the next move, nor undoes the last one (that just goes
    back a step, which the follower takes as such)."""
    near = {follower.moves[j][0] for j in (follower.done - 1, follower.done) if 0 <= j < len(follower.moves)}
    return RNG.choice([t for t in cc.QUARTER_TURNS if t[0] not in near])


def test_undoing_the_last_move_goes_back_a_step():
    clock, cube = FakeClock(), scrambled()
    session = cc.Session(InlineWorker(), clock)
    scan(session, cube, clock)
    follower = session.follower
    turn(session, cube, clock, follower.moves[:3])
    turn(session, cube, clock, [cc.inverse(follower.moves[2])])
    assert follower.done == 2 and not follower.wrong and follower.next_move == follower.moves[2]


def test_wrong_turn_is_noticed_and_undone():
    for _ in range(5):
        clock, cube = FakeClock(), scrambled()
        session = cc.Session(InlineWorker(), clock)
        scan(session, cube, clock)
        follower = session.follower
        turn(session, cube, clock, follower.moves[:3])
        wrong = wrong_turn(follower)
        turn(session, cube, clock, [wrong])
        assert follower.wrong == wrong and follower.next_move == cc.inverse(wrong) and follower.done == 3
        turn(session, cube, clock, [cc.inverse(wrong)])  # undone: back on the way
        assert not follower.wrong and follower.done == 3 and follower.next_move == follower.moves[3]


def test_lost_then_new_solution():
    clock, cube = FakeClock(), scrambled()
    session = cc.Session(InlineWorker(), clock)
    scan(session, cube, clock)
    follower = session.follower
    turn(session, cube, clock, [follower.moves[0]])
    first = wrong_turn(follower)
    turn(session, cube, clock, [first])
    second = RNG.choice([t for t in cc.QUARTER_TURNS if t[0] != first[0]])
    turn(session, cube, clock, [second])  # two turns off the way: lost, then a new solution
    assert not follower.lost and not follower.wrong and follower.done == 0
    assert cc.state_faces(follower.steps[0]) == truth(cube)  # it starts from where the cube is now
    for move in list(follower.moves):
        turn(session, cube, clock, [move])
    assert follower.solved and cube.is_solved()


def test_lost_track_reads_the_cube_again():
    """Several turns out of view: the follower can't find the cube near where it was, so the
    cube is read again and solved from there."""
    clock, cube = FakeClock(), scrambled()
    session = cc.Session(InlineWorker(), clock)
    scan(session, cube, clock)
    turn(session, cube, clock, session.follower.moves[:2])
    for _ in range(6):  # out of view: a few turns the camera doesn't see
        cube.apply(RNG.choice("UDLRFB") + RNG.choice(("", "'")))
    show(session, cube, clock, cc.MISFIT_FRAMES + 5)
    assert session.follower is None and session.rescanning
    assert "Lost track" in cc.status_lines(session)[0][0]
    scan(session, cube, clock)
    for move in list(session.follower.moves):
        turn(session, cube, clock, [move])
    assert session.follower.solved and cube.is_solved()


def test_follower_keeps_track_while_turning():
    """Quick turns, each seen only briefly: it never decides it lost track."""
    clock, cube = FakeClock(), scrambled()
    session = cc.Session(InlineWorker(), clock)
    scan(session, cube, clock)
    follower = session.follower
    for move in list(follower.moves):
        turn(session, cube, clock, [move], frames=2)
        assert session.follower is follower
    show(session, cube, clock, 5)
    assert follower.solved


def test_screens():
    """Every step draws: nothing seen, reading, complete, decided, following, wrong turn, lost, solved."""
    preview = np.zeros((480, 640, 3), np.uint8)
    clock, cube = FakeClock(), scrambled()
    session = cc.Session(InlineWorker(), clock)

    def draw():
        assert cc.draw_screen(preview, session, cc.START_VIEW).shape == (cc.HEIGHT, cc.WIDTH, 3)

    draw()
    for corner in ([1, 1, 1], [-1, -1, -1]):
        show(session, cube, clock, 2, corner)
        draw()
        show(session, cube, clock, cc.KNOWN_READINGS, corner)
    draw()
    session.see([], decide_now=True)
    draw()
    show(session, cube, clock, 2)
    follower = session.follower
    draw()
    follower.wrong = wrong_turn(follower)
    draw()
    follower.wrong, follower.lost = None, True
    draw()
    follower.state = cc.SOLVED_STATE
    cc.draw_screen(np.zeros((1080, 1920, 3), np.uint8), session, cc.START_VIEW)


def main():
    for test in (test_two_corners_copy_the_cube, test_colors_appear_gradually, test_a_face_alone_needs_the_cube_first,
                 test_misread_is_replaced, test_best_arrangements, test_same_as_reference, test_pieces_fix_misread_stickers,
                 test_sixth_face_from_the_other_five, test_copier_with_a_face_never_shown, test_solution_makes_the_copy,
                 test_virtual_cube_turns_like_the_camera_sees, test_copy_is_never_drawn_mirrored,
                 test_decides_once_the_copy_holds_still, test_enter_decides_right_away,
                 test_follows_the_solution_to_the_end, test_half_turn_in_two_quarters, test_fast_hands,
                 test_turning_the_whole_cube_is_no_move, test_wrong_turn_is_noticed_and_undone,
                 test_undoing_the_last_move_goes_back_a_step,
                 test_lost_then_new_solution, test_lost_track_reads_the_cube_again,
                 test_follower_keeps_track_while_turning, test_screens,
                 test_solving_never_queues_up, test_solver_failure_is_not_retried_forever):
        test()
        print("ok:", test.__name__, flush=True)


if __name__ == "__main__":
    main()
