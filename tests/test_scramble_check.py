"""Tests for cubidoo/apps/scramble_check.py that don't need a camera.

  python -m tests.test_scramble_check
"""
import itertools
import random

import numpy as np

from cubidoo.apps import scramble_check as sc
from cubidoo.cube import solver
from cubidoo.cube.scrambler import random_state
from cubidoo.cube.solver import MOVE_NAMES
from cubidoo.cube.model import ROTATION_NAMES, Cube, parse_scramble

RNG = random.Random(1)


def random_moves(n=20):
    moves = []
    while len(moves) < n:
        move = RNG.choice(MOVE_NAMES)
        if not moves or moves[-1][0] != move[0]:
            moves.append(move)
    return moves


def faces_after(moves):
    return sc.faces_by_center(sc.stickers_after(moves))


def turned(colors):
    """The face as seen when it is held some other way up."""
    return [colors[i] for i in RNG.choice(sc.FACE_ROTATIONS)]


def show(checker, colors, frames):
    for _ in range(frames):
        checker.update(colors)


def change_face(checker):
    show(checker, None, sc.LOST_FRAMES)


def test_stickers_match_virtual_cube():
    for _ in range(200):
        moves = [RNG.choice(list(sc.PERMS)) for _ in range(20)]
        cube = Cube()
        for move in parse_scramble(" ".join(moves)):
            cube.apply(move)
        assert list(sc.stickers_after(moves)) == list(sc._faces_array(cube)), moves


def test_correct_scramble():
    for _ in range(50):
        moves = random_moves()
        checker = sc.ScrambleChecker(" ".join(moves))
        faces = list(faces_after(moves).values())
        RNG.shuffle(faces)
        for i, colors in enumerate(faces):
            assert checker.count(sc.OK) == i
            assert i >= 5 or checker.result() == sc.PENDING
            show(checker, turned(colors), sc.VOTE_FRAMES)
            if RNG.random() < .5:  # from one face straight to the next, or with a break
                change_face(checker)
        assert checker.result() == sc.OK


def test_camera_mistakes():
    """Single wrong frames are outvoted, and a misread face can still become right."""
    moves = random_moves()
    checker = sc.ScrambleChecker(" ".join(moves))
    for center, colors in faces_after(moves).items():
        for frame in range(40):
            reading = list(colors)
            if frame % 3 == 0:
                reading[RNG.choice([0, 1, 2, 3, 5, 6, 7, 8])] = RNG.choice(list(checker.faces))
            checker.update(reading)
        assert checker.faces[center].status == sc.OK
    checker.restart()
    center, colors = next(iter(faces_after(moves).items()))
    misread = list(colors)
    misread[0] = next(c for c in checker.faces if c != colors[0])
    show(checker, misread, sc.WRONG_FRAMES)
    assert checker.faces[center].status == sc.PENDING  # not yet sure
    show(checker, misread, sc.VOTE_FRAMES)
    assert checker.faces[center].status == sc.WRONG
    show(checker, colors, sc.VOTE_FRAMES)
    assert checker.faces[center].status == sc.OK
    show(checker, misread, 100)
    assert checker.faces[center].status == sc.OK  # stays right


def test_flicker_is_not_a_reading():
    """Colors that keep changing never count as right or wrong."""
    moves = random_moves()
    checker = sc.ScrambleChecker(" ".join(moves))
    center, colors = next(iter(faces_after(moves).items()))
    others = [c for c in checker.faces if c != colors[0]]
    for frame in range(200):
        checker.update([others[frame % 3] if k == 0 else c for k, c in enumerate(colors)])
        assert checker.faces[center].status == sc.PENDING


def check_wrong(moves, done):
    checker = sc.ScrambleChecker(" ".join(moves))
    for colors in faces_after(done).values():
        show(checker, turned(colors), sc.VOTE_FRAMES + sc.WRONG_FRAMES)
        change_face(checker)
    assert checker.result() == sc.WRONG, (moves, done)
    return checker.explain()


def test_every_single_mistake_is_noticed():
    """No single wrong, missing or extra move and no wrong way of holding the cube looks right."""
    tried = 0
    for _ in range(30):
        moves = random_moves()
        right = faces_after(moves)
        mistakes = [list(r) + moves for r in ROTATION_NAMES.values() if r]
        for i in range(len(moves)):
            mistakes.append(moves[:i] + moves[i + 1:])
            mistakes += [moves[:i] + [m] + moves[i + 1:] for m in MOVE_NAMES if m != moves[i]]
            mistakes += [moves[:i] + [m] + moves[i:] for m in MOVE_NAMES]
        for done in mistakes:
            faces = faces_after(done)
            lucky = sum(sc.best_rotation(faces[c], right[c])[1] == 9 for c in right)
            assert lucky <= sc.MAX_LUCKY_FACES, (moves, done)
        tried += len(mistakes)
    print(f"  {tried} wrong scrambles, all noticed")


def misread(checker, center):
    colors = list(checker.faces[center].expected)
    colors[2] = next(c for c in checker.faces if c != colors[2])
    show(checker, colors, sc.VOTE_FRAMES + sc.WRONG_FRAMES)
    assert checker.faces[center].status == sc.WRONG


def test_misread_faces():
    """A correct scramble isn't called wrong because of one or two misread faces."""
    accepted = 0
    for _ in range(100):
        checker = sc.ScrambleChecker(" ".join(random_moves()))
        centers = list(checker.faces)
        RNG.shuffle(centers)
        for center in centers[2:]:
            show(checker, turned(checker.faces[center].expected), sc.VOTE_FRAMES)
        for center in centers[:2]:
            misread(checker, center)
        assert checker.result() == sc.PENDING
        show(checker, checker.faces[centers[0]].expected, sc.VOTE_FRAMES)
        assert checker.result() == (sc.OK if sc.is_forced(checker.stickers, centers[1]) else sc.PENDING)
        accepted += checker.result() == sc.OK
        show(checker, checker.faces[centers[1]].expected, sc.VOTE_FRAMES)
        assert checker.result() == sc.OK and checker.count(sc.OK) == 6
    print(f"  five faces were enough for {accepted} of 100 cubes")


def test_forced_face():
    """When five faces are enough, no other arrangement of the pieces on the sixth face looks
    the same from the other sides. Checked against real cubes by turning only that face's pieces."""
    ambiguous = 0
    for _ in range(6):
        state = random_state(RNG)
        faces = faces_of_state(state)
        for letter in "URFDLB":
            spots = [i for i, name in enumerate(solver.EDGES) if letter in name]
            others = [f for f in "URFDLB" if f != letter]
            alike = 0
            for changed in rearranged(state, spots):
                new = faces_of_state(changed)
                alike += all(new[f] == faces[f] for f in others) and new[letter] != faces[letter]
            flat = np.array([faces[f] for f in "URFDLB"]).ravel()
            if sc.is_forced(flat, faces[letter][4]):
                assert not alike, (state, letter)
            ambiguous += bool(alike)
    print(f"  checked 36 faces, {ambiguous} could look different with the other five unchanged")


def rearranged(state, spots):
    """Every even rearrangement and flip of these 4 edges (corners stay: they are always forced)."""
    cp, co, ep, eo = state
    for order in itertools.permutations(spots):
        new_ep = list(ep)
        for spot, source in zip(spots, order):
            new_ep[spot] = ep[source]
        if solver.parity(new_ep) != solver.parity(ep):
            continue
        for flips in itertools.product((0, 1), repeat=4):
            new_eo = list(eo)
            for spot, flip in zip(spots, flips):
                new_eo[spot] = flip
            if sum(new_eo) % 2 == 0:
                yield cp, co, tuple(new_ep), tuple(new_eo)


def faces_of_state(state):
    """Color faces of a solver state, straight from the piece definitions."""
    color = {letter: center for center, letter in sc.FACE_LETTER.items()}
    faces = {f: [None] * 4 + [color[f]] + [None] * 4 for f in "URFDLB"}
    cp, co, ep, eo = state
    for names, places, which, turn in ((solver.CORNERS, solver.CORNER_STICKERS, cp, co),
                                       (solver.EDGES, solver.EDGE_STICKERS, ep, eo)):
        for spot, place in enumerate(places):
            for k, sticker in enumerate(place.split()):
                name = names[which[spot]]
                faces[sticker[0]][int(sticker[1]) - 1] = color[name[(k - turn[spot]) % len(name)]]
    assert solver.state_from_faces(faces) == state
    return faces


def test_explanations():
    exact = total = 0
    for _ in range(40):
        moves = random_moves()
        i = RNG.randrange(len(moves))
        wrong = RNG.choice([m for m in MOVE_NAMES if m != moves[i]])
        for done, text in [(moves[:i] + [wrong] + moves[i + 1:], f"move {i + 1} was {wrong} instead of {moves[i]}"),
                           (moves[:i] + moves[i + 1:], f"move {i + 1} ({moves[i]}) was left out")]:
            said = check_wrong(moves, done)
            # None is fine: e.g. R L for L R can't be told apart from other mistakes.
            assert said in (text, None), (said, text, moves)
            exact += said == text
            total += 1
    print(f"  {exact} of {total} mistakes explained, none explained wrongly")
    assert exact > 0.8 * total
    assert check_wrong(random_moves(), random_moves()) is None  # something else entirely
    moves = random_moves()
    assert check_wrong(moves, ["x2"] + moves) == "you held it with yellow on top and blue in front"
    assert check_wrong(moves, ["y"] + moves) == "you held it with white on top and red in front"


def test_several_faces_at_once():
    """Faces shown together (e.g. a corner: 3 faces) are each checked in their own stream."""
    for _ in range(30):
        moves = random_moves()
        checker = sc.ScrambleChecker(" ".join(moves))
        faces = list(faces_after(moves).values())
        RNG.shuffle(faces)
        for group in (faces[:3], faces[3:]):
            held = [turned(colors) for colors in group]  # each face held some way up
            for _ in range(sc.VOTE_FRAMES):
                for stream, colors in enumerate(held):
                    checker.update(colors, stream=stream)
            assert len(checker.currents) == 3
            for _ in range(sc.LOST_FRAMES):  # the cube is turned to show the other corner
                for stream in range(3):
                    checker.update(None, stream=stream)
        assert checker.result() == sc.OK


def test_screens():
    frame = np.zeros((480, 640, 3), np.uint8)
    moves = random_moves(21)
    checker = sc.ScrambleChecker(" ".join(moves))
    for args in [(None, None, False, None), (" ".join(moves), checker, False, None), (" ".join(moves), checker, True, None)]:
        assert sc.draw_screen(frame, *args).shape == (sc.HEIGHT, sc.WIDTH, 3)
    sc.draw_screen(np.zeros((1080, 1920, 3), np.uint8), " ".join(moves), checker, True, None)


def main():
    for test in (test_stickers_match_virtual_cube, test_correct_scramble, test_camera_mistakes,
                 test_flicker_is_not_a_reading, test_every_single_mistake_is_noticed, test_misread_faces,
                 test_forced_face, test_explanations, test_several_faces_at_once, test_screens):
        test()
        print("ok:", test.__name__, flush=True)


if __name__ == "__main__":
    main()
