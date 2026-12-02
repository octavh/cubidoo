"""Tests for scrambler.py.

  python -m tests.test_scrambler               100 scrambles
  python -m tests.test_scrambler --count 500
"""
import argparse
import random
import re
import time

from cubidoo.cube import scrambler
from cubidoo.cube import solver
from cubidoo.cube.model import Cube, parse_scramble

STATES = 40000


def chi_square_ok(counts, expected):
    """Whether the counts fit equal chances (fails by bad luck about once in a million)."""
    df = len(counts) - 1
    chi2 = sum((c - expected) ** 2 / expected for c in counts)
    z = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / (2 / (9 * df)) ** 0.5
    return z < 4.75


def test_random_states():
    rng = random.Random(1)
    states = [scrambler.random_state(rng) for _ in range(STATES)]
    for cp, co, ep, eo in states:
        assert sorted(cp) == list(range(8)) and sorted(ep) == list(range(12))
        assert sum(co) % 3 == 0 and sum(eo) % 2 == 0
        assert solver.parity(cp) == solver.parity(ep)
    # Every piece is equally likely in every position, with every twist/flip.
    for perm, turn, n, kinds in ((0, 1, 8, 3), (2, 3, 12, 2)):
        for position in range(n):
            counts = [0] * (n * kinds)
            for state in states:
                counts[state[perm][position] * kinds + state[turn][position]] += 1
            assert chi_square_ok(counts, STATES / len(counts)), (perm, position)
    odd = sum(solver.parity(state[0]) for state in states)
    assert chi_square_ok([odd, STATES - odd], STATES / 2), f"{odd} odd states"


def test_too_easy_states():
    assert len(scrambler.TOO_EASY) == 19  # solved, or one of the 18 turns
    real, easy = scrambler.random_state, list(scrambler.TOO_EASY)
    scrambler.random_state = lambda: easy.pop() if easy else real()
    try:
        scrambler.wca_scramble()
        assert not easy, "a too easy state was accepted"
    finally:
        scrambler.random_state = real


def test_scramble_reaches_state(count):
    lengths, times = [], []
    for _ in range(count):
        state = scrambler.random_state()
        start = time.perf_counter()
        moves = scrambler.scramble_for(state)
        times.append(time.perf_counter() - start)
        lengths.append(len(moves))
        assert all(re.fullmatch(r"[URFDLB][2']?", m) for m in moves), moves
        assert all(a[0] != b[0] for a, b in zip(moves, moves[1:])), moves
        assert len(moves) <= scrambler.MAX_LENGTH, moves
        # Play it on the virtual cube, which has its own implementation of the turns.
        cube = Cube()
        for move in parse_scramble(" ".join(moves)):
            cube.apply(move)
        faces = {f: cube.face(n) for f, n in solver.FACE_NORMALS.items()}
        assert faces["U"][4] == "white" and faces["F"][4] == "green"
        assert solver.state_from_faces(faces) == state, moves
    print(f"  {min(lengths)}-{max(lengths)} moves, average {sum(lengths) / count:.1f}; "
          f"average {sum(times) / count:.2f} s, slowest {max(times):.2f} s")


def test_hard_state():
    """The superflip needs 20 moves; the scramble still has to fit the limit."""
    superflip = (tuple(range(8)), (0,) * 8, tuple(range(12)), (1,) * 12)
    start = time.perf_counter()
    assert len(scrambler.scramble_for(superflip)) <= scrambler.MAX_LENGTH
    print(f"  superflip: {time.perf_counter() - start:.1f} s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100, help="scrambles to check")
    args = parser.parse_args()
    solver.get_tables()
    for name, test in [("random states are valid and uniform", test_random_states),
                       ("too easy states are skipped", test_too_easy_states),
                       ("scrambles lead to their state", lambda: test_scramble_reaches_state(args.count)),
                       ("hard state", test_hard_state)]:
        start = time.perf_counter()
        test()
        print(f"ok: {name} ({time.perf_counter() - start:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
