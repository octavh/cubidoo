"""Tests for solver.py. Every solution is checked on the virtual cube, which has its own
independent implementation of the turns.

  python -m tests.test_solver              200 random scrambles
  python -m tests.test_solver --count 50 --time 0.5
"""
import argparse
import random
import tempfile
import time
from pathlib import Path

import numpy as np

from cubidoo.cube import solver
from cubidoo.cube.model import Cube, parse_scramble

SUPERFLIP = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"  # needs 20 moves, the most any cube needs


def scrambled(moves):
    cube = Cube()
    for move in moves:
        cube.apply(move)
    return cube


def faces_of(cube):
    return {f: cube.face(n) for f, n in solver.FACE_NORMALS.items()}


def check_solution(cube, time_limit):
    solution = solver.solve_cube(cube, time_limit)
    for move in parse_scramble(" ".join(solution)):
        cube.apply(move)
    assert cube.is_solved(), f"not solved by {solution}"
    return solution


def test_moves_match_virtual_cube():
    for name in solver.MOVE_NAMES:
        expected = solver.state_from_faces(faces_of(scrambled(parse_scramble(name))))
        assert solver.apply_moves(solver.SOLVED, [name]) == expected, name


def test_easy_cubes():
    assert check_solution(Cube(), 1) == []
    for name in solver.MOVE_NAMES:
        assert len(check_solution(scrambled(parse_scramble(name)), 1)) == 1, name
    assert len(check_solution(scrambled(parse_scramble("R U R' U'")), 1)) == 4


def test_special_cubes(time_limit):
    start = time.perf_counter()
    check_solution(scrambled(parse_scramble(SUPERFLIP)), time_limit)
    assert time.perf_counter() - start < time_limit + 5, "the superflip takes too long"
    check_solution(scrambled(parse_scramble("M2 E2 S2")), time_limit)  # checkerboard
    for _ in range(10):  # slice moves and rotations also move the centers
        check_solution(scrambled(random.choices("UDLRFBMESxyz", k=25)), time_limit)


def expect_error(faces, text):
    try:
        solver.solve_faces(faces)
    except ValueError as e:
        assert text in str(e), f"expected {text!r} in {e!r}"
    else:
        raise AssertionError(f"no error, expected {text!r}")


def test_impossible_cubes():
    def swap(a, b):
        faces = faces_of(Cube())
        (fa, ia), (fb, ib) = a, b
        faces[fa][ia], faces[fb][ib] = faces[fb][ib], faces[fa][ia]
        return faces

    faces = faces_of(Cube())
    faces["U"][0] = "red"
    expect_error(faces, "stickers instead of 9")
    faces = faces_of(Cube())
    faces["U"][4] = "red"
    expect_error(faces, "same center color")
    faces = faces_of(Cube())
    faces["U"][0] = None
    expect_error(faces, "not the color of any center")
    faces = faces_of(Cube())
    del faces["B"]
    expect_error(faces, "missing faces")
    faces = faces_of(Cube())
    faces["L"].pop()
    expect_error(faces, "8 stickers")
    expect_error(swap(("U", 0), ("D", 0)), "no such corner exists")
    expect_error(swap(("U", 1), ("F", 3)), "edge")
    expect_error(swap(("U", 7), ("F", 1)), "edge is flipped")
    expect_error(swap(("R", 1), ("F", 1)), "two pieces are swapped")
    faces = faces_of(Cube())  # twist the URF corner
    faces["U"][8], faces["R"][0], faces["F"][2] = faces["F"][2], faces["U"][8], faces["R"][0]
    expect_error(faces, "corner is twisted")


def test_saved_tables():
    built = solver.build_tables()
    real_path = solver.TABLES_PATH

    def same(tables):
        return all(np.array_equal(tables[name], built[name]) for name in built)

    with tempfile.TemporaryDirectory() as folder:
        solver.TABLES_PATH = path = Path(folder) / "tables.npz"
        try:
            assert solver.load_tables() is None  # no file yet
            solver.save_tables(built)
            assert [p.name for p in path.parent.iterdir()] == [path.name]
            good = path.read_bytes()
            assert same(solver.load_tables())

            middle = len(good) // 2
            for bad in (b"", b"not tables", good[:middle],
                        good[:middle] + bytes([good[middle] ^ 1]) + good[middle + 1:]):
                path.write_bytes(bad)
                assert solver.load_tables() is None, f"damaged file of {len(bad)} bytes was accepted"
            np.savez(path, fingerprint="made by other code", **built)
            assert solver.load_tables() is None, "out of date file was accepted"

            solver.get_tables.cache_clear()  # a bad file is replaced by a good one
            solver.get_tables()
            assert same(solver.load_tables())

            solver.TABLES_PATH = Path(folder) / "missing folder" / "tables.npz"
            solver.save_tables(built)  # can't be saved: must not crash
        finally:
            solver.TABLES_PATH = real_path
            solver.get_tables.cache_clear()


def test_random_scrambles(count, time_limit):
    lengths, times = [], []
    for i in range(count):
        # 40 or 41 quarter turns: every turn swaps odd and even, so one length reaches only half of all cubes
        cube = scrambled(random.choices([f + p for f in "UDLRFB" for p in ("", "'")], k=40 + i % 2))
        start = time.perf_counter()
        lengths.append(len(check_solution(cube, time_limit)))
        times.append(time.perf_counter() - start)
    print(f"  solved {count}/{count}: {min(lengths)}-{max(lengths)} moves, average {sum(lengths) / count:.1f}; "
          f"average {sum(times) / count:.2f} s, slowest {max(times):.2f} s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200, help="random scrambles to solve")
    parser.add_argument("--time", type=float, default=0.5, help="seconds per scramble")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    random.seed(args.seed)

    start = time.perf_counter()
    solver.get_tables()
    print(f"tables ready in {time.perf_counter() - start:.1f} s")
    for name, test in [("saved tables", test_saved_tables),
                       ("moves match the virtual cube", test_moves_match_virtual_cube),
                       ("easy cubes", test_easy_cubes),
                       ("special cubes", lambda: test_special_cubes(args.time)),
                       ("impossible cubes are rejected", test_impossible_cubes),
                       ("random scrambles", lambda: test_random_scrambles(args.count, args.time))]:
        start = time.perf_counter()
        test()
        print(f"ok: {name} ({time.perf_counter() - start:.1f} s)")


if __name__ == "__main__":
    main()
