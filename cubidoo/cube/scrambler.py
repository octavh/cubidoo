"""WCA-style 3x3 scrambles, made the same way as the official program (TNoodle).

  python -m cubidoo.cube.scrambler        one scramble
  python -m cubidoo.cube.scrambler 5      five scrambles

A scramble is not a list of random turns. As WCA Regulation 4b3 requires, a random state is
picked first, with every state of the cube equally likely (except those that need fewer
than 2 moves to solve). The scramble is then a solution of that state played backwards.
Apply it with white on top and green in front.
"""
import argparse
import multiprocessing
import random

from cubidoo.cube import solver

MAX_LENGTH = 21     # same limits as TNoodle: at most 21 moves...
SEARCH_TIME = 0.2   # ...and this many seconds looking for a shorter scramble

_secure_random = random.SystemRandom()  # can't be predicted or repeated
TOO_EASY = {solver.SOLVED, *solver.MOVES}  # states that need fewer than 2 moves


def random_state(rng=_secure_random):
    """A uniformly random solvable cube state, as used by solver.py."""
    cp, ep = list(range(8)), list(range(12))
    rng.shuffle(cp)
    rng.shuffle(ep)
    if solver.parity(cp) != solver.parity(ep):  # only half of the arrangements are solvable
        ep[0], ep[1] = ep[1], ep[0]
    co = [rng.randrange(3) for _ in range(7)]
    eo = [rng.randrange(2) for _ in range(11)]
    co.append(-sum(co) % 3)  # the last piece has to balance the others
    eo.append(sum(eo) % 2)
    return tuple(cp), tuple(co), tuple(ep), tuple(eo)


def inverse_moves(moves):
    """["R", "U2", "F'"] -> ["F", "U2", "R'"]"""
    flip = {"": "'", "'": "", "2": "2"}
    return [m[0] + flip[m[1:]] for m in reversed(moves)]


def scramble_for(state):
    """Moves that turn a solved cube into this state."""
    return inverse_moves(solver.solve_state(state, SEARCH_TIME, max_length=MAX_LENGTH))


def wca_scramble():
    """A new scramble in standard notation, e.g. "D2 F' R U2 ..."."""
    state = random_state()
    while state in TOO_EASY:
        state = random_state()
    return " ".join(scramble_for(state))


def serve(connection):
    """Sends one scramble for each request. Runs in its own process, so that a window
    waiting for a scramble stays smooth; ends when the other side goes away."""
    try:
        while True:
            connection.recv()
            connection.send(wca_scramble())
    except (EOFError, OSError, KeyboardInterrupt):
        pass


class ScrambleSource:
    """Makes scrambles ahead of time in another process, so a program's window never stutters."""

    def __init__(self):
        self.connection = None

    def _start(self):
        self.connection, other_end = multiprocessing.Pipe()
        multiprocessing.Process(target=serve, args=(other_end,), daemon=True).start()
        other_end.close()
        self.connection.send(None)  # ask for the first one

    def get(self):
        """The next scramble, or None if it isn't ready yet."""
        try:
            if self.connection is None:
                self._start()
            if not self.connection.poll():
                return None
            scramble = self.connection.recv()
            self.connection.send(None)
            return scramble
        except (EOFError, OSError):
            self.connection = None  # the process is gone: start a new one next time
            return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("count", nargs="?", type=int, default=1, help="number of scrambles")
    for _ in range(parser.parse_args().count):
        print(wca_scramble(), flush=True)


if __name__ == "__main__":
    main()
