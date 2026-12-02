"""Tests for the parts of cube_timer.py that don't need a window.

  python -m tests.test_cube_timer
"""
import tempfile
from collections import Counter
from pathlib import Path

from cubidoo.apps import cube_timer as t


def solve(centis, penalty=""):
    return {"centis": centis, "penalty": penalty, "scramble": "R U", "date": ""}


def test_format():
    for centis, text in [(0, "0.00"), (7, "0.07"), (1234, "12.34"), (5999, "59.99"), (6000, "1:00.00"),
                         (6001, "1:00.01"), (72345, "12:03.45"), (None, "DNF")]:
        assert t.format_time(centis) == text, (centis, t.format_time(centis))
    assert t.format_solve(solve(1234)) == "12.34"
    assert t.format_solve(solve(1234, "+2")) == "14.34+"
    assert t.format_solve(solve(1234, "DNF")) == "DNF(12.34)"


def test_averages():
    assert t.average([1000, 1100, 1200, 1300, 9000]) == 1200
    assert t.average([1000, 1100, 1200, 1300, None]) == 1200  # one DNF is the worst time
    assert t.average([1000, 1100, 1200, None, None]) is None
    assert t.average([1, 2, 3, 5, 9]) == 3       # 3.33
    assert t.average([0, 1, 1, 3, 9]) == 2       # 1.67
    assert t.rounded_mean([1, 2]) == 2           # 1.5
    assert t.summary([]) == [("solves", "0/0"), ("best", "-"), ("mean", "-"), ("ao5", "-"), ("ao12", "-")]
    solves = [solve(5000), solve(1000), solve(1100, "+2"), solve(1200), solve(1300), solve(900, "DNF")]
    # the last five: 10.00, 13.00, 12.00, 13.00, DNF
    assert dict(t.summary(solves)) == {"solves": "5/6", "best": "10.00", "mean": "19.60", "ao5": "12.67", "ao12": "-"}


def test_record():
    for solves, expected in [
            ([], False),
            ([solve(1000)], False),                                # nothing to beat yet
            ([solve(1000), solve(999)], True),
            ([solve(1000), solve(1000)], False),                   # equal is not better
            ([solve(1000), solve(900), solve(950)], False),        # only the last solve counts
            ([solve(1000), solve(900, "+2")], False),              # 11.00
            ([solve(1000, "+2"), solve(1100)], True),              # 12.00 before
            ([solve(1000), solve(500, "DNF")], False),
            ([solve(500, "DNF"), solve(1000)], False),             # no valid time to beat
            ([solve(500, "DNF"), solve(1000), solve(900)], True)]:
        assert t.is_record(solves) == expected, solves


def test_drawing():
    def colors(scramble):
        net = t.net_stickers(scramble)
        assert len({(x, y) for x, y, _ in net}) == 54
        assert set(Counter(c for _, _, c in net).values()) == {9}
        rows = {}
        for x, y, color in net:
            rows.setdefault(y, {})[x] = color
        # one letter per sticker, row by row from the top, left to right
        return ["".join(rows[y][x][0] for x in sorted(rows[y])) for y in sorted(rows)]

    assert colors("") == ["www"] * 3 + ["ooogggrrrbbb"] * 3 + ["yyy"] * 3
    # worked out by hand: R moves the right column, F -> U -> B -> D -> F
    assert colors("R") == ["wwg"] * 3 + ["oooggyrrrwbb"] * 3 + ["yyb"] * 3
    # U moves the top rows, F -> L -> B -> R -> F
    assert colors("U") == ["www"] * 3 + ["gggrrrbbbooo"] + ["ooogggrrrbbb"] * 2 + ["yyy"] * 3
    # F: bottom row of U -> left column of R -> top row of D -> right column of L -> U
    assert colors("F") == ["www", "www", "ooo"] + ["ooygggwrrbbb"] * 3 + ["rrr", "yyy", "yyy"]


def test_saving():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "solves.json"
        assert t.load_solves(path) == []
        solves = [solve(1234), solve(1500, "+2"), solve(900, "DNF")]
        t.save_solves(path, solves)
        assert t.load_solves(path) == solves
        assert [p.name for p in Path(folder).iterdir()] == ["solves.json"]
        for bad in ("", "{", "{}", "[1]", '[{"centis": "12"}]', '[{"centis": 5, "penalty": "?", "scramble": ""}]'):
            path.write_text(bad)
            before = set(Path(folder).iterdir())
            assert t.load_solves(path) == [] and not path.exists()
            backup, = set(Path(folder).iterdir()) - before
            assert backup.read_text() == bad, "damaged file was not kept"


def main():
    for test in (test_format, test_averages, test_record, test_drawing, test_saving):
        test()
        print("ok:", test.__name__)


if __name__ == "__main__":
    main()
