"""Speedcubing timer with WCA scrambles and a flat drawing of the scrambled cube.

  python cube_timer.py

Scramble your cube (white on top, green in front) and check it against the drawing. Then:
  hold space      the time turns red, then green when you can let go
  let go          starts the timer
  any key         stops it, saves the time and shows the next scramble
  Esc             while holding space: don't start after all
The last time is shown in red if it is a new record.
The buttons change the time selected in the list, or the last one if none is selected.
Times are kept in timer_solves.json.
"""
import json
import multiprocessing
import os
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox

import scrambler
from display import DISPLAY_BGR
from solver import FACE_NORMALS
from virtual_cube import Cube, parse_scramble

SOLVES_PATH = Path(__file__).parent / "timer_solves.json"
HOLD_TIME = 0.3         # seconds space must be held before the timer can start
RELEASE_DELAY_MS = 15   # on some systems a held key sends release + press pairs; see on_release
TICK_MS = 15

BG, PANEL, TEXT, DIM = "#20242c", "#2a2f3a", "#f0f0f0", "#9aa3b2"
RED, GREEN = "#ff5a5a", "#4fd675"
CELL = 22               # sticker size in the drawing
GAP = 6                 # space between faces
# (column, row) of each face in the unfolded cube
NET = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
HEX = {name: "#%02x%02x%02x" % bgr[::-1] for name, bgr in DISPLAY_BGR.items()}


# ---------------------------------------------------------------- times (in 1/100 s)

def format_time(centis):
    if centis is None:
        return "DNF"
    minutes, rest = divmod(centis, 6000)
    return f"{minutes}:{rest / 100:05.2f}" if minutes else f"{rest / 100:.2f}"


def result(solve):
    """Time that counts, or None for a DNF."""
    if solve["penalty"] == "DNF":
        return None
    return solve["centis"] + (200 if solve["penalty"] == "+2" else 0)


def format_solve(solve):
    if solve["penalty"] == "DNF":
        return f"DNF({format_time(solve['centis'])})"
    return format_time(result(solve)) + ("+" if solve["penalty"] == "+2" else "")


def rounded_mean(times):
    return (2 * sum(times) + len(times)) // (2 * len(times))  # nearest 1/100, halves up


def average(results):
    """WCA average: without the best and the worst time. A DNF counts as the worst, so
    two of them make the average a DNF (None)."""
    ordered = sorted(results, key=lambda r: (r is None, r))
    middle = ordered[1:-1]
    return None if None in middle else rounded_mean(middle)


def is_record(solves):
    """Whether the last solve beats every earlier one. The first time is not a record yet."""
    *earlier, last = [result(s) for s in solves] or [None]
    earlier = [r for r in earlier if r is not None]
    return last is not None and bool(earlier) and last < min(earlier)


def summary(solves):
    """Lines of (name, value) for the statistics panel."""
    results = [result(s) for s in solves]
    good = [r for r in results if r is not None]
    return [("solves", f"{len(good)}/{len(solves)}"),
            ("best", format_time(min(good)) if good else "-"),
            ("mean", format_time(rounded_mean(good)) if good else "-"),
            *((f"ao{n}", format_time(average(results[-n:])) if len(results) >= n else "-") for n in (5, 12))]


# ---------------------------------------------------------------- saved solves

def _valid(solve):
    return (type(solve["centis"]) is int and solve["centis"] >= 0 and solve["penalty"] in ("", "+2", "DNF")
            and isinstance(solve["scramble"], str))


def load_solves(path):
    if not path.exists():
        return []
    try:
        solves = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(solves, list) and all(_valid(s) for s in solves):
            return solves
    except (ValueError, KeyError, TypeError):
        pass
    # Unreadable: keep it under another name, never overwrite somebody's times.
    backup = path.with_name(f"{path.stem}.damaged-{datetime.now():%Y%m%d-%H%M%S-%f}.json")
    os.replace(path, backup)
    return []


def save_solves(path, solves):
    part = path.with_name(path.name + ".part")  # a crash while writing can't damage the real file
    part.write_text(json.dumps(solves, indent=1), encoding="utf-8")
    os.replace(part, path)


# ---------------------------------------------------------------- scrambles and drawing

class ScrambleSource:
    """Makes scrambles ahead of time in another process, so the timer never stutters."""

    def __init__(self):
        self.connection = None

    def _start(self):
        self.connection, other_end = multiprocessing.Pipe()
        multiprocessing.Process(target=scrambler.serve, args=(other_end,), daemon=True).start()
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


def net_stickers(scramble):
    """(x, y, color name) of the 54 stickers of the unfolded scrambled cube, in pixels."""
    cube = Cube()
    for move in parse_scramble(scramble):
        cube.apply(move)
    return [(NET[f][0] * (3 * CELL + GAP) + k % 3 * CELL, NET[f][1] * (3 * CELL + GAP) + k // 3 * CELL, color)
            for f, normal in FACE_NORMALS.items() for k, color in enumerate(cube.face(normal))]


# ---------------------------------------------------------------- app

class TimerApp:
    def __init__(self, root, path=SOLVES_PATH, scrambles=None):
        self.root, self.path = root, path
        self.scrambles = scrambles or ScrambleSource()
        self.solves = load_solves(path)
        self.scramble = None
        self.state = "idle"          # idle -> holding -> running -> idle
        self.started = 0.0           # when the current hold or solve began
        self.space_down = False
        self.pending_release = None  # (after id, when space was let go)
        self._build()
        self.refresh()
        self.show_last()
        root.bind("<KeyPress>", self.on_press)
        root.bind("<KeyRelease>", self.on_release)
        root.bind("<FocusOut>", self.on_focus_out)
        self.tick()

    def _build(self):
        root = self.root
        root.title("Cube timer")
        root.configure(bg=BG)
        root.geometry("1000x640")
        root.minsize(820, 560)

        self.scramble_label = tk.Label(root, bg=PANEL, fg=TEXT, font=("Consolas", 18), pady=14)
        self.scramble_label.pack(side="top", fill="x")
        self.scramble_label.bind("<Configure>", lambda e: self.scramble_label.config(wraplength=e.width - 40))

        side = tk.Frame(root, bg=PANEL, width=210)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        self.stats_label = tk.Label(side, bg=PANEL, fg=TEXT, font=("Consolas", 12), justify="left", anchor="w")
        self.stats_label.pack(fill="x", padx=14, pady=10)
        buttons = tk.Frame(side, bg=PANEL)
        buttons.pack(side="bottom", fill="x", padx=10, pady=10)
        for i, (text, command) in enumerate([("+2", lambda: self.toggle_penalty("+2")),
                                             ("DNF", lambda: self.toggle_penalty("DNF")),
                                             ("Delete", self.delete)]):
            self._button(buttons, text, command).grid(row=0, column=i, sticky="ew", padx=2)
            buttons.columnconfigure(i, weight=1)
        frame = tk.Frame(side, bg=PANEL)
        frame.pack(fill="both", expand=True, padx=12)
        bar = tk.Scrollbar(frame, takefocus=0)
        bar.pack(side="right", fill="y")
        self.listbox = tk.Listbox(frame, bg=PANEL, fg=TEXT, font=("Consolas", 12), bd=0, highlightthickness=0,
                                  selectbackground="#46506a", activestyle="none", takefocus=0,
                                  exportselection=False, yscrollcommand=bar.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        bar.config(command=self.listbox.yview)
        # Keys always belong to the timer, so clicking the list must not take them away.
        self.listbox.bind("<<ListboxSelect>>", lambda e: root.focus_set())
        self.listbox.bind("<ButtonRelease-1>", lambda e: root.focus_set())

        main = tk.Frame(root, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        bottom = tk.Frame(main, bg=BG)
        bottom.pack(side="bottom", fill="x", padx=16, pady=14)
        width, height = 4 * 3 * CELL + 3 * GAP + 2, 3 * 3 * CELL + 2 * GAP + 2
        self.net = tk.Canvas(bottom, width=width, height=height, bg=BG, highlightthickness=0)
        self.net.pack(side="right")
        left = tk.Frame(bottom, bg=BG)
        left.pack(side="left", anchor="s")
        self.hint = tk.Label(left, bg=BG, fg=DIM, font=("Segoe UI", 11), justify="left", anchor="w",
                             text="Hold space until green, let go to start.\nAny key stops.")
        self.hint.pack(anchor="w", pady=8)
        self._button(left, "Next scramble", self.skip).pack(anchor="w")
        self.time_label = tk.Label(main, bg=BG, fg=TEXT, font=("Consolas", 88, "bold"), text="0.00")
        self.time_label.pack(expand=True)

    def _button(self, parent, text, command):
        def run():
            command()
            self.root.focus_set()
        # takefocus=0: otherwise space would press the button instead of starting the timer
        return tk.Button(parent, text=text, command=run, takefocus=0, bg="#3a4252", fg=TEXT, bd=0, padx=8, pady=5,
                         activebackground="#4a5469", activeforeground=TEXT, font=("Segoe UI", 10))

    # ------------------------------------------------------------ display

    def tick(self):
        if self.scramble is None:
            self.scramble = self.scrambles.get()
            if self.scramble:
                self.show_scramble()
        now = time.perf_counter()
        if self.state == "holding":
            self.time_label.config(fg=GREEN if now - self.started >= HOLD_TIME else RED)
        elif self.state == "running":
            self.time_label.config(text=format_time(int((now - self.started) * 100)))
        self.root.after(TICK_MS, self.tick)

    def show_scramble(self):
        self.scramble_label.config(text=self.scramble or "Preparing a scramble...")
        self.net.delete("all")
        if self.scramble:
            for x, y, color in net_stickers(self.scramble):
                self.net.create_rectangle(x + 1, y + 1, x + CELL, y + CELL, fill=HEX[color], outline="#101010")

    def refresh(self):
        self.stats_label.config(text="\n".join(f"{name:<7}{value:>10}" for name, value in summary(self.solves)))
        self.listbox.delete(0, "end")
        for i in range(len(self.solves), 0, -1):  # newest first
            self.listbox.insert("end", f"{i:>3}. {format_solve(self.solves[i - 1])}")
        if is_record(self.solves):
            self.listbox.itemconfig(0, fg=RED, selectforeground=RED)
        self.show_scramble()

    def show_last(self):
        self.time_label.config(text=format_solve(self.solves[-1]) if self.solves else "0.00",
                               fg=RED if is_record(self.solves) else TEXT)

    def save(self):
        try:
            save_solves(self.path, self.solves)
        except OSError as e:
            messagebox.showerror("Cube timer", f"Your times could not be saved:\n{e}", parent=self.root)

    # ------------------------------------------------------------ keys

    def on_press(self, event):
        now = time.perf_counter()
        space = event.keysym == "space"
        if space and self.pending_release:  # the key is still held, it was only repeating
            self.root.after_cancel(self.pending_release[0])
            self.pending_release = None
            return
        if space and self.space_down:
            return  # held keys keep sending presses
        self.space_down = self.space_down or space
        if self.state == "running":
            self.stop(now)
        elif self.state == "holding":
            if event.keysym == "Escape":
                self.cancel_hold()
        elif space and self.scramble:
            self.state, self.started = "holding", now
            self.time_label.config(text="0.00", fg=RED)

    def on_release(self, event):
        # Wait a moment before believing it: if a press follows right away, the key is still down.
        if event.keysym == "space" and self.space_down and not self.pending_release:
            now = time.perf_counter()
            self.pending_release = (self.root.after(RELEASE_DELAY_MS, self.released), now)

    def released(self):
        _, when = self.pending_release
        self.pending_release = None
        self.space_down = False
        if self.state != "holding":
            return
        if when - self.started >= HOLD_TIME:
            self.state, self.started = "running", when
            self.time_label.config(fg=TEXT)
        else:
            self.cancel_hold()

    def on_focus_out(self, event):
        """Another window was chosen: its key releases don't reach us. A running solve goes on."""
        if event.widget is not self.root:
            return
        if self.pending_release:
            self.root.after_cancel(self.pending_release[0])
            self.pending_release = None
        self.space_down = False
        if self.state == "holding":
            self.cancel_hold()

    def cancel_hold(self):
        self.state = "idle"
        self.show_last()

    # ------------------------------------------------------------ solves

    def stop(self, now):
        self.state = "idle"
        self.solves.append({"centis": int((now - self.started) * 100), "penalty": "", "scramble": self.scramble,
                            "date": datetime.now().isoformat(timespec="seconds")})  # cut to 1/100 s like the WCA does
        self.scramble = self.scrambles.get()
        self.show_last()
        self.refresh()
        self.save()

    def skip(self):
        if self.state == "idle":
            self.scramble = self.scrambles.get()
            self.show_scramble()

    def selected(self):
        """Index of the selected solve, else the last one, else None."""
        chosen = self.listbox.curselection()
        return len(self.solves) - 1 - (chosen[0] if chosen else 0) if self.solves else None

    def toggle_penalty(self, penalty):
        index = self.selected()
        if self.state != "idle" or index is None:
            return
        solve = self.solves[index]
        solve["penalty"] = "" if solve["penalty"] == penalty else penalty
        self.after_change()

    def delete(self):
        index = self.selected()
        if self.state != "idle" or index is None:
            return
        question = f"Delete solve {index + 1} ({format_solve(self.solves[index])})?"
        if messagebox.askyesno("Cube timer", question, parent=self.root):
            del self.solves[index]
            self.after_change()

    def after_change(self):
        self.refresh()
        self.show_last()
        self.save()


def main():
    root = tk.Tk()
    TimerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
