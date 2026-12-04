"""Cubidoo home window: starts every tool, and makes and solves scrambles.

  python main.py

Each tool opens in its own window (and its own process, so a busy camera tool never
freezes this window). Only one camera tool can run at a time: the camera can't be shared.
"""
import importlib.util
import subprocess
import sys
import time
import tkinter as tk
from concurrent.futures import ProcessPoolExecutor
from tkinter import messagebox

from cubidoo.apps.cube_timer import BG, CELL, DIM, GAP, GREEN, HEX, PANEL, RED, TEXT, net_stickers
from cubidoo.cube.model import parse_scramble
from cubidoo.cube.scrambler import ScrambleSource
from cubidoo.paths import COLOR_MODEL_PATH, FACE_MODEL_PATH, ROOT, SOLVER_TABLES_PATH
from cubidoo.vision.camera import MAX_BRIGHTNESS, MIN_BRIGHTNESS, load_brightness, save_brightness

ACCENT, ACCENT_HOVER = "#4f7cff", "#6f94ff"
BUTTON, BUTTON_HOVER, DISABLED = "#3a4252", "#4a5469", "#30353f"
FIELD = "#1a1e25"
UI = "Segoe UI" if sys.platform == "win32" else "Helvetica"
MONO = "Consolas" if sys.platform == "win32" else "Menlo"
TICK_MS = 150

# key, title, description, module, uses the camera
TOOLS = [
    ("scanner", "Face scanner", "Show the cube to the camera. Reads up to 3 faces at once and shows "
     "them as 3x3 color grids.", "cubidoo.apps.face_scanner", True),
    ("checker", "Scramble checker", "Get a WCA scramble, scramble your real cube, then show it to the "
     "camera to check you did it right.", "cubidoo.apps.scramble_check", True),
    ("copier", "Cube copier", "Show a scrambled cube: it's read and solved, then it follows you "
     "solving it move by move.", "cubidoo.apps.cube_copy", True),
    ("virtual", "Virtual cube", "A 3D cube you turn with the keyboard and spin with the mouse. Can "
     "start from the scramble on the right.", "cubidoo.apps.virtual_cube", False),
    ("timer", "Cube timer", "Speedcubing timer with WCA scrambles, averages (ao5, ao12) and your "
     "best times.", "cubidoo.apps.cube_timer", False),
]


# ---------------------------------------------------------------- solving (in a worker process)

def warm_up():
    """Load the solver tables ahead of time (built once, the very first time ever)."""
    from cubidoo.cube import solver
    solver.get_tables()


def solve_scramble(scramble):
    from cubidoo.cube import solver
    from cubidoo.cube.model import Cube
    cube = Cube()
    for move in parse_scramble(scramble):
        cube.apply(move)
    start = time.perf_counter()
    moves = solver.solve_cube(cube)
    return moves, time.perf_counter() - start


# ---------------------------------------------------------------- widgets

class FlatButton(tk.Label):
    """A button that looks the same on Windows and macOS (tk.Button ignores colors on macOS)."""

    def __init__(self, parent, text, command, primary=False):
        self.colors = (ACCENT, ACCENT_HOVER) if primary else (BUTTON, BUTTON_HOVER)
        super().__init__(parent, text=text, bg=self.colors[0], fg=TEXT, font=(UI, 11, "bold" if primary else ""),
                         padx=14, pady=7, cursor="hand2")
        self.command, self.enabled, self.hover = command, True, False
        self.bind("<Enter>", lambda e: self._hover(True))
        self.bind("<Leave>", lambda e: self._hover(False))
        self.bind("<Button-1>", lambda e: self.enabled and self.command())

    def _hover(self, on):
        self.hover = on
        self._paint()

    def _paint(self):
        if not self.enabled:
            self.config(bg=DISABLED, fg=DIM, cursor="")
        else:
            self.config(bg=self.colors[self.hover], fg=TEXT, cursor="hand2")

    def set(self, text=None, enabled=None):
        if text is not None:
            self.config(text=text)
        if enabled is not None:
            self.enabled = enabled
        self._paint()


class Toggle(tk.Label):
    """A checkbox that looks the same everywhere."""

    def __init__(self, parent, text, bg):
        super().__init__(parent, bg=bg, fg=TEXT, font=(UI, 11), cursor="hand2")
        self.text, self.value = text, False
        self.bind("<Button-1>", lambda e: self.flip())
        self._paint()

    def flip(self):
        self.value = not self.value
        self._paint()

    def _paint(self):
        self.config(text=("☑  " if self.value else "☐  ") + self.text)


# ---------------------------------------------------------------- app

class Home:
    def __init__(self, root):
        self.root = root
        self.procs = {}             # tool key -> running subprocess
        self.cards = {}             # tool key -> (status label, button)
        self.scrambles = ScrambleSource()
        self.waiting_for_scramble = False
        self.executor = ProcessPoolExecutor(max_workers=1)
        self.warming = self.executor.submit(warm_up)
        self.solving = None         # (future, scramble) while the solver works
        self.solution = ""
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.new_scramble()
        self.tick()

    # ------------------------------------------------------------ layout

    def _build(self):
        root = self.root
        root.title("Cubidoo")
        root.configure(bg=BG)
        root.geometry("1120x800")
        root.minsize(980, 740)

        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", padx=24, pady=(20, 8))
        tk.Label(header, text="Cubidoo", bg=BG, fg=TEXT, font=(UI, 28, "bold")).pack(side="left")
        tk.Label(header, text="read, scramble, check, time and solve a Rubik's cube", bg=BG, fg=DIM,
                 font=(UI, 13)).pack(side="left", padx=14, pady=(10, 0))

        self._build_settings(root)  # packed at the bottom first so it always stays visible

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=8)
        body.columnconfigure(0, weight=3, uniform="col")
        body.columnconfigure(1, weight=2, uniform="col")
        body.rowconfigure(0, weight=1)

        tools = tk.Frame(body, bg=BG)
        tools.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        for i, tool in enumerate(TOOLS):
            card = self._card(tools, *tool)
            card.grid(row=i // 2, column=i % 2, sticky="nsew", padx=6, pady=6)
        for i in range(2):
            tools.columnconfigure(i, weight=1, uniform="card")
        for i in range((len(TOOLS) + 1) // 2):
            tools.rowconfigure(i, weight=1, uniform="card")

        self._build_solver(body).grid(row=0, column=1, sticky="nsew")

    def _card(self, parent, key, title, description, module, camera):
        card = tk.Frame(parent, bg=PANEL, padx=18, pady=12)
        top = tk.Frame(card, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text=title, bg=PANEL, fg=TEXT, font=(UI, 16, "bold")).pack(side="left")
        if camera:
            tk.Label(top, text="CAMERA", bg="#3b4a6b", fg=TEXT, font=(UI, 9, "bold"), padx=6, pady=1).pack(
                side="left", padx=10)
        bottom = tk.Frame(card, bg=PANEL)
        bottom.pack(fill="x", side="bottom")  # before the text, so a long text can't push the button away
        text = tk.Label(card, text=description, bg=PANEL, fg=DIM, font=(UI, 11), justify="left", anchor="nw")
        text.pack(fill="both", expand=True, pady=(4, 6))
        text.bind("<Configure>", lambda e: text.config(wraplength=e.width - 4))
        button = FlatButton(bottom, "Open", lambda: self.toggle_tool(key), primary=True)
        button.pack(side="left")
        status = tk.Label(bottom, text="", bg=PANEL, fg=GREEN, font=(UI, 11))
        status.pack(side="left", padx=12)
        self.cards[key] = (status, button)
        return card

    def _build_solver(self, parent):
        panel = tk.Frame(parent, bg=PANEL, padx=18, pady=16)
        tk.Label(panel, text="Scramble & solve", bg=PANEL, fg=TEXT, font=(UI, 17, "bold")).pack(anchor="w")
        tk.Label(panel, text="Type or paste a scramble, or make a new WCA one. White on top, green in front.",
                 bg=PANEL, fg=DIM, font=(UI, 11), justify="left", wraplength=380).pack(anchor="w", pady=(4, 8))

        self.entry = tk.Text(panel, height=3, bg=FIELD, fg=TEXT, insertbackground=TEXT, font=(MONO, 13),
                             relief="flat", wrap="word", padx=8, pady=6, highlightthickness=1,
                             highlightbackground=FIELD, highlightcolor=ACCENT)
        self.entry.pack(fill="x")
        self.entry.bind("<KeyRelease>", lambda e: self.scramble_changed())
        self.entry.bind("<Return>", lambda e: (self.solve(), "break")[1])

        row = tk.Frame(panel, bg=PANEL)
        row.pack(fill="x", pady=10)
        self.new_button = FlatButton(row, "New scramble", self.new_scramble)
        self.new_button.pack(side="left")
        self.solve_button = FlatButton(row, "Solve", self.solve, primary=True)
        self.solve_button.pack(side="left", padx=8)
        self.virtual_button = FlatButton(row, "Open in virtual cube", self.open_in_virtual_cube)
        self.virtual_button.pack(side="left")

        width, height = 4 * 3 * CELL + 3 * GAP + 2, 3 * 3 * CELL + 2 * GAP + 2
        self.net = tk.Canvas(panel, width=width, height=height, bg=PANEL, highlightthickness=0)
        self.net.pack(pady=(4, 10))

        self.result = tk.Label(panel, text="", bg=FIELD, fg=TEXT, font=(MONO, 13), justify="left", anchor="nw",
                               padx=10, pady=8, height=4)
        self.result.pack(fill="x")
        self.result.bind("<Configure>", lambda e: self.result.config(wraplength=e.width - 24))
        row = tk.Frame(panel, bg=PANEL)
        row.pack(fill="x", pady=(8, 0))
        self.copy_button = FlatButton(row, "Copy solution", self.copy_solution)
        self.copy_button.pack(side="left")
        self.status = tk.Label(row, text="", bg=PANEL, fg=DIM, font=(UI, 11), justify="left", anchor="w")
        self.status.pack(side="left", padx=12, fill="x", expand=True)
        self.status.bind("<Configure>", lambda e: self.status.config(wraplength=e.width - 4))
        return panel

    def _build_settings(self, root):
        bar = tk.Frame(root, bg=PANEL, padx=24, pady=12)
        bar.pack(side="bottom", fill="x")
        left = tk.Frame(bar, bg=PANEL)
        left.pack(side="left", anchor="n")
        tk.Label(left, text="Camera tools", bg=PANEL, fg=TEXT, font=(UI, 12, "bold")).pack(anchor="w")
        self.classic = Toggle(left, "Classic detector instead of the trained face detector", PANEL)
        self.classic.pack(anchor="w", pady=(4, 0))
        self.hsv = Toggle(left, "HSV color rules instead of the color network", PANEL)
        self.hsv.pack(anchor="w")
        row = tk.Frame(left, bg=PANEL)
        row.pack(anchor="w", pady=(6, 0))
        tk.Label(row, text="Camera brightness", bg=PANEL, fg=TEXT, font=(UI, 11)).pack(side="left")
        FlatButton(row, "−", lambda: self.change_brightness(-1)).pack(side="left", padx=(10, 4))
        self.brightness = tk.Label(row, text="", bg=PANEL, fg=TEXT, font=(UI, 11), width=14)
        self.brightness.pack(side="left")
        FlatButton(row, "+", lambda: self.change_brightness(1)).pack(side="left", padx=4)
        self.show_brightness()

        right = tk.Frame(bar, bg=PANEL)
        right.pack(side="right", anchor="n")
        tk.Label(right, text="Models", bg=PANEL, fg=TEXT, font=(UI, 12, "bold")).pack(anchor="w")
        for line, ok in self.model_status():
            tk.Label(right, text=("✓  " if ok else "✗  ") + line, bg=PANEL, fg=GREEN if ok else RED,
                     font=(UI, 11)).pack(anchor="w")

    def change_brightness(self, step):
        """Saved for the camera tools (they read it when they start; - and + change it there too)."""
        level = max(MIN_BRIGHTNESS, min(MAX_BRIGHTNESS, load_brightness() + step))
        save_brightness(level)
        self.show_brightness()

    def show_brightness(self):
        level = load_brightness()
        text = "normal" if level == 0 else f"{level:+d} ({'darker' if level < 0 else 'brighter'})"
        self.brightness.config(text=text)

    @staticmethod
    def model_status():
        """(text, ok) lines about the trained models and the libraries they need."""
        has_torch = importlib.util.find_spec("torch") is not None
        has_yolo = importlib.util.find_spec("ultralytics") is not None
        train = "train with: python -m cubidoo.training.train"
        lines = []
        for name, path, ready in (("Face detector", FACE_MODEL_PATH, has_yolo), ("Color network", COLOR_MODEL_PATH,
                                                                                   has_torch)):
            if not path.exists():
                lines.append((f"{name}: no model yet ({train})", False))
            elif not ready:
                lines.append((f"{name}: library missing (pip install -r libraries.txt)", False))
            else:
                lines.append((f"{name}: {path.name}", True))
        return lines

    # ------------------------------------------------------------ tools

    def toggle_tool(self, key):
        if key in self.procs:
            self.procs.pop(key).terminate()
            self.refresh_tools()
            return
        _, title, _, module, camera = next(t for t in TOOLS if t[0] == key)
        args = []
        if camera:
            busy = [t[1] for t in TOOLS if t[4] and t[0] in self.procs]
            if busy:
                messagebox.showinfo("Cubidoo", f"Close the {busy[0].lower()} first: only one program can use "
                                    "the camera at a time.", parent=self.root)
                return
            args += ["--classic"] * self.classic.value + ["--hsv-colors"] * self.hsv.value
        self.launch(key, module, args)

    def launch(self, key, module, args):
        try:
            self.procs[key] = subprocess.Popen([sys.executable, "-m", module, *args], cwd=ROOT)
        except OSError as e:
            messagebox.showerror("Cubidoo", f"Could not start {module}:\n{e}", parent=self.root)
        self.refresh_tools()

    def refresh_tools(self):
        ended = [k for k, p in self.procs.items() if p.poll() is not None]
        for key in ended:
            del self.procs[key]  # its window was closed
        if ended:
            self.show_brightness()  # it may have been changed in the camera tool
        for key, (status, button) in self.cards.items():
            running = key in self.procs
            status.config(text="Running in its own window" if running else "")
            button.set("Close" if running else "Open")

    # ------------------------------------------------------------ scramble & solve

    def scramble_text(self):
        return " ".join(self.entry.get("1.0", "end").split())

    def set_scramble(self, scramble):
        self.entry.delete("1.0", "end")
        self.entry.insert("1.0", scramble)
        self.scramble_changed()

    def new_scramble(self):
        self.waiting_for_scramble = True
        self.new_button.set("Making scramble...", enabled=False)

    def scramble_changed(self):
        """Redraw the cube for the scramble being typed; forget an old solution."""
        self.net.delete("all")
        self.solution = ""
        self.result.config(text="")
        scramble = self.scramble_text()
        try:
            stickers = net_stickers(scramble) if scramble else []
        except ValueError as e:
            self.status.config(text=f"Not a valid scramble: {e}", fg=RED)
            self.entry.config(highlightbackground=RED)
            return False
        self.entry.config(highlightbackground=FIELD)
        self.status.config(text="", fg=DIM)
        for x, y, color in stickers:
            self.net.create_rectangle(x + 1, y + 1, x + CELL, y + CELL, fill=HEX[color], outline="#101010")
        return True

    def solve(self):
        scramble = self.scramble_text()
        if self.solving or not scramble or not self.scramble_changed():
            return
        self.solving = (self.executor.submit(solve_scramble, scramble), scramble)
        self.solve_button.set("Solving...", enabled=False)
        first_time = not SOLVER_TABLES_PATH.exists() and not self.warming.done()
        self.status.config(text="Building the solver tables - only the very first time, about a minute..."
                           if first_time else "Looking for a short solution...", fg=DIM)

    def finish_solve(self):
        future, scramble = self.solving
        self.solving = None
        self.solve_button.set("Solve", enabled=True)
        if scramble != self.scramble_text():
            return  # the scramble was changed while solving
        try:
            moves, seconds = future.result()
        except Exception as e:  # noqa: BLE001 - show any solver problem instead of crashing the window
            self.status.config(text=f"Could not solve: {e}", fg=RED)
            return
        self.solution = " ".join(moves)
        self.result.config(text=self.solution or "Already solved!")
        self.status.config(text=f"{len(moves)} moves, found in {seconds:.1f} s", fg=GREEN)

    def copy_solution(self):
        if self.solution:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.solution)
            self.status.config(text="Solution copied.", fg=GREEN)

    def open_in_virtual_cube(self):
        scramble = self.scramble_text()
        if not self.scramble_changed():
            return
        if "virtual" in self.procs:
            self.procs.pop("virtual").terminate()  # restart it with this scramble
        self.launch("virtual", "cubidoo.apps.virtual_cube", [scramble] if scramble else [])

    # ------------------------------------------------------------ loop

    def tick(self):
        if self.waiting_for_scramble:
            scramble = self.scrambles.get()
            if scramble:
                self.waiting_for_scramble = False
                self.new_button.set("New scramble", enabled=True)
                self.set_scramble(scramble)
        if self.solving and self.solving[0].done():
            self.finish_solve()
        self.refresh_tools()
        self.root.after(TICK_MS, self.tick)

    def close(self):
        if self.procs:
            names = ", ".join(t[1].lower() for t in TOOLS if t[0] in self.procs)
            if not messagebox.askyesno("Cubidoo", f"This also closes the {names}. Close everything?",
                                       parent=self.root):
                return
        for proc in self.procs.values():
            proc.terminate()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    Home(root)
    root.mainloop()


if __name__ == "__main__":
    main()
