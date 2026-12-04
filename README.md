# Cubidoo
Interactive Rubik's cube helper made with Computer Vision: read the cube with a camera, get WCA
scrambles, check your scramble, time your solves and solve any cube.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r libraries.txt
.venv/bin/python main.py
```

On Windows use `.venv\Scripts\python main.py`. This opens the **home window**, which starts every tool:

| Tool | What it does |
|---|---|
| **Face scanner** (camera) | Reads up to 3 cube faces at once, as one cube, and shows them as 3x3 color grids |
| **Scramble checker** (camera) | Gives a WCA scramble, then checks with the camera that you did it right |
| **Cube copier** (camera) | Reads a real cube, solves it and follows you solving it |
| **Virtual cube** | 3D cube to turn with the keyboard and spin with the mouse |
| **Cube timer** | Speedcubing timer with WCA scrambles, averages and records |
| **Scramble & solve** (in the home window) | Make a WCA scramble or type one, see it drawn, solve it |

Each tool opens in its own window. You can also start one directly, e.g.
`python -m cubidoo.apps.face_scanner` (add `--classic` / `--hsv-colors` to compare with the
non-AI detector and color rules, or `--separate-faces` / key `c` to compare with reading every face
on its own).

**Camera brightness:** if the picture is too bright (white and yellow stickers washed out), press
`-` in any camera tool to make it darker, `+` to make it brighter, or use the buttons in the home
window. It uses the camera's own exposure where the camera allows it, and otherwise darkens the
picture. The setting is remembered (`camera_settings.json`); `--brightness N` sets it for one run.

## Reading the faces as one cube

Faces seen together belong to the same cube, and where two faces meet they share pieces: the
stickers along the shared edge are the two sides of one edge or corner piece. The camera tools
find which faces touch (drawn as white edges), put every sticker on its piece, and pick the colors
that are most likely *and* make real pieces: no edge is white and yellow, no corner has red next
to orange, a corner's colors always go around it the same way, and no piece is there twice. So a
sticker that is hard to see (shadow, glare, a finger) gets its color from the rest of its piece:
of a corner seen from three sides, two clear stickers decide the third. Stickers fixed this way get
a white ring. This assumes the standard color scheme (white opposite yellow, green opposite blue,
red opposite orange).

On synthetic test images with two or three faces in view, this cut wrong stickers by about a
fifth (131 -> 104 with the color network, 576 -> 506 with the HSV rules). It fixed far more
stickers than it broke (29 vs 2, and 80 vs 10). Stickers whose piece shows only one side can't be
checked this way; the vote over several frames still helps there.

## Copying and solving a real cube

The cube copier reads your scrambled cube, gives you its solution and follows you while you solve
it in front of the camera.

1. **Scan.** The virtual cube starts gray, and each face fades in to its colors as the camera
   reads it. Hold the cube with a corner toward the camera, then turn it to show the opposite
   corner. The copy is worked out piece by piece, not sticker by sticker: the 8 corners and 12
   edges, each with all its stickers together, that best fit everything the camera saw, taking for
   granted that the cube can be solved. So a sticker that was hard to read gets its color from its
   piece, and a piece seen only partly is worked out from the pieces that are left. Once five
   faces are read, the sixth follows from them. Finding that cube takes a few milliseconds:
   scipy's assignment solver lists piece arrangements cheapest first, and the first ones that keep
   to the rules win.
2. **Decide.** When the copy has stayed the same for 1.5 seconds (or you press Enter), it is
   decided and no longer changes. You get the scramble that makes it and its solution.
3. **Follow.** Solve the cube in front of the camera. Each move is also named by its face's
   color ("R - red face clockwise"), so it doesn't matter how you hold the cube. Every turn is
   checked: the app moves on when you do the next move, tells you how to undo a wrong turn, works
   out a new solution if you get further off, and reads the cube again if it lost track (several
   turns out of view). A turn counts once two faces, or two frames, agree on it, so a misread
   frame doesn't count.

On synthetic camera images through the real models, 10 of 10 cubes were read right and followed
to solved, at about 6 frames per move (a fifth of a second).

## Project layout

```
main.py                  start here: the home window
cubidoo/
  cube/                  the cube itself, no camera or windows
    model.py             cube state and moves in standard notation
    solver.py            two-phase (Kociemba) solver
    scrambler.py         WCA random-state scrambles
    stickers.py          the cube as 54 stickers: fast moves for checking and following turns
  vision/                seeing the cube
    face_detector.py     classic detector (contours) + shared face geometry
    yolo_detector.py     trained face detector (YOLO pose: faces + 9 sticker centers)
    color_detector.py    HSV color rules, and the switch to the color network
    color_net.py         trained color network (reads a whole face at once)
    cube_reader.py       reads the faces in view as one cube: fixes colors that make impossible pieces
    face_tracker.py      follows several faces from frame to frame, votes on colors
    camera.py            opening the camera, choosing detector and colors
    display.py           drawing the faces and grids
  apps/                  the programs: home (main window), face_scanner, scramble_check,
                         cube_copy, virtual_cube, cube_timer
  training/              synthetic training data and model training
  paths.py               where models, data and saved times are kept
models/                  trained models (in git)
tests/                   tests that need no camera
tools/                   small helpers (key_check.py: keyboard debugging on Windows)
```

## Tests

```bash
.venv/bin/python -m tests.test_solver
.venv/bin/python -m tests.test_scrambler
.venv/bin/python -m tests.test_cube_timer
.venv/bin/python -m tests.test_scramble_check
.venv/bin/python -m tests.test_cube_reader
.venv/bin/python -m tests.test_cube_copy
```

## Trained models

Both models are trained only on synthetic images rendered from the virtual cube (random scrambles,
poses, lighting, cast shadows, warm/cool light, backgrounds, blur, glare, fingers), so no manual
labelling is needed.

- **Face detector** (`models/cube_pose.pt`): a YOLO pose model that finds every cube face in view
  and its 9 sticker centers.
- **Color network** (`models/color_net.pt`): a small CNN that reads all 9 colors of a face at once.
  Because it sees the whole face, it can tell a white sticker in shadow from a yellow one, which
  per-sticker HSV rules can't.

```bash
.venv/bin/python -m cubidoo.training.synth_data --preview 12   # look at some training images
.venv/bin/python -m cubidoo.training.train                     # generate data + train both models
```

Training does the color network first (~10-20 min), then the face detector (~30-60 min on a GPU,
much longer on CPU only). `--skip-colors` / `--skip-detector` train only one of them. To make it
work better in your room, put photos of your surroundings **without a cube** in `backgrounds/`,
delete `datasets/` and train again.

### Training on another computer (e.g. Windows with an NVIDIA GPU)

First time:

```bat
git clone https://github.com/octavh/cubidoo.git
cd cubidoo
python -m venv .venv
.venv\Scripts\pip install -r libraries.txt
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --force-reinstall
```

Then (also when retraining later - start with `git pull`):

```bat
git pull
.venv\Scripts\python -m cubidoo.training.train
git add models/cube_pose.pt models/color_net.pt
git commit -m "Retrain face detector and color network"
git push
```

The `torch` line installs the NVIDIA (CUDA) version of PyTorch; skip it on a Mac. If it fails,
get the right command for your CUDA version at https://pytorch.org/get-started/locally/. The script
prints which device it trains on - it should say "NVIDIA GPU", not "CPU". Everyone else then
gets the models with `git pull`.
