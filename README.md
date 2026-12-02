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
| **Face scanner** (camera) | Reads up to 3 cube faces at once and shows them as 3x3 color grids |
| **Scramble checker** (camera) | Gives a WCA scramble, then checks with the camera that you did it right |
| **Virtual cube** | 3D cube to turn with the keyboard and spin with the mouse |
| **Cube timer** | Speedcubing timer with WCA scrambles, averages and records |
| **Scramble & solve** (in the home window) | Make a WCA scramble or type one, see it drawn, solve it |

Each tool opens in its own window. You can also start one directly, e.g.
`python -m cubidoo.apps.face_scanner` (add `--classic` / `--hsv-colors` to compare with the
non-AI detector and color rules).

## Project layout

```
main.py                  start here: the home window
cubidoo/
  cube/                  the cube itself, no camera or windows
    model.py             cube state and moves in standard notation
    solver.py            two-phase (Kociemba) solver
    scrambler.py         WCA random-state scrambles
  vision/                seeing the cube
    face_detector.py     classic detector (contours) + shared face geometry
    yolo_detector.py     trained face detector (YOLO pose: faces + 9 sticker centers)
    color_detector.py    HSV color rules, and the switch to the color network
    color_net.py         trained color network (reads a whole face at once)
    face_tracker.py      follows several faces from frame to frame, votes on colors
    camera.py            opening the camera, choosing detector and colors
    display.py           drawing the faces and grids
  apps/                  the programs: home (main window), face_scanner, scramble_check,
                         virtual_cube, cube_timer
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
