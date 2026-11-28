# Cubidoo
Interactive Cube detector made with Computer Vision

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r libraries.txt
.venv/bin/python main.py
```

`main.py` picks up the trained models in `models/` automatically:

- `cube_pose.pt` - YOLO face detector (otherwise the classic contour-based detector; `--classic` forces it)
- `color_net.pt` - color network (otherwise the HSV color rules; `--hsv-colors` forces them)

## Trained models

Both models are trained only on synthetic images rendered from the virtual cube (random scrambles,
poses, lighting, cast shadows, warm/cool light, backgrounds, blur, glare, fingers), so no manual
labelling is needed.

- **Face detector**: a YOLO pose model that finds each cube face and its 9 sticker centers.
- **Color network**: a small CNN that reads all 9 colors of a face at once. Because it sees the
  whole face, it can tell a white sticker in shadow from a yellow one, which per-sticker HSV
  rules can't.

```bash
.venv/bin/python synth_data.py --preview 12   # look at some training images
.venv/bin/python train_detector.py            # generate data + train both models
```

`train_detector.py` trains the color network first (~10-20 min), then the face detector (~30-60 min
on a GPU, much longer on CPU only). `--skip-colors` / `--skip-detector` train only one of them.
To make it work better in your room, put photos of your surroundings **without a cube** in
`backgrounds/`, delete `datasets/` and train again.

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
.venv\Scripts\python train_detector.py
git add models/cube_pose.pt models/color_net.pt
git commit -m "Retrain face detector and color network"
git push
```

The `torch` line installs the NVIDIA (CUDA) version of PyTorch; skip it on a Mac. If it fails,
get the right command for your CUDA version at https://pytorch.org/get-started/locally/. The script
prints which device it trains on - it should say "NVIDIA GPU", not "CPU". Everyone else then
gets the models with `git pull`.
