"""Train both models on synthetic data - one command does everything:

  1. color network  -> models/color_net.pt   (reads sticker colors, robust to shadows; ~10-20 min)
  2. face detector  -> models/cube_pose.pt   (finds faces + sticker centers; ~30-60 min on a GPU)

    python -m cubidoo.training.train                    # generate data (if missing) and train both
    python -m cubidoo.training.train --skip-detector    # only the color network
    python -m cubidoo.training.train --skip-colors      # only the face detector

Training data is generated into datasets/ the first time; delete that folder to
regenerate it (e.g. after adding photos to backgrounds/). main.py picks up the
models automatically.
"""
import argparse
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cubidoo.vision.color_detector import COLOR_NAMES
from cubidoo.vision.color_net import COLOR_MODEL_PATH, ColorNet, to_tensor
from cubidoo.vision.face_detector import FACE_CROP
from cubidoo.training.synth_data import generate, generate_color_dataset
from cubidoo.paths import DATASETS_DIR, MODELS_DIR, RUNS_DIR
from cubidoo.vision.yolo_detector import MODEL_PATH



def pick_device():
    if torch.cuda.is_available():
        print(f"Training on NVIDIA GPU: {torch.cuda.get_device_name(0)}")
        return 0
    if torch.backends.mps.is_available():
        print("Training on Apple GPU (MPS)")
        return "mps"
    print("WARNING: no GPU found, training on CPU (this takes many hours). If this computer has an "
          "NVIDIA GPU, install the CUDA version of PyTorch - see README.")
    return "cpu"


# ---------------------------------------------------------------- color network

def augment(x, y):
    """Lighting changes that must not change the colors: dimming, uneven light,
    shadow edges, white balance, gamma, noise. Plus rotations/flips of image and
    labels together. x: (B, 3, S, S) in 0..1, y: (B, 9)."""
    b, _, s, _ = x.shape
    dev = x.device

    k = random.randint(0, 3)
    x = torch.rot90(x, k, (2, 3))
    y = torch.rot90(y.view(b, 3, 3), k, (1, 2)).reshape(b, 9)
    if random.random() < 0.5:
        x = x.flip(3)
        y = y.view(b, 3, 3).flip(2).reshape(b, 9)

    def rand(*shape, lo=0.0, hi=1.0):
        return torch.rand(*shape, device=dev) * (hi - lo) + lo

    coords = (torch.arange(s, device=dev) + 0.5) / s * 2 - 1                # -1..1 across the face
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    angle = rand(b, 1, 1, hi=2 * math.pi)
    along = xx * torch.cos(angle) + yy * torch.sin(angle)                    # (B, S, S)

    ramp = 1 - rand(b, 1, 1, hi=0.6) * (along + 1) / 2                       # light falling off to one side
    edge = torch.sigmoid((along - rand(b, 1, 1, lo=-0.8, hi=0.8)) / rand(b, 1, 1, lo=0.02, hi=0.3))
    shadow_on = (torch.rand(b, 1, 1, device=dev) < 0.35).float()
    shadow = 1 - shadow_on * rand(b, 1, 1, lo=0.3, hi=0.6) * edge            # sharp-ish shadow edge
    x = x * (ramp * shadow).unsqueeze(1)

    x = x * torch.exp(rand(b, 1, 1, 1, lo=-0.7, hi=0.35))                   # overall exposure
    x = x * torch.exp(torch.randn(b, 3, 1, 1, device=dev) * 0.1)            # white balance
    x = x.clamp(1e-4, 1) ** torch.exp(rand(b, 1, 1, 1, lo=-0.3, hi=0.3))    # gamma
    x = x + torch.randn_like(x) * rand(b, 1, 1, 1, hi=0.04)                 # sensor noise
    return x.clamp(0, 1), y


@torch.no_grad()
def evaluate(model, x_all, y_all, device, augmented=False, batch=512):
    model.eval()
    torch.manual_seed(0)
    random.seed(0)
    sticker_ok = face_ok = 0
    for i in range(0, len(x_all), batch):
        x = to_tensor(x_all[i:i + batch]).to(device)
        y = torch.as_tensor(y_all[i:i + batch]).to(device)
        if augmented:
            x, y = augment(x, y)
        pred = model(x).argmax(-1)
        sticker_ok += (pred == y).sum().item()
        face_ok += (pred == y).all(1).sum().item()
    model.train()
    return sticker_ok / (9 * len(x_all)), face_ok / len(x_all)


def train_color_net(args, device):
    data = Path(args.color_data)
    if not (data / "val.npz").exists():
        print("Generating color training data ...")
        generate_color_dataset(data, args.color_train, args.color_val, FACE_CROP, args.workers)
    train, val = np.load(data / "train.npz"), np.load(data / "val.npz")
    x_train, y_train = train["x"], train["y"]
    x_val, y_val = val["x"], val["y"]
    print(f"Color network: {len(x_train)} training faces, {len(x_val)} validation faces")

    torch_device = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
    model = ColorNet().to(torch_device)
    steps_per_epoch = math.ceil(len(x_train) / args.color_batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3,
                                                    total_steps=args.color_epochs * steps_per_epoch)
    best = -1.0
    for epoch in range(args.color_epochs):
        start, total_loss = time.time(), 0.0
        order = np.random.permutation(len(x_train))
        for step in range(steps_per_epoch):
            idx = np.sort(order[step * args.color_batch:(step + 1) * args.color_batch])
            x = to_tensor(x_train[idx]).to(torch_device)
            y = torch.as_tensor(y_train[idx]).to(torch_device)
            x, y = augment(x, y)
            loss = F.cross_entropy(model(x).reshape(-1, len(COLOR_NAMES)), y.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        sticker_acc, face_acc = evaluate(model, x_val, y_val, torch_device)
        hard_sticker, hard_face = evaluate(model, x_val, y_val, torch_device, augmented=True)
        print(f"color epoch {epoch + 1}/{args.color_epochs}  loss {total_loss / steps_per_epoch:.3f}  "
              f"val stickers {sticker_acc:.1%} faces {face_acc:.1%}  |  extra shadows: stickers "
              f"{hard_sticker:.1%} faces {hard_face:.1%}  ({time.time() - start:.0f}s)")
        if sticker_acc + hard_sticker > best:
            best = sticker_acc + hard_sticker
            COLOR_MODEL_PATH.parent.mkdir(exist_ok=True)
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "size": FACE_CROP},
                       COLOR_MODEL_PATH)
    print(f"saved color network to {COLOR_MODEL_PATH}")


# ---------------------------------------------------------------- face detector

def train_face_detector(args, device):
    from ultralytics import YOLO

    data_yaml = Path(args.data) / "data.yaml"
    if not data_yaml.exists():
        print("Generating face detector training data ...")
        generate(args.data, args.train_images, args.val_images)

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        degrees=0,       # rotation is already in the synthetic data
        fliplr=0.5,      # uses flip_idx from data.yaml to swap keypoint columns
        hsv_h=0.02,
        project=str(RUNS_DIR),
        name="cube_pose",
        exist_ok=True,
    )

    best = RUNS_DIR / "cube_pose" / "weights" / "best.pt"
    MODEL_PATH.parent.mkdir(exist_ok=True)
    shutil.copy(best, MODEL_PATH)
    print(f"saved face detector to {MODEL_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-colors", action="store_true", help="don't train the color network")
    parser.add_argument("--skip-detector", action="store_true", help="don't train the face detector")
    parser.add_argument("--device", default=None, help="cpu, mps or a CUDA index (default: auto)")
    parser.add_argument("--workers", type=int, default=4)
    # color network
    parser.add_argument("--color-data", default=str(DATASETS_DIR / "cube_colors"))
    parser.add_argument("--color-train", type=int, default=40000, help="training faces")
    parser.add_argument("--color-val", type=int, default=4000)
    parser.add_argument("--color-epochs", type=int, default=25)
    parser.add_argument("--color-batch", type=int, default=256)
    # face detector
    parser.add_argument("--data", default=str(DATASETS_DIR / "cube_pose_v2"))
    parser.add_argument("--train-images", type=int, default=6000)
    parser.add_argument("--val-images", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=480)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model", default=str(MODELS_DIR / "yolo11n-pose.pt"),
                        help="pretrained starting point (downloaded automatically if missing)")
    args = parser.parse_args()

    device = pick_device() if args.device is None else (int(args.device) if args.device.isdigit() else args.device)
    if not args.skip_colors:
        train_color_net(args, device)
    if not args.skip_detector:
        train_face_detector(args, device)


if __name__ == "__main__":
    main()
