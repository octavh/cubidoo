"""Where files live. Everything is relative to the repository folder, so the apps work
no matter which folder you start them from."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"            # trained models (in git)
DATASETS_DIR = ROOT / "datasets"        # generated training data (not in git)
RUNS_DIR = ROOT / "runs"                # YOLO training logs (not in git)
BACKGROUND_DIR = ROOT / "backgrounds"   # optional photos for training backgrounds (not in git)

FACE_MODEL_PATH = MODELS_DIR / "cube_pose.pt"
COLOR_MODEL_PATH = MODELS_DIR / "color_net.pt"
SOLVER_TABLES_PATH = ROOT / "solver_tables.npz"  # made on the first solve; safe to delete
TIMER_SOLVES_PATH = ROOT / "timer_solves.json"   # your times from the cube timer
CAMERA_SETTINGS_PATH = ROOT / "camera_settings.json"  # the camera brightness you chose last
