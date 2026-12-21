"""Central settings for the CropSaathi AI module."""
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
LABELS_PATH = DATA_DIR / "labels.json"
MANIFEST_PATH = DATA_DIR / "splits" / "manifest_clean.csv"
MODELS_DIR = ROOT / "models"
WEIGHTS_PATH = MODELS_DIR / "best_model.pth"
ONNX_PATH = MODELS_DIR / "crop_disease_model.onnx"
RESULTS_DIR = ROOT / "results"

# ---------- Reproducibility ----------
SEED = 42

# ---------- Image preprocessing (training aur app dono me same) ----------
RESIZE = 256          # shorter side
IMG_SIZE = 224        # center crop
MEAN = [0.485, 0.456, 0.406]   # ImageNet
STD = [0.229, 0.224, 0.225]

# ---------- Data split ----------
TEST_SIZE = 0.30      # pehle train vs (val+test)
VAL_TEST_SPLIT = 0.50 # phir val vs test -> 70/15/15

# ---------- Training ----------
BATCH_SIZE = 64
NUM_WORKERS = 2
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
PHASE1 = dict(epochs=2, lr=1e-3, freeze_backbone=True)   # sirf head
PHASE2 = dict(epochs=5, lr=1e-4, freeze_backbone=False)  # poora fine-tune

# ---------- ONNX ----------
OPSET = 17
INPUT_NAME = "input"
OUTPUT_NAME = "logits"

# ---------- Reject rules (placeholder values, real photos par calibrate karenge) ----------
MIN_CONFIDENCE = 0.60   # top-1 probability isse kam ho to reject
MIN_MARGIN = 0.15       # top-1 minus top-2 isse kam ho to reject
MIN_CROP_MASS = 0.50    # chune hue crop ki classes ki total probability