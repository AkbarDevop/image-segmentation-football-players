# CONSTANTS

import torch 
from pathlib import Path

# ==========================================
# 1. PATHS & DIRECTORIES
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_split"

RAW_DIR = BASE_DIR / "data"
RAW_IMG_DIR = RAW_DIR / "images"
RAW_MASK_DIR = RAW_DIR / "masks"
COCO_JSON = BASE_DIR / "annotations" / "instances_default.json"

# Dataset splits (70/15/15)
TRAIN_IMG_DIR = DATA_DIR / "train" / "images"
TRAIN_MASK_DIR = DATA_DIR / "train" / "masks"

VAL_IMG_DIR = DATA_DIR / "val" / "images"
VAL_MASK_DIR = DATA_DIR / "val" / "masks"

TEST_IMG_DIR = DATA_DIR / "test" / "images"
TEST_MASK_DIR = DATA_DIR / "test" / "masks"

# Output & Checkpoints
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = OUTPUT_DIR / "best_unet_model.pth"
LAST_MODEL_PATH = OUTPUT_DIR / "last_unet_model.pth"

# ==========================================
# 2. IMAGE & DATASET SETTINGS
# ==========================================
INPUT_HEIGHT = 352
INPUT_WIDTH = 640
IMG_EXT = ".jpg"
MASK_EXT = ".png"
IN_CHANNELS = 3        # e.g., 3 for RGB, 1 for grayscale/IR, 4 for RGB-D
NUM_CLASSES = 1        # 1 for binary segmentation (with BCE/Dice), >1 for multi-class

MEAN = (0.485, 0.456, 0.406)  # ImageNet mean for normalization
STD = (0.229, 0.224, 0.225)   # ImageNet std for normalization

# ==========================================
# 3. MODEL ARCHITECTURE (segmentation_models_pytorch)
# ==========================================
ENCODER_NAME = "resnet34"
ENCODER_WEIGHTS = "imagenet"
LOSS_MODE = "binary"   # "binary", "multiclass", or "multilabel"

# ==========================================
# 4. TRAINING HYPERPARAMETERS
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
BATCH_SIZE = 4
NUM_EPOCHS = 25
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
NUM_WORKERS = 0
RANDOM_SEED = 42

# ==========================================
# 5. INFERENCE & EVALUATION
# ==========================================
THRESHOLD = 0.5        # Sigmoid probability cutoff for binary masks
