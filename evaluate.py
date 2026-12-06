from glob import glob
from pathlib import Path

import albumentations as A
import segmentation_models_pytorch as smp
import torch
import cv2
from torch.utils.data import DataLoader, Dataset

import config
from dataset import SegmentationDataset

# PICKING WEIGHTS
WEIGHTS_PATH = config.LAST_MODEL_PATH
SPLIT = "test"      # was effectively "val"

IMG_DIR = {"val": config.VAL_IMG_DIR, "test": config.TEST_IMG_DIR}[SPLIT]
MASK_DIR = {"val": config.VAL_MASK_DIR, "test": config.TEST_MASK_DIR}[SPLIT]


# STEP 1: VAL DATA (same preprocessing as training, nothing random)
val_transform = A.Compose([
    A.Resize(height=config.INPUT_HEIGHT, width=config.INPUT_WIDTH, interpolation=cv2.INTER_AREA),
    A.Normalize(mean=config.MEAN, std=config.STD),
    A.ToTensorV2(),
])

img_paths = sorted(glob(str(IMG_DIR / f"*{config.IMG_EXT}")))
mask_paths = [str(MASK_DIR / (Path(p).stem + config.MASK_EXT)) for p in img_paths]

val_dataset = SegmentationDataset(img_paths, mask_paths, transform=val_transform)
val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)
print(f"{SPLIT} images:", len(val_dataset))


# STEP 2: LOAD MODEL
model = smp.Unet(
    encoder_name=config.ENCODER_NAME,
    encoder_weights=None,  # We will load our own weights
    in_channels=config.IN_CHANNELS,
    classes=config.NUM_CLASSES,
)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=config.DEVICE))
model.to(config.DEVICE)
model.eval()


# STEP 3: RUN EVALUATION
tp = fp = fn = 0

with torch.no_grad():
    for images, masks in val_loader:
        images = images.to(config.DEVICE)
        masks = masks.unsqueeze(1).long().to(config.DEVICE)  # [B,H,W] -> [B,1,H,W]

        preds = torch.sigmoid(model(images)) > config.THRESHOLD  # Apply sigmoid for binary segmentation

        # Calculate TP, FP, FN
        tp += ((preds == 1) & (masks == 1)).sum().item()
        fp += ((preds == 1) & (masks == 0)).sum().item()
        fn += ((preds == 0) & (masks == 1)).sum().item()


# STEP 4: CALCULATE METRICS
eps = 1e-9
iou = tp / (tp + fp + fn + eps)
dice = (2 * tp) / (2 * tp + fp + fn + eps)
precision = tp / (tp + fp + eps)
recall = tp / (tp + fn + eps)

print(f"Evaluation Metrics:")
print(f"  IoU: {iou:.4f}")
print(f"  Dice Coefficient: {dice:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall: {recall:.4f}")    