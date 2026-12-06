import argparse
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

import config


# ARGUMENTS
parser = argparse.ArgumentParser()
parser.add_argument("image", type=Path, help="path to the input image")
parser.add_argument("--weights", type=Path, default=config.LAST_MODEL_PATH)
parser.add_argument("--out", type=Path, default=config.OUTPUT_DIR / "inference")
args = parser.parse_args()

args.out.mkdir(parents=True, exist_ok=True)
print("image:", args.image, "| weights:", args.weights)


# STEP 1: LOAD THE MODEL
model = smp.Unet(
    encoder_name=config.ENCODER_NAME,
    encoder_weights=None,
    in_channels=config.IN_CHANNELS,
    classes=config.NUM_CLASSES,
)
model.load_state_dict(torch.load(args.weights, map_location=config.DEVICE))
model.to(config.DEVICE)
model.eval()


# STEP 2: READ AND PREPROCESS THE IMAGE
transform = A.Compose([
    A.Resize(height=config.INPUT_HEIGHT, width=config.INPUT_WIDTH, interpolation=cv2.INTER_AREA),
    A.Normalize(mean=config.MEAN, std=config.STD),
    A.ToTensorV2(),
])

orig = cv2.imread(str(args.image), cv2.IMREAD_COLOR_RGB)
if orig is None:
    raise FileNotFoundError(f"Could not read images: {args.image}")
h, w = orig.shape[:2]

x = transform(image=orig)["image"][None].to(config.DEVICE)
print("original:", (h, w), "| model input:", tuple(x.shape))


# STEP 3: PREDICT
with torch.no_grad():
    prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()  # [352, 640], values between 0 and 1

print("prob range:", prob.min().round(3), prob.max().round(3))
print("player pixels:", f"{(prob > config.THRESHOLD).mean() * 100:.2f}%")


# STEP 4: MAP THE MASK BACK TO THE ORIGINAL SIZE
prob_full = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)    # (width, height) order!
mask = (prob_full > config.THRESHOLD).astype(np.uint8)
print("mask:", mask.shape, "| values:", np.unique(mask))


# STEP 5: OVERLAY AND SAVE
overlay = orig.copy()
overlay[mask > 0] = (0.5 * overlay[mask > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)

stem = args.image.stem
cv2.imwrite(str(args.out / f"{stem}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
cv2.imwrite(str(args.out / f"{stem}_mask.png"), mask * 255)

print("saved to:", args.out)