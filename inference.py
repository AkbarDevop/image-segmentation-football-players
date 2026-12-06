import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

import config
from model import load_model
from transforms import get_val_transform


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, help="path to the input image")
    parser.add_argument("--weights", type=Path, default=config.LAST_MODEL_PATH)
    parser.add_argument("--out", type=Path, default=config.OUTPUT_DIR / "inference")
    return parser.parse_args()


@torch.no_grad()
def predict_mask(model, transform, image_rgb):
    """RGB image (H, W, 3) -> 0/1 mask (H, W) at the same size as the input image."""
    h, w = image_rgb.shape[:2]
    x = transform(image=image_rgb)["image"][None].to(config.DEVICE)      # [1, 3, 352, 640]
    prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()                   # [352, 640], 0..1
    prob_full = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR) # (width, height) order!
    return (prob_full > config.THRESHOLD).astype(np.uint8)


def make_overlay(image_rgb, mask, color=(0, 255, 0)):
    overlay = image_rgb.copy()
    overlay[mask > 0] = (0.5 * overlay[mask > 0] + 0.5 * np.array(color)).astype(np.uint8)
    return overlay


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.weights)
    transform = get_val_transform()

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR_RGB)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    mask = predict_mask(model, transform, image)
    print(f"{args.image.name}: {mask.shape}, players {mask.mean() * 100:.2f}% of pixels")

    stem = args.image.stem
    cv2.imwrite(str(args.out / f"{stem}_overlay.png"),
                cv2.cvtColor(make_overlay(image, mask), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(args.out / f"{stem}_mask.png"), mask * 255)
    print("saved to:", args.out)


if __name__ == "__main__":
    main()