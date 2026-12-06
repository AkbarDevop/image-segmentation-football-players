from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # save PNGs, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from dataset import SegmentationDataset, get_paths
from metrics import evaluate_loader
from model import load_model
from transforms import get_val_transform

SPLIT = "val"                # "train", "val" or "test"
N_WORST, N_BEST = 8, 3
OUT_DIR = config.OUTPUT_DIR / f"error_analysis_{SPLIT}"


@torch.no_grad()
def save_plot(model, dataset, i, name, iou, tag):
    image, mask = dataset[i]
    pred = (torch.sigmoid(model(image[None].to(config.DEVICE))) > config.THRESHOLD)[0, 0].cpu().numpy()
    gt = mask.numpy() > 0

    # undo normalization so the image looks normal
    rgb = np.clip(image.permute(1, 2, 0).numpy() * np.array(config.STD) + np.array(config.MEAN), 0, 1)

    def tint(m, color):
        out = rgb.copy()
        out[m] = 0.5 * out[m] + 0.5 * np.array(color)
        return out

    err = rgb.copy()
    for m, color in [(pred & gt, (0, 1, 0)),       # correct: green
                    (pred & ~gt, (1, 0, 0)),      # false positive: red
                    (~pred & gt, (0, 0, 1))]:     # false negative: blue
        err[m] = 0.4 * err[m] + 0.6 * np.array(color)

    fig, ax = plt.subplots(1, 4, figsize=(24, 4))
    for a, im, title in zip(ax, [rgb, tint(gt, (0, 1, 0)), tint(pred, (1, 0, 0)), err],
                            ["image", "ground truth", "prediction",
                            "errors: green ok / red extra / blue missed"]):
        a.imshow(im); a.set_title(title); a.axis("off")
    fig.suptitle(f"{name}  IoU {iou:.3f}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{tag}_{name}.png", dpi=80)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    img_paths, mask_paths = get_paths(SPLIT)
    dataset = SegmentationDataset(img_paths, mask_paths, transform=get_val_transform())
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                        num_workers=config.NUM_WORKERS)

    model = load_model()
    scores, per_image = evaluate_loader(model, loader)

    rows = [(i, Path(img_paths[i]).name, iou, f_p, f_n) for i, (iou, f_p, f_n) in enumerate(per_image)]
    rows.sort(key=lambda r: r[2])                       # worst IoU first

    print(f"{SPLIT}: IoU {scores['IoU']:.4f}")
    print(f"\n{'image':<14}{'IoU':>8}{'false pos':>12}{'false neg':>12}")
    for i, name, iou, f_p, f_n in rows[:N_WORST]:
        print(f"{name:<14}{iou:>8.3f}{f_p:>12}{f_n:>12}")

    ious = [r[2] for r in rows]
    print(f"\nmean {np.mean(ious):.3f} | median {np.median(ious):.3f} | min {min(ious):.3f} | max {max(ious):.3f}")

    for i, name, iou, *_ in rows[:N_WORST]:
        save_plot(model, dataset, i, name, iou, "worst")
    for i, name, iou, *_ in rows[-N_BEST:]:
        save_plot(model, dataset, i, name, iou, "best")
    print("plots saved in:", OUT_DIR)


if __name__ == "__main__":
    main()