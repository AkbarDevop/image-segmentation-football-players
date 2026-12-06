import torch

import config


def confusion_counts(preds, masks):
    # preds, masks: [B,1,H,W] boolean tensors. Returns per-image (tp, fp, fn), each of shape [B]
    tp = (preds & masks).sum(dim=(1, 2, 3))
    fp = (preds & ~masks).sum(dim=(1, 2, 3))
    fn = (~preds & masks).sum(dim=(1, 2, 3))
    return tp, fp, fn


def scores_from_counts(tp, fp, fn, eps=1e-9):
    return {
        "IoU":       tp / (tp + fp + fn + eps),
        "Dice":      2 * tp / (2 * tp + fp + fn + eps),
        "Precision": tp / (tp + fp + eps),
        "Recall":    tp / (tp + fn + eps),
    }


@torch.no_grad()
def evaluate_loader(model, loader):
    """Run the model over a DataLoader. Returns (overall_scores, per_image) where
    per_image is a list of (iou, false_pos, false_neg), one entry per image, in loader order."""
    tp = fp = fn = 0
    per_image = []

    for images, masks in loader:
        images = images.to(config.DEVICE)
        masks = masks.unsqueeze(1).bool().to(config.DEVICE)          # [B,H,W] -> [B,1,H,W]
        preds = torch.sigmoid(model(images)) > config.THRESHOLD

        b_tp, b_fp, b_fn = confusion_counts(preds, masks)
        tp += b_tp.sum().item(); fp += b_fp.sum().item(); fn += b_fn.sum().item()

        for t, f_p, f_n in zip(b_tp.tolist(), b_fp.tolist(), b_fn.tolist()):
            per_image.append((t / (t + f_p + f_n + 1e-9), f_p, f_n))

    return scores_from_counts(tp, fp, fn), per_image