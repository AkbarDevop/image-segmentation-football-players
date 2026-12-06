# Football Player Segmentation (U-Net, PyTorch)

Binary semantic segmentation: given a 1920×1080 football broadcast frame, predict a pixel mask of every player.

This is my first computer-vision project built end to end by hand, one step at a time: from raw annotations to masks, data splitting, augmentation, training, evaluation, error analysis and inference. This README records both the result and **how I learned to build it**, including the mistakes along the way.

## Results

Final model: U-Net with a ResNet34 encoder (ImageNet pretrained), trained for 25 epochs at 352×640 input. Pixel-level metrics, threshold 0.5.

| Split | Images | IoU | Dice | Precision | Recall |
|---|---|---|---|---|---|
| Validation | 76 | 0.8696 | 0.9302 | 0.9172 | 0.9436 |
| **Test** (run once, at the end) | 78 | **0.8692** | **0.9301** | **0.9177** | **0.9427** |

Validation and test agree within 0.001 IoU. I did no hyperparameter tuning, so the test split was never used to make a decision.

### What the errors looked like

I ranked every validation image by IoU, then looked at the worst ones (worst: 0.756, median: 0.874, best: 0.906). There were no catastrophic failures. The remaining error came from:

- **Label noise, not model mistakes.** In one image the model segmented a player that the annotators had missed. It counted as a false positive, but the model was right. The corner flag was segmented by the model and not labelled. Goalkeeper socks (different colour) were sometimes left out.
- **Edges.** Predicted masks were slightly wider than the labels. At 352×640, boundary pixels are a big share of a small player.
- False positives outnumber false negatives in every worst case, which matches precision (0.917) being lower than recall (0.943).

I chose not to relabel anything, since the dataset is for learning.

### Limitations

- The split is random by frame. Neighbouring frames from the same clip can land in both train and val/test, so the scores are probably a little optimistic for a completely new match.
- Some ground-truth labels are wrong or incomplete (see above), which lowers the measured scores slightly.
- Downscaling from 1080p to 352×640 hurts small, distant players the most.
- Single training run, single seed. Not tested on video yet.

## Data

- Football frames, 1920×1080, 512 images with COCO-format polygon annotations (one class: player). I downloaded the dataset from the internet; I did not label it. <!-- TODO: add the dataset source link -->
- Split 70 / 15 / 15 into 358 train / 76 val / 78 test.
- The data and trained weights are not in the repo (`.gitignore`).

## How the pipeline works

```
COCO json ──prepare_masks.py──► 0/1 PNG masks
data/ ──split_data.py──► data_split/{train,val,test}/{images,masks}
                              │
 images+masks ─► transforms.py (Albumentations) ─► dataset.py (Dataset/DataLoader)
                              │
                         train.py: U-Net + Dice loss + AdamW
                              │
             outputs/last_unet_model.pth ─► evaluate.py / error_analysis.py / inference.py
```

### Libraries and what I used each for

| Library | Used for |
|---|---|
| **PyTorch** | Tensors, `Dataset` / `DataLoader`, training loop, saving and loading weights, Apple GPU (MPS) |
| **segmentation-models-pytorch** | The U-Net architecture, the ImageNet-pretrained ResNet34 encoder, `DiceLoss` |
| **Albumentations** | Augmentation applied to image and mask together: flip, affine, brightness/contrast, shadow, hue/saturation, motion blur, coarse dropout; plus resize, normalize and tensor conversion |
| **OpenCV (`cv2`)** | Reading images and masks, `fillPoly` to draw COCO polygons, resizing, saving overlays |
| **NumPy** | Mask arrays, overlays, metric helpers |
| **Matplotlib** | Error-analysis plots (saved to PNG) |
| **split-folders** | Train/val/test split |
| **tqdm** | Progress bar while generating masks |

### Model and training

- U-Net, ResNet34 encoder with ImageNet weights, 1 output channel (player vs. background).
- Input 352×640 (both divisible by 32, which U-Net needs), resized with `INTER_AREA`; masks resized with nearest-neighbour.
- Loss: Dice (binary). Optimizer: AdamW, learning rate 1e-4, weight decay 1e-5. Batch size 4, 25 epochs, on a MacBook Air (Apple GPU, `mps`).
- ImageNet mean/std normalization.

## Project structure

```
config.py            # every constant: paths, input size, mean/std, hyperparameters, threshold
dataset.py           # get_paths(split) + SegmentationDataset
transforms.py        # get_train_transform() / get_val_transform(), built from shared pieces
model.py             # build_model() / load_model()
metrics.py           # TP/FP/FN counting; IoU, Dice, precision, recall
visualize.py         # overlay and plotting helpers

prepare_masks.py     # COCO polygons -> PNG masks
split_data.py        # 70/15/15 split
train.py             # training loop (saves weights every epoch)
evaluate.py          # metrics on a split (SPLIT = "val" or "test")
error_analysis.py    # per-image IoU ranking + plots of the worst/best images
inference.py         # one image in, overlay + mask out
```

Design rules I settled on: one source of truth for anything training and evaluation must agree on (`config.py`, `transforms.py`, `model.py`); modules do nothing at import time; every script has `main()` and a `__main__` guard.

## How to run

```bash
pip install -r requirements.txt

python3 prepare_masks.py            # annotations -> masks
python3 split_data.py               # -> data_split/
python3 train.py                    # -> outputs/last_unet_model.pth (overwrites it!)
python3 evaluate.py                 # metrics on SPLIT (val or test, set in the file)
python3 error_analysis.py           # plots in outputs/error_analysis_<split>/
python3 inference.py path/to/frame.jpg   # overlay + mask in outputs/inference/
```

Tested with Python 3.14 on macOS (Apple Silicon). Versions are pinned in `requirements.txt`.

## How I built it (my learning path)

I followed the structure of the Ultralytics "steps of a CV project" guide and worked through each step by hand instead of copying a finished repo.

1. **Understand the data.** Read the COCO annotation format and turned polygons into binary masks with OpenCV `fillPoly`. Learned that image and mask must stay paired by filename.
2. **Split the data.** 70/15/15 with `split-folders`. Learned the point of each split: train updates weights, val is for decisions, test is a single final number.
3. **Augmentation with Albumentations.** Learned that geometric transforms must be applied to image and mask together, and that masks need nearest-neighbour interpolation so they stay 0/1. Chose football-specific augmentations (stadium shadows, motion blur, crowded-player dropout).
4. **Dataset and DataLoader.** Wrote a custom `Dataset` (`__len__`, `__getitem__`), learned about tensor shapes (`[B,3,H,W]` images, `[B,1,H,W]` masks) and why masks need a channel dimension for the loss.
5. **Model.** Used `segmentation-models-pytorch` for a U-Net with a pretrained ResNet34 encoder. Learned what a transfer-learning encoder is and why inference builds the model with no pretrained weights.
6. **Training loop.** `zero_grad` → forward → loss → `backward` → `step`, `model.train()` vs `model.eval()`, `torch.no_grad()`.
7. **Evaluation.** Implemented IoU, Dice, precision and recall from TP/FP/FN counts accumulated over the whole set (not averaged per batch). Learned why pixel accuracy is misleading when players are only ~2% of the pixels.
8. **Error analysis.** Scored each image separately, ranked them and plotted ground truth next to prediction with a false-positive/false-negative map. This is how I found the labelling errors.
9. **Test set, once.** Fixed everything on val first, then ran the test split a single time.
10. **Inference.** One image in, mask mapped back to the original 1080p size, overlay saved.
11. **Refactor.** Moved constants into `config.py`, split code into reusable modules and scripts, and pinned dependencies.

### Mistakes that taught me the most

- **A single trailing comma** after a list made it a tuple containing the list (`x = [...],`). `cv2.imread` then failed with a confusing type error. Lesson: print `type()` and `len()` of what you pass in.
- **Keyword names must match the function's parameters**, and I was passing folder strings where lists of file paths were expected. Indexing a string gives single letters, which is why OpenCV tried to open files named `a`, `s`, `p`.
- **macOS DataLoader workers re-import the script**, so training code at module level caused a "start a new process before bootstrapping" crash. Fixed with `num_workers=0`, then `main()` plus `if __name__ == "__main__":`.
- **The process was killed (out of memory)** at full 1080×1920 resolution, and later training took over an hour because a resize back up to 1080p was left in the pipeline. Input size is the biggest lever on speed and memory.
- **CUDA-only device check.** A Mac has no CUDA, so it silently trained on the CPU. Apple's GPU is `mps`.
- **Weights not saved.** The `torch.save` line was in my editor but not saved to disk, and I had created an empty `.pth` by hand. `torch.save` creates the file itself; unsaved editor buffers are not what Python runs. Always check the file size (`ls -lh`).
- **Evaluating the wrong split.** I defined `SPLIT = "test"` but the data lines still read the val folders, so the "test" numbers equalled the val numbers exactly. Identical metrics to four decimals were the clue.
- **Train/eval preprocessing drift.** Training resized with `INTER_AREA`, evaluation used the default. Fixed by building both transforms from shared pieces.
- **Small Python slips with big effects:** `parser.parse_args` without `()`, a function with no `return`, old code left below a pasted new version, a typo in a package name in `requirements.txt` (`models`, not `modules`).
- **Environment:** pip package names differ from import names (`cv2` → `opencv-python-headless`), and a full disk blocks installs and saves.

## Resources

1. End-to-end tutorial for building the pipeline: https://docs.ultralytics.com/guides/steps-of-a-cv-project
2. Albumentations docs for the augmentation part: https://albumentations.ai/docs/3-basic-usage/semantic-segmentation

## Next steps

- Video inference with the same `predict_mask` function, frame by frame.
- Higher input resolution (for example 512×896) to improve edges and small players.
- Per-epoch validation with best-checkpoint saving in `train.py`.
- Split by match or clip instead of by frame, for a more honest test.
