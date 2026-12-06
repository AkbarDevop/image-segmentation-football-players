# Football Player Segmentation (U-Net, PyTorch)

Binary semantic segmentation: given a 1920×1080 football broadcast frame, predict a pixel mask of every player.

This is my first computer-vision project built end to end by hand, one step at a time: from raw annotations to masks, data splitting, augmentation, training, evaluation, error analysis and inference. Each step is explained in [How the pipeline works](#how-the-pipeline-works).

## Results

Final model: U-Net with a ResNet34 encoder (ImageNet pretrained), trained for 25 epochs at 352×640 input. Pixel-level metrics, threshold 0.5.

| Split | Images | IoU | Dice | Precision | Recall |
|---|---|---|---|---|---|
| Validation | 76 | 0.8696 | 0.9302 | 0.9172 | 0.9436 |
| **Test** | 78 | **0.8692** | **0.9301** | **0.9177** | **0.9427** |

Validation and test agree within 0.001 IoU. I did no hyperparameter tuning, so the test split was never used to make a decision.

Predictions on two test images (I used the two frames I first ran inference on, not the best ones; per-image IoU in the title):

![Test predictions: image, ground truth and prediction](docs/prediction_examples.jpg)

### What the errors looked like

I ranked every validation image by IoU, then looked at the worst ones (worst: 0.756, median: 0.874, best: 0.906). The worst image (`20.jpg`), with an error map (green correct, red extra, blue missed):

![Worst validation image with error map](docs/error_analysis_worst.jpg)

There were no catastrophic failures. The remaining error came from:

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

One training frame: the image, its mask (0 = background, 1 = player) and the mask overlaid on the image:

![Dataset sample: image, mask and overlay](docs/dataset_sample.jpg)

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

### The steps, one by one

**1. Raw annotations to masks** (`prepare_masks.py`)
The dataset ships as one COCO json file: for each image, a list of polygons (one per player). A segmentation model needs a mask image instead, so for every frame I create an empty 1080×1920 array and fill each player's polygon with 1 using OpenCV `fillPoly`. The result is a PNG with the same name as the image: 0 is background, 1 is player.

**2. Data splitting** (`split_data.py`)
The images and masks are split 70 / 15 / 15 into train, validation and test with `split-folders`. Train is the only data the model learns from. Validation is for decisions (checking progress, looking at errors). Test is touched once at the very end for the final number. Image and mask keep the same filename, so they stay paired.

**3. Augmentation** (`transforms.py`, with Albumentations)
Training images are randomly altered every time they are loaded, so the model sees many variations of a small dataset: horizontal flips, small rotations/zoom/shifts, brightness and contrast changes, stadium shadows, hue changes, motion blur and small black patches that imitate players hiding each other. Geometric changes are applied to the image and the mask together so they stay aligned; masks are resized with nearest-neighbour so they stay exactly 0 or 1. Validation, test and inference use no random steps, only resize, normalize and tensor conversion.

The same frame, and three random augmentations of it (mask overlay in green, so you can see the mask moves with the image):

![Augmentation examples](docs/augmentations.jpg)

**4. Dataset and DataLoader** (`dataset.py`)
`get_paths(split)` builds the list of image and mask files for a split and checks that every image has a mask. `SegmentationDataset` reads one image (RGB) and its mask (grayscale), applies the transform, and returns the pair as tensors. The DataLoader groups them into batches and shuffles them for training.

**5. Training** (`model.py`, `train.py`)
The model is a U-Net: an encoder (ResNet34, starting from ImageNet weights) that extracts features and shrinks the image, and a decoder that rebuilds a full-size mask, one score per pixel. The loss is Dice loss, which measures how much the predicted and true player areas overlap. In each step the loop predicts a batch, measures the loss, computes gradients (`backward`) and lets AdamW update the weights. The latest weights are saved after every epoch.

**6. Evaluation** (`metrics.py`, `evaluate.py`)
The model's scores are turned into probabilities (sigmoid) and thresholded at 0.5 to get a 0/1 mask. For every pixel I count true positives, false positives and false negatives over the whole split, then compute IoU, Dice, precision and recall once from the totals. Accuracy is not used: players cover only about 2% of the pixels, so predicting "background" everywhere would already score about 98%.

**7. Error analysis** (`error_analysis.py`, `visualize.py`)
Averages hide where a model fails, so I score every image on its own, rank them by IoU and plot the worst and best ones: image, ground truth, prediction and an error map (green correct, red extra, blue missed). This is how I found that part of the remaining error comes from wrong labels, not from the model.

**8. Inference** (`inference.py`)
One image goes through the same resize and normalize as validation, the model predicts, and the probability map is scaled back up to the original 1080×1920 size and thresholded into a mask. The script saves the mask and an overlay (players tinted green) on the original frame.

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

## Resources

1. End-to-end tutorial for building the pipeline: https://docs.ultralytics.com/guides/steps-of-a-cv-project
2. Albumentations docs for the augmentation part: https://albumentations.ai/docs/3-basic-usage/semantic-segmentation

## Next steps

- Video inference with the same `predict_mask` function, frame by frame.
- Higher input resolution (for example 512×896) to improve edges and small players.
- Per-epoch validation with best-checkpoint saving in `train.py`.
- Split by match or clip instead of by frame, for a more honest test.
