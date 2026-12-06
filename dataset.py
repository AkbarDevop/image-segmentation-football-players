# IT HAS ONE JOB: TURN FILES ON DISK INTO IMAGE TENSOR AND MASK TENSOR

import os
import albumentations as A
import cv2
from glob import glob
import numpy as np
import config
from torch.utils.data import Dataset, DataLoader

# FILE PATHS LIST
train_img_paths = sorted(glob(os.path.join(config.TRAIN_IMG_DIR, f"*{config.IMG_EXT}")))
train_mask_paths = [os.path.join(config.TRAIN_MASK_DIR, os.path.splitext(os.path.basename(p))[0] + config.MASK_EXT) for p in train_img_paths]


train_transform = A.Compose([
    # RESIZE & PAD TO ENSURE DIVISIBLE BY 32
    A.Resize(height=config.INPUT_HEIGHT, width=config.INPUT_WIDTH, interpolation=cv2.INTER_AREA),


    # SPATIAL TRANSFORMATIONS (GEOMETRY)
    # These help your model generalize to different camera positions, zoom levels, and player orientations.
    # WHY: A player running left looks identical in structure to a player running right.
    A.HorizontalFlip(p=0.5),    # Players can face either direction on the field
    # WHY: Cropping forces the model to learn fine player details rather than relying on the green field background.
    # WHY: This simulates camera panning, zooming in/out, and slight horizon tilts without turning players upside down.
    A.Affine(
        scale=(0.85, 1.15),  # Simulates slight camera zoom in/out
        translate_percent=(-0.05, 0.05),  # Simulates minor camera panning
        rotate=(-30, 30),  # Slight camera tilt without tipping players over
        shear=(-3, 3),  # Subtle perspective/lens distortion
        interpolation=1,  # Bilinear interpolation for smooth RGB images
        mask_interpolation=0,  # Nearest-neighbor for masks (keeps class IDs exact)
        border_mode=0,  # Constant border padding
        fill=0,  # Pads empty image edges with black
        fill_mask=0,  # Pads empty mask edges with background class (0)
        p=0.5,),


    # PIXEL-LEVEL TRANSFORMATIONS (LIGHTING & WEATHER)
    # Football games happen under bright noon sun, harsh stadium floodlights, heavy shadows, and rain.
    # WHY: Simulates changing cloud cover and stadium lighting intensity.
    A.RandomBrightnessContrast(
        brightness_limit=(-0.25, 0.20),  # Asymmetric: clouds darken more than floodlights brighten
        contrast_limit=(-0.20, 0.25),    # Simulates flat overcast light vs. punchy stadium floodlights
        brightness_by_max=True,          # Scales brightness relative to max pixel value (prevents harsh clipping)
        ensure_safe_range=True,          # Keeps pixel values strictly within valid bounds
        p=0.5,),
    # WHY: Very effective for outdoor stadiums where the roof casts sharp shadows across half the pitch.
    A.RandomShadow(
        shadow_roi=(0.0, 0.0, 1.0, 1.0),    # Allows roof shadows to sweep across the entire pitch
        num_shadows_limit=(1, 2),           # 1-2 large architectural shadow bands (stadium canopy/stands)
        shadow_dimension=4,                 # 4-sided polygons match straight stadium roof edges
        shadow_intensity_range=(0.4, 0.7),  # Realistic darkening without turning players pure black
        p=0.3),                             # Applied to 30% of frames so sunny/night games stay represented
    # WHY: This helps the model handle slightly different grass shades or broadcast color grading without confusing jersey colors.
    A.HueSaturationValue(
        hue_shift_limit=(-8, 8),      # Subtle turf & broadcast tint shift without altering jersey colors
        sat_shift_limit=(-20, 20),    # Simulates sun-bleached grass vs. vibrant HDR broadcast feeds
        val_shift_limit=(-15, 15),    # Gentle exposure/luminance shift complementary to brightness
        p=0.4),                       # Applied to 40% of frames to prevent overfitting to one stadium's color profile
    # WHY: Fast-moving players and quick camera pans frequently cause slight motion blur.
    A.MotionBlur(
        blur_limit=(5, 11),             # Keeps blur subtle (3px to 5px streak) so distant players don't vanish
        angle_range=(0, 360),           # Allows horizontal camera pans, vertical jumps, and diagonal sprints
        direction_range=(-1.0, 1.0),    # Bidirectional streaking (symmetrical forward/backward motion trail)
        allow_shifted=True,             # Permits off-center kernels for realistic rolling-shutter/panning smear
        p=0.25),                        # Applied to 25% of frames to match fast-action plays without softening static shots


    # OCCLUSION TRANSFORMATIONS (CROWDED PLAYERS)
    # Players frequently overlap during tackles, set pieces, or scrambles.
    # WHY: Randomly drops small black rectangles onto the mask region.
    A.ConstrainedCoarseDropout(
        num_holes_range=(1, 3),           # Drops 1-3 small patches per frame so players aren't obliterated
        hole_height_range=(0.02, 0.06),   # Fractional height (2%-6% of image height, ~6-20px at 320p)
        hole_width_range=(0.02, 0.05),    # Fractional width (2%-5% of image width, ~8-20px at 384p)
        mask_indices=[1],                 # Targets your player class ID (adjust if player class != 1)
        fill=0,                           # Black cutout (or use "random_uniform" to mimic opposing jerseys)
        fill_mask=None,                   # Keeps ground-truth mask intact so the model learns amodal completion
        p=0.35),                           # Applied to 35% of frames to simulate tackles and crowded set pieces



    # --- Framework-specific steps ---
    # Normalize image (mask is not normalized)
    A.Normalize(mean=config.MEAN, std=config.STD),
    # Convert image and mask to PyTorch tensors
    A.ToTensorV2(),
], seed=config.RANDOM_SEED)


if __name__ == "__main__":
    # STEP 3: LOAD IMAGE AND MASK DATA
    image_path = config.TRAIN_IMG_DIR
    mask_path = config.TRAIN_MASK_DIR

    # Read image as RGB
    image = cv2.imread(image_path, cv2.IMREAD_COLOR_RGB)

    # Read mask (usually grayscale)
    # Ensure mask is loaded correctly (e.g., some libraries might add extra channels)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    # Alternatively, if mask has channels: mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

    print(f"Loaded image shape: {image.shape}, dtype: {image.dtype}")
    print(f"Loaded mask shape: {mask.shape}, dtype: {mask.dtype}")
    # Expected mask output e.g.: Loaded mask shape: (512, 512), dtype: uint8

    # STEP 4: APPLY THE TRANSFORM
    # Apply the training transform to image and mask
    augmented = train_transform(image=image, mask=mask)

    # Extract the transformed image and mask
    augmented_image = augmented['image']
    augmented_mask = augmented['mask']

    print(f"Augmented image shape: {augmented_image.shape}, dtype: {augmented_image.dtype}")
    print(f"Augmented mask shape: {augmented_mask.shape}, dtype: {augmented_mask.dtype}")
    # Expected output e.g.:
    # Augmented image shape: torch.Size([3, 256, 256]), dtype: torch.float32
    # Augmented mask shape: (256, 256), dtype: uint8 (or torch.int64 if converted later)

# STEP 5: INTEGRATE INTO FRAMEWORK DATA LOADER
import torch
from torch.utils.data import Dataset, DataLoader


class SegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform # Assign the A.Compose object

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        # Read image and mask
        image = cv2.imread(image_path, cv2.IMREAD_COLOR_RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        # Apply Albumentations transforms
        if self.transform:
            # Pass both image and mask
            augmented = self.transform(image=image, mask=mask)
            # Extract results
            image = augmented['image']
            mask = augmented['mask']

        return image, mask

        # CONFIGURE DATA PREPROCESSING
        from segmentation_models_pytorch.encoders import get_preprocessing_fn
        preprocess_input = get_preprocessing_fn('resnet34', pretrained='imagenet')

if __name__ == "__main__":
    # --- Usage Example ---
    # Assuming train_img_paths, train_mask_paths, etc. are defined
    train_dataset = SegmentationDataset(train_img_paths, train_mask_paths, transform=train_transform)
    # val_dataset = SegmentationDataset(val_img_paths, val_mask_paths, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    # val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    # for batch_images, batch_masks in train_loader:
    #     # Model training steps...
    #     # batch_images shape: [B, 3, H, W], batch_masks shape: [B, H, W]
    #     pass


# STEP 6: VISUAL AUGMENTATION
import matplotlib.pyplot as plt

# Simple function to overlay mask on image for visualization
def overlay_mask(image, mask, alpha=0.5, color=(0, 1, 0)): # Green overlay
    # Convert mask to 3 channels if needed, ensure boolean type
    mask_overlay = np.zeros_like(image, dtype=np.uint8)
    # Create a color overlay where mask is > 0
    mask_overlay[mask > 0] = (np.array(color) * 255).astype(np.uint8)

    # Blend image and overlay
    overlayed_image = cv2.addWeighted(image, 1, mask_overlay, alpha, 0)
    return overlayed_image


def visualize_segmentation(dataset, idx=0, samples=3):
    # Make a copy of the transform list to modify for visualization
    if isinstance(dataset.transform, A.Compose):
        vis_transform_list = [
            t for t in dataset.transform
            if not isinstance(t, (A.Normalize, A.ToTensorV2))
        ]
        vis_transform = A.Compose(vis_transform_list, seed=config.RANDOM_SEED)
    else:
        print("Warning: Could not automatically strip Normalize/ToTensor for visualization.")
        vis_transform = dataset.transform

    figure, ax = plt.subplots(samples + 1, 2, figsize=(8, 4 * (samples + 1)))

    # --- Get the original image and mask --- #
    original_transform = dataset.transform
    dataset.transform = None # Temporarily disable for raw data access
    image, mask = dataset[idx]
    dataset.transform = original_transform # Restore

    # Display original
    ax[0, 0].imshow(image)
    ax[0, 0].set_title("Original Image")
    ax[0, 0].axis("off")
    ax[0, 1].imshow(mask, cmap='gray') # Show mask directly
    ax[0, 1].set_title("Original Mask")
    ax[0, 1].axis("off")
    # ax[0, 1].imshow(overlay_mask(image, mask)) # Or show overlay
    # ax[0, 1].set_title("Original Overlay")

    # --- Apply and display augmented versions --- #
    for i in range(samples):
        # Apply the visualization transform
        if vis_transform:
            augmented = vis_transform(image=image, mask=mask)
            aug_image = augmented['image']
            aug_mask = augmented['mask']
        else:
            aug_image, aug_mask = image, mask # Should not happen normally

        # Display augmented image and mask
        ax[i + 1, 0].imshow(aug_image)
        ax[i + 1, 0].set_title(f"Augmented Image {i+1}")
        ax[i + 1, 0].axis("off")

        ax[i + 1, 1].imshow(aug_mask, cmap='gray') # Show mask directly
        ax[i + 1, 1].set_title(f"Augmented Mask {i+1}")
        ax[i + 1, 1].axis("off")
        ax[i+1, 1].imshow(overlay_mask(aug_image, aug_mask)) # Or show overlay
        # ax[i+1, 1].set_title(f"Augmented Overlay {i+1}")


    plt.tight_layout()
    plt.show()

# Assuming train_dataset is created with train_transform:
if __name__ == "__main__":
    visualize_segmentation(train_dataset, samples=5)

