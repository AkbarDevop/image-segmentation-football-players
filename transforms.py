import albumentations as A
import cv2

import config

def _resize():
    return A.Resize(height=config.INPUT_HEIGHT, width=config.INPUT_WIDTH, interpolation=cv2.INTER_AREA)

def _finish():
    return [
        A.Normalize(mean=config.MEAN, std=config.STD),
        A.ToTensorV2(),
    ]

def get_val_transform():
    # Deterministic: resize + normalize + tensor. Used for val, test and inference
    return A.Compose([_resize(), *_finish()])

def get_train_transform():
    return A.Compose([
        _resize(),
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
        *_finish(),
    ], seed=config.RANDOM_SEED)