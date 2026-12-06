# IT HAS ONE JOB: TURN FILES ON DISK INTO IMAGE TENSOR AND MASK TENSOR

import cv2
from torch.utils.data import Dataset

import config

_SPLIT_DIRS = {
    "train": (config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR),
    "val": (config.VAL_IMG_DIR, config.VAL_MASK_DIR),
    "test": (config.TEST_IMG_DIR, config.TEST_MASK_DIR),
}

def get_paths(split):
    # Return (image_paths, mask_paths) for "train", "val", and "test"
    img_dir, mask_dir = _SPLIT_DIRS[split]
    img_paths = sorted(img_dir.glob(f"*{config.IMG_EXT}"))
    mask_paths = [mask_dir / (p.stem + config.MASK_EXT) for p in img_paths]

    missing = [m.name for m in mask_paths if not m.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} masks missing in {mask_dir}, e.g. {missing[:3]}")

    return [str(p) for p in img_paths], [str(p) for p in mask_paths]

class SegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx], cv2.IMREAD_COLOR_RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(f"Could not read {self.image_paths[idx]} or {self.mask_paths[idx]}")

        if self.transform:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]

        return image, mask