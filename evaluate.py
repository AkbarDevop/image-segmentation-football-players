from torch.utils.data import DataLoader

import config
from dataset import SegmentationDataset, get_paths
from metrics import evaluate_loader
from model import load_model
from transforms import get_val_transform

SPLIT = "test"          # "val" or "test"


def main():
    img_paths, mask_paths = get_paths(SPLIT)
    dataset = SegmentationDataset(img_paths, mask_paths, transform=get_val_transform())
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)
    print(f"{SPLIT} images: {len(dataset)}")

    scores, _ = evaluate_loader(load_model(), loader)

    print("Evaluation Metrics:")
    for name, value in scores.items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()