import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

import config


def main():
    config.RAW_MASK_DIR.mkdir(parents=True, exist_ok=True)

    with open(config.COCO_JSON, encoding="utf-8") as f:
        coco = json.load(f)

    anns_by_image = defaultdict(list)                      # group once instead of rescanning
    for ann in coco["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    for img in tqdm(coco["images"], desc="Generating masks"):
        mask = np.zeros((img["height"], img["width"]), dtype=np.uint8)
        for ann in anns_by_image[img["id"]]:
            for seg in ann["segmentation"]:
                poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly], color=1)        # binary: player = 1
        cv2.imwrite(str(config.RAW_MASK_DIR / (Path(img["file_name"]).stem + config.MASK_EXT)), mask)

    print(f"Done: {len(coco['images'])} masks in {config.RAW_MASK_DIR}")


if __name__ == "__main__":
    main()