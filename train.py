import random

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

import config
from dataset import SegmentationDataset, get_paths
from model import build_model
from transforms import get_train_transform


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    set_seed(config.RANDOM_SEED)
    print("Using device", config.DEVICE)

    img_paths, mask_paths = get_paths("train")
    dataset = SegmentationDataset(img_paths, mask_paths, transform=get_train_transform())
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS)

    model = build_model(pretrained=True).to(config.DEVICE)
    loss_fn = smp.losses.DiceLoss(mode=config.LOSS_MODE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)

    model.train()
    for epoch in range(config.NUM_EPOCHS):
        epoch_loss = 0.0

        for step, (images, masks) in enumerate(loader):
            images = images.to(config.DEVICE)
            masks = masks.unsqueeze(1).float().to(config.DEVICE)    # [B,H,W] -> [B,1,H,W]

            optimizer.zero_grad()
            loss = loss_fn(model(images), masks)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            if step % 10 == 0:
                print(f"  epoch {epoch + 1} step {step}/{len(loader)} loss {loss.item():.4f}", flush=True)

        print(f"Epoch [{epoch + 1}/{config.NUM_EPOCHS}], Loss: {epoch_loss / len(loader):.4f}")
        torch.save(model.state_dict(), config.LAST_MODEL_PATH)   # checkpoint every epoch


if __name__ == "__main__":
    main()