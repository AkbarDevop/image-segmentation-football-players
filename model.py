
import segmentation_models_pytorch as smp
import config
from torch.utils.data import DataLoader
from dataset import SegmentationDataset, train_transform, train_img_paths, train_mask_paths
import torch


config.DEVICE
print("Using device:", config.DEVICE)

# INITAIZE DATASET AND DATALOADER
train_dataset = SegmentationDataset(
    image_paths=train_img_paths,
    mask_paths=train_mask_paths,
    transform=train_transform,
)

dataloader = DataLoader(
    train_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True,
    num_workers=config.NUM_WORKERS)

model = smp.Unet(
    encoder_name=config.ENCODER_NAME,        # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
    encoder_weights=config.ENCODER_WEIGHTS,     # use 'imagenet' pre-trained weights for encoder initialization
    in_channels=config.IN_CHANNELS,                  # model input channels (1 for grayscale images, 3 for RGB, etc.)
    classes=config.NUM_CLASSES,              # model output channels (number of classes in your dataset)
).to(config.DEVICE)


# LOSS & OPTIMIZER
dice_loss = smp.losses.DiceLoss(mode="binary")
optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)

# TRAINING LOOP
num_epochs = config.NUM_EPOCHS
model.train()

for epoch in range(num_epochs):
    eposh_loss = 0.0

    for step, (images, gt_masks) in enumerate(dataloader):
        images = images.to(config.DEVICE)
        # mask: [B,H,W] uint8 -> [B,1,H,W] float, to match the model output [B,1,H,W]
        gt_masks = gt_masks.unsqueeze(1).float().to(config.DEVICE)

        optimizer.zero_grad()                           # Clear previous gradients
        predicted_mask = model(images)

        loss = dice_loss(predicted_mask, gt_masks)
        loss.backward()
        optimizer.step()

        eposh_loss += loss.item()
        if step % 10 == 0:
            print(f"  epoch {epoch+1} step {step}/{len(dataloader)} loss {loss.item():.4f}", flush=True)

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {eposh_loss/len(dataloader):.4f}")

torch.save(model.state_dict(), config.LAST_MODEL_PATH)