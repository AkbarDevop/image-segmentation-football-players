import segmentation_models_pytorch as smp
import torch

import config


def build_model(pretrained=False):
    # The U-Net architecture. pretrained=True downloads ImageNet encoder weights (training only)
    return smp.Unet(
        encoder_name=config.ENCODER_NAME,                                   # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
        encoder_weights=config.ENCODER_WEIGHTS if pretrained else None,     # use 'imagenet' pre-trained weights for encoder initialization
        in_channels=config.IN_CHANNELS,                                     # model input channels (1 for grayscale images, 3 for RGB, etc.)
        classes=config.NUM_CLASSES,                                         # model output channels (number of classes in your dataset)
    )


def load_model(weights_path=config.LAST_MODEL_PATH):
    # Build the model, load trained weights, and return it on the right device in eval mode
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=config.DEVICE))
    return model.to(config.DEVICE).eval()
