1. Image Segmentation Task

Data: 
- Football players:
    527 images  
    "width": 1920,
    "height": 1080,


Resources I've used:
1. End-to-end tutorial for building the pipeline. https://docs.ultralytics.com/guides/steps-of-a-cv-project
2. Library docs for data augmentation part. https://albumentations.ai/docs/3-basic-usage/semantic-segmentation


Model:
Weights: output/last_unet_model.pth
        - 25 epochs, 352x640 input, ResNet34 U-Net with ImageNet encoder
        - Threshold 0.5, INTER_AREA resize, test split of 78 images