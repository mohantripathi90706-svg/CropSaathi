"""Image transforms for training and evaluation."""
from torchvision import transforms as T

from configs.config import IMG_SIZE, MEAN, STD, RESIZE

# Evaluation / inference: fixed, no randomness (same as inference.preprocess)
eval_tf = T.Compose([
    T.Resize(RESIZE),                 # shorter side -> 256
    T.CenterCrop(IMG_SIZE),           # 224 x 224
    T.ToTensor(),                     # 0-255 -> 0-1, HWC -> CHW
    T.Normalize(MEAN, STD),
])

# Training: random changes so the model does not memorise backgrounds/lighting
train_tf = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.2),   # blur in 20% photos
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])