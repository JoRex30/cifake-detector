import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

def make_block(c_in, c_out, drop):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout(drop),
    )

class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 32x32 -> 16x16 -> 8x8 -> 4x4
        self.features = nn.Sequential(
            make_block(3, 32, 0.125),
            make_block(32, 64, 0.1875),
            make_block(64, 128, 0.25),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = (x - 0.5) / 0.25
        return self.head(self.features(x)).squeeze(1)

class ResNet18Finetune(nn.Module):
    def __init__(self, img_size=128, pretrained=True):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone.fc = nn.Linear(512, 1)
        self.img_size = img_size
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        if x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        return self.backbone(x).squeeze(1)

def build_model(name, pretrained=True, img_size=128):
    if name == "cnn":
        return CustomCNN()
    elif name == "resnet18":
        return ResNet18Finetune(img_size, pretrained)
    else:
        raise ValueError(f"unknown model: {name}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
