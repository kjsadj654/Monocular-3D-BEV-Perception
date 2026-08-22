import torch
import torch.nn as nn
import torchvision.models as models

class Mono3DDetector(nn.Module):
    def __init__(self, pretrained=False):
        super(Mono3DDetector, self).__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-3])
        self.heatmap_head = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 1, 1), nn.Sigmoid())
        self.depth_head = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 1, 1))
        self.dim_head = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 3, 1))
        self.rot_head = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 2, 1))

    def forward(self, x):
        feat = self.backbone(x)
        return self.heatmap_head(feat), self.depth_head(feat), self.dim_head(feat), self.rot_head(feat)
