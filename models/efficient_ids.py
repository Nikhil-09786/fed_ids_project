"""
GhostNet-1D / Multi-scale Conv architecture for IoT Intrusion Detection.

Utilizes Ghost Module logic (Han et al., 2020) adapted for 1D tabular signals:
generates intrinsic feature maps using cheap linear operations to halve FLOPs
while maintaining rich representation capability.
"""

import os, sys
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class GhostModule1d(nn.Module):
    """
    1D Ghost Module: primary conv generates half the channels,
    cheap depthwise conv generates the remaining 'ghost' feature maps.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, ratio=2):
        super().__init__()
        self.out_channels = out_channels
        init_channels = int(out_channels / ratio)
        new_channels = out_channels - init_channels

        self.primary_conv = nn.Sequential(
            nn.Conv1d(in_channels, init_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(init_channels),
            nn.ReLU(inplace=True)
        )
        self.cheap_operation = nn.Sequential(
            nn.Conv1d(init_channels, new_channels, kernel_size=kernel_size,
                      padding=kernel_size//2, groups=init_channels, bias=False),
            nn.BatchNorm1d(new_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, :self.out_channels, :]


class EfficientGhostIDSNet(nn.Module):
    """
    GhostNet-1D based Lightweight IDS Model for constrained IoT hardware.
    """

    def __init__(self, num_features=None, num_classes=None, dropout=None):
        super().__init__()
        num_features = config.NUM_FEATURES if num_features is None else num_features
        num_classes = config.NUM_CLASSES if num_classes is None else num_classes
        dropout = config.DROPOUT if dropout is None else dropout

        self.num_features = num_features

        self.stem = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True)
        )
        self.ghost1 = GhostModule1d(16, 32)
        self.pool1 = nn.MaxPool1d(2, ceil_mode=True)
        self.ghost2 = GhostModule1d(32, 64)
        self.pool2 = nn.MaxPool1d(2, ceil_mode=True)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, num_features)
            dummy_feat = self.pool2(self.ghost2(self.pool1(self.ghost1(self.stem(dummy)))))
            flat_dim = dummy_feat.view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Linear(flat_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out = self.stem(x)
        out = self.pool1(self.ghost1(out))
        out = self.pool2(self.ghost2(out))
        out = out.view(out.size(0), -1)
        return self.classifier(out)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
