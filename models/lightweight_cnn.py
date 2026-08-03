"""
Lightweight Deep Learning model for real-time IoT intrusion detection.

Uses depthwise-separable 1D convolutions (MobileNet-style) to drastically
reduce parameter count and FLOPs versus a standard CNN, which is important
for (a) fast real-time inference on constrained IoT gateways/edge devices,
and (b) cheap communication of model weights during federated learning
rounds.
"""

import os, sys
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class DepthwiseSeparableConv1d(nn.Module):
    """Depthwise conv (per-channel) + pointwise conv (1x1) — far fewer params
    than a standard Conv1d with the same receptive field."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv1d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class LightweightIDSNet(nn.Module):
    """
    Input: (batch, num_features) tabular network-flow features.
    We treat the feature vector as a 1-channel 1D signal, run it through a
    stack of depthwise-separable conv blocks, then a small classifier head.
    """

    def __init__(self, num_features=None, num_classes=None,
                 channels=None, kernel_size=None, dropout=None):
        super().__init__()
        num_features = config.NUM_FEATURES if num_features is None else num_features
        num_classes = config.NUM_CLASSES if num_classes is None else num_classes
        channels = config.CONV_CHANNELS if channels is None else channels
        kernel_size = config.KERNEL_SIZE if kernel_size is None else kernel_size
        dropout = config.DROPOUT if dropout is None else dropout

        self.num_features = num_features

        layers = []
        in_ch = 1
        for out_ch in channels:
            layers.append(DepthwiseSeparableConv1d(in_ch, out_ch, kernel_size))
            layers.append(nn.MaxPool1d(kernel_size=2, ceil_mode=True))
            in_ch = out_ch
        self.feature_extractor = nn.Sequential(*layers)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, num_features)
            flat_dim = self.feature_extractor(dummy).view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Linear(flat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

        self.flat_dim = flat_dim

    def forward(self, x):
        # x: (batch, num_features) -> (batch, 1, num_features)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        feats = self.feature_extractor(x)
        feats = feats.view(feats.size(0), -1)
        logits = self.classifier(feats)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def get_model(num_features=None, num_classes=None, channels=None,
              kernel_size=None, dropout=None, model_name=None):
    """
    Model factory used by every training/inference/deployment script.
    Delegates to models.model_factory.build_model while preserving exact signature compatibility.
    """
    from models.model_factory import build_model
    return build_model(
        model_name=model_name,
        num_features=num_features,
        num_classes=num_classes,
        channels=channels,
        kernel_size=kernel_size,
        dropout=dropout
    )


if __name__ == "__main__":
    model = get_model()
    x = torch.randn(8, config.NUM_FEATURES)
    out = model(x)
    print("Output shape:", out.shape)
    print("Trainable parameters:", model.count_parameters())
