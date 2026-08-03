"""
Ultra-lightweight Multilayer Perceptron (MLP) for IoT tabular intrusion detection.

Designed for micro-gateways and microcontrollers where 1D convolutions or matrix multiplications
need to run with minimal operations and zero memory overhead.
"""

import os, sys
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class LightweightTabularMLP(nn.Module):
    """
    Compact MLP with Residual bottleneck connections and LayerNorm.
    """

    def __init__(self, num_features=None, num_classes=None,
                 hidden_dims=None, dropout=None):
        super().__init__()
        num_features = config.NUM_FEATURES if num_features is None else num_features
        num_classes = config.NUM_CLASSES if num_classes is None else num_classes
        hidden_dims = [64, 32] if hidden_dims is None else hidden_dims
        dropout = config.DROPOUT if dropout is None else dropout

        self.num_features = num_features

        layers = []
        in_dim = num_features
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(1)
        feats = self.backbone(x)
        logits = self.classifier(feats)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def get_mlp_model(num_features=None, num_classes=None, dropout=None):
    return LightweightTabularMLP(
        num_features=num_features,
        num_classes=num_classes,
        dropout=dropout,
    )
