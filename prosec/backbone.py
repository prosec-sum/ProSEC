"""CNN-based spatiotemporal attention encoder used as E(.) in ProSEC.

Adapted from CSTA (Son et al., CVPR 2024: https://github.com/thswodnjs3/CSTA).
"""
import math
from typing import Any, Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FixedPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding over temporal positions."""

    def __init__(self, shape: str = "TD", dim: int = 1024, max_len: int = 5000, freq: float = 10000.0):
        super().__init__()
        if shape == "TD":
            position = torch.arange(max_len).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(freq) / dim))
            pe = torch.zeros(max_len, dim)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
        elif shape == "T":
            position = torch.arange(max_len).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, 1, 2) * (-math.log(freq)))
            pe = torch.zeros(max_len, 1)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.repeat_interleave(dim, dim=1)
        else:
            raise ValueError(f"Unsupported positional encoding shape: {shape}")
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pe[: x.shape[0]]


class BasicConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, **kwargs: Any) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class Inception(nn.Module):
    def __init__(
        self,
        in_channels: int,
        ch1x1: int,
        ch3x3red: int,
        ch3x3: int,
        ch5x5red: int,
        ch5x5: int,
        pool_proj: int,
        conv_block: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if conv_block is None:
            conv_block = BasicConv2d
        self.branch1 = conv_block(in_channels, ch1x1, kernel_size=1)
        self.branch2 = nn.Sequential(
            conv_block(in_channels, ch3x3red, kernel_size=1),
            conv_block(ch3x3red, ch3x3, kernel_size=3, padding=1),
        )
        self.branch3 = nn.Sequential(
            conv_block(in_channels, ch5x5red, kernel_size=1),
            conv_block(ch5x5red, ch5x5, kernel_size=3, padding=1),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1, ceil_mode=True),
            conv_block(in_channels, pool_proj, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat(
            [self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1
        )


class GoogleNetAtt(nn.Module):
    """GoogLeNet 2D CNN modified with adaptive pooling to handle variable video lengths."""

    def __init__(self, num_classes: int = 1000, init_weights: Optional[bool] = None) -> None:
        super().__init__()
        self.conv1 = BasicConv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.maxpool1 = nn.MaxPool2d(3, stride=2, ceil_mode=True)
        self.conv2 = BasicConv2d(64, 64, kernel_size=1)
        self.conv3 = BasicConv2d(64, 192, kernel_size=3, padding=1)
        self.maxpool2 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)
        self.fc = nn.Linear(1024, num_classes)

        if init_weights:
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.trunc_normal_(m.weight, mean=0.0, std=0.01, a=-2, b=2)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: Tensor) -> Tensor:
        n_frame = x.shape[2]
        x = self.maxpool1(self.conv1(x))
        x = self.maxpool2(self.conv3(self.conv2(x)))
        x = self.maxpool3(self.inception3b(self.inception3a(x)))
        x = self.inception4a(x)
        x = self.inception4c(self.inception4b(x))
        x = self.maxpool4(self.inception4e(self.inception4d(x)))
        x = self.inception5b(self.inception5a(x))
        x = F.adaptive_avg_pool2d(x, (n_frame, 1))
        return x.squeeze().permute(1, 0)


class SpatiotemporalEncoder(nn.Module):
    """CNN-based spatiotemporal attention encoder."""

    def __init__(
        self,
        dim: int = 1024,
        dropout_on: bool = True,
        dropout_ratio: float = 0.6,
        cls_on: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.dropout_on = bool(dropout_on)
        self.cls_on = bool(cls_on)

        self.googlenet = GoogleNetAtt()
        self.pos_encoding = FixedPositionalEncoding(shape="TD", dim=self.dim)
        if self.dropout_on:
            self.dropout = nn.Dropout(p=float(dropout_ratio))
        if self.cls_on:
            self.cls_token = nn.Parameter(torch.zeros(1, 3, 1, self.dim))

        self.key_embedding = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.value_embedding = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.skip_norm = nn.BatchNorm2d(num_features=1)

    def forward(self, x: Tensor) -> Tensor:
        """Encode [1, 3, T, D] stacked frame features into spatiotemporal features H in [T, D]."""
        n_frame = x.shape[2]
        if self.cls_on:
            x = torch.cat((self.cls_token, x), dim=2)

        key = self.key_embedding(x)
        x_att = self.googlenet(key)

        x_att = x_att + key.squeeze(0)[0]
        x_att = self.skip_norm(x_att.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
        x_att = self.pos_encoding(x_att)

        temporal_attention = F.softmax(x_att, dim=0)
        spatial_attention = F.softmax(x_att, dim=1)
        if self.dropout_on:
            temporal_attention = self.dropout(temporal_attention)
            spatial_attention = self.dropout(spatial_attention)

        x_val = self.value_embedding(x.squeeze(0)[0])
        h = x_val * temporal_attention + x_val * spatial_attention

        if self.cls_on:
            h = F.adaptive_avg_pool2d(h.unsqueeze(0), (n_frame, self.dim)).squeeze(0)
        return h
