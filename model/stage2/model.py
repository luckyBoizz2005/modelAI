"""Small residual 3D U-Net. Spatial dimensions retain the dataset's XYZ order."""
"Dinh nghia residual 3D U-NET"
import torch
from torch import nn
from torch.nn import functional as F


def group_norm(channels):
    groups = next(g for g in (8, 4, 2, 1) if channels % g == 0)
    return nn.GroupNorm(groups, channels)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            group_norm(out_channels), nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            group_norm(out_channels),
        )
        self.projection = (nn.Identity() if in_channels == out_channels else
                           nn.Conv3d(in_channels, out_channels, 1, bias=False))
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.body(x) + self.projection(x))


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels):
        super().__init__()
        self.reduce = nn.Conv3d(in_channels, skip_channels, 1)
        self.block = ResidualBlock(2 * skip_channels, skip_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.block(torch.cat((self.reduce(x), skip), dim=1))


class ResidualUNet3D(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, base_channels=16):
        super().__init__()
        if in_channels != 1 or out_channels != 2 or base_channels < 1:
            raise ValueError("This baseline requires 1 input channel, 2 classes, base_channels >= 1")
        channels = [base_channels * 2**i for i in range(4)]
        self.encoders = nn.ModuleList([
            ResidualBlock(in_channels, channels[0]),
            *[ResidualBlock(channels[i-1], channels[i]) for i in range(1, 4)],
        ])
        self.pool = nn.MaxPool3d(2)
        self.decoders = nn.ModuleList([
            DecoderBlock(channels[i], channels[i-1]) for i in (3, 2, 1)
        ])
        self.head = nn.Conv3d(channels[0], out_channels, 1)

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 1 or any(n % 8 or n < 8 for n in x.shape[2:]):
            raise ValueError("Expected (B,1,X,Y,Z), spatial sizes >= 8 and divisible by 8")
        features = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(self.pool(x) if i else x)
            features.append(x)
        for decoder, skip in zip(self.decoders, reversed(features[:-1])):
            x = decoder(x, skip)
        return self.head(x)  # logits; no softmax and no input-to-mask residual


class VoltageToVolume(nn.Module):
    """Direct 1-stage network mapping raw boundary voltage vectors (B, M) to 3D logits (B, 2, 64, 64, 64)."""

    def __init__(self, input_dim=928, out_channels=2, base_channels=16, in_channels=1):
        super().__init__()
        if input_dim < 1 or out_channels != 2 or base_channels < 1:
            raise ValueError("VoltageToVolume requires input_dim >= 1, out_channels == 2, base_channels >= 1")
        self.input_dim = int(input_dim)
        self.base_channels = int(base_channels)
        self.project = nn.Linear(self.input_dim, self.base_channels * 8 * 8 * 8)
        self.blocks = nn.ModuleList([ResidualBlock(self.base_channels, self.base_channels) for _ in range(3)])
        self.head = nn.Conv3d(self.base_channels, out_channels, 1)

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Expected (B,{self.input_dim}), got {tuple(x.shape)}")
        x = self.project(x).view(x.shape[0], self.base_channels, 8, 8, 8)
        for block in self.blocks:
            x = block(F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False))
        return self.head(x)


def build_model(model_config):
    cfg = dict(model_config)
    model_type = cfg.pop("type", None)
    if model_type == "voltage_to_volume" or "input_dim" in cfg:
        return VoltageToVolume(**cfg)
    if model_type in (None, "residual_unet_3d"):
        return ResidualUNet3D(**cfg)
    raise ValueError(f"Unknown model type: {model_type}")
