import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 2):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpatioTemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, pool_size: int = 2):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(channels),
            nn.LeakyReLU(0.01, inplace=True),
            nn.MaxPool1d(kernel_size=pool_size, stride=pool_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeatureExtractor(nn.Module):
    def __init__(self, in_channels: int, out_dim: int = 32):
        super().__init__()
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.LayerNorm(in_channels),
            nn.Linear(in_channels, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SingleResolutionBranch(nn.Module):
    def __init__(self, in_channels: int, feature_dim: int = 32):
        super().__init__()
        self.temporal_layers = nn.ModuleList([
            TemporalConvBlock(in_channels, feature_dim, kernel_size=7, stride=2),
            TemporalConvBlock(feature_dim, feature_dim, kernel_size=7, stride=2),
            TemporalConvBlock(feature_dim, feature_dim, kernel_size=5, stride=2),
            TemporalConvBlock(feature_dim, feature_dim, kernel_size=5, stride=2),
            TemporalConvBlock(feature_dim, feature_dim, kernel_size=3, stride=2),
            TemporalConvBlock(feature_dim, feature_dim, kernel_size=3, stride=2),
        ])

        self.st_block1 = SpatioTemporalBlock(feature_dim, kernel_size=3, pool_size=2)
        self.st_block2 = SpatioTemporalBlock(feature_dim, kernel_size=3, pool_size=2)
        self.feature_extractor = FeatureExtractor(feature_dim, out_dim=feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.temporal_layers:
            x = layer(x)
        x = self.st_block1(x)
        x = self.st_block2(x)
        return self.feature_extractor(x)


class MREEGWaveNetMultiSeg(nn.Module):
    def __init__(
        self,
        in_channels: int = 19,
        fs: int = 500,
        window_sizes_sec=None,
        feature_dim: int = 32,
        num_classes: int = 2,
    ):
        super().__init__()
        if window_sizes_sec is None:
            window_sizes_sec = [10, 2]

        self.in_channels = in_channels
        self.fs = fs
        self.window_sizes_sec = window_sizes_sec
        self.feature_dim = feature_dim
        self.num_classes = num_classes

        self.branches = nn.ModuleList([
            SingleResolutionBranch(in_channels=in_channels, feature_dim=feature_dim)
            for _ in window_sizes_sec
        ])

        concat_dim = len(window_sizes_sec) * feature_dim
        self.predictor_fc1 = nn.Linear(concat_dim, 64)
        self.predictor_fc2 = nn.Linear(64, 32)
        self.predictor_fc3 = nn.Linear(32, num_classes)

    def _split_nonoverlap(self, x: torch.Tensor, subwindow_sec: float):
        target_len = int(subwindow_sec * self.fs)
        total_len = x.shape[-1]
        n = total_len // target_len
        return [x[..., i * target_len:(i + 1) * target_len] for i in range(n)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        full_sec = max(self.window_sizes_sec)
        full_len = int(full_sec * self.fs)
        x = x[..., :full_len]

        for branch, sec in zip(self.branches, self.window_sizes_sec):
            if sec == full_sec:
                feat = branch(x)
                feats.append(feat)
            else:
                subsegments = self._split_nonoverlap(x, sec)
                sub_feats = [branch(seg) for seg in subsegments]
                sub_feat = torch.mean(torch.stack(sub_feats, dim=0), dim=0)
                feats.append(sub_feat)

        fused = torch.cat(feats, dim=1)
        x = F.leaky_relu(self.predictor_fc1(fused), negative_slope=0.01)
        x = torch.sigmoid(self.predictor_fc2(x))
        x = self.predictor_fc3(x)
        return F.log_softmax(x, dim=1)