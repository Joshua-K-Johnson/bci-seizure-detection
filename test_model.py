import torch
from models.mr_eegwavenet import MREEGWaveNetMultiSeg

model = MREEGWaveNetMultiSeg(
    in_channels=19,
    fs=500,
    window_sizes_sec=[10, 2],
    feature_dim=32,
    num_classes=2
)

x = torch.randn(4, 19, 5000)  # batch, channels, 10 sec at 500 Hz
y = model(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)
print("Output:", y)