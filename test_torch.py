import torch

# simulate EEG input
x = torch.randn(4, 19, 5000)  # batch, channels, time

print("Input shape:", x.shape)

# simple conv test
conv = torch.nn.Conv1d(19, 32, kernel_size=3, padding=1)
y = conv(x)

print("Output shape:", y.shape)