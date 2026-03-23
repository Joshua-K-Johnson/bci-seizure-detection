import torch
import torch.nn.functional as F
from models.mr_eegwavenet import MREEGWaveNetMultiSeg

# model
model = MREEGWaveNetMultiSeg(
    in_channels=19,
    fs=500,
    window_sizes_sec=[10, 2],
    feature_dim=32,
    num_classes=2
)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# dummy batch
x = torch.randn(8, 19, 5000)   # batch, channels, time
y = torch.randint(0, 2, (8,))  # random binary labels

# forward
log_probs = model(x)
loss = F.nll_loss(log_probs, y)

print("Before backward:")
print("Output shape:", log_probs.shape)
print("Loss:", loss.item())

# backward
optimizer.zero_grad()
loss.backward()
optimizer.step()

print("Backward + optimizer step completed successfully.")