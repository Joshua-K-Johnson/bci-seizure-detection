import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from models.mr_eegwavenet import MREEGWaveNetMultiSeg


# dummy dataset
class DummyEEGDataset(Dataset):
    def __init__(self, num_samples=100):
        self.x = torch.randn(num_samples, 19, 5000)
        self.y = torch.randint(0, 2, (num_samples,))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# setup
dataset = DummyEEGDataset(200)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

model = MREEGWaveNetMultiSeg(
    in_channels=19,
    fs=500,
    window_sizes_sec=[10, 2],
    feature_dim=32,
    num_classes=2
)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


# training loop
for epoch in range(3):
    total_loss = 0

    for x, y in loader:
        log_probs = model(x)
        loss = F.nll_loss(log_probs, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")