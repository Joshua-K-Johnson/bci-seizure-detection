import torch
import numpy as np
from torch.utils.data import Dataset

class EEGDataset(Dataset):
    def __init__(self, windows, labels):
        self.x = torch.tensor(np.array(windows), dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]