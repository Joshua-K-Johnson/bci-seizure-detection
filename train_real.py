import torch
import random
import torch.nn.functional as F

from torch.utils.data import DataLoader
from models.mr_eegwavenet import MREEGWaveNetMultiSeg
from utils.chbmit_loader import load_edf, parse_summary_for_file
from utils.preprocessing import preprocess_raw, raw_to_array, zscore_per_channel, segment_windows, label_windows
from dataset import EEGDataset
from sklearn.metrics import precision_score, recall_score, f1_score

edf_path = r"data/chbmit/chb01/chb01_03.edf"
summary_path = r"data/chbmit/chb01/chb01-summary.txt"

# load + preprocess
raw = load_edf(edf_path)
raw = preprocess_raw(raw, notch_freq=60.0)

data, sfreq, ch_names = raw_to_array(raw)
data = zscore_per_channel(data)

# windows
windows, starts = segment_windows(data, sfreq, window_sec=10, step_sec=10)

# labels
intervals = parse_summary_for_file(summary_path, "chb01_03.edf")
labels = label_windows(starts, 10, intervals)

# split first
indices = list(range(len(windows)))
random.seed(42)
random.shuffle(indices)

split = int(0.8 * len(indices))
train_idx = indices[:split]
test_idx = indices[split:]

train_windows = [windows[i] for i in train_idx]
train_labels = [labels[i] for i in train_idx]

test_windows = [windows[i] for i in test_idx]
test_labels = [labels[i] for i in test_idx]

print("Train positives:", sum(train_labels), "out of", len(train_labels))
print("Test positives:", sum(test_labels), "out of", len(test_labels))

# optional oversampling: TRAIN ONLY
pos_idx = [i for i, y in enumerate(train_labels) if y == 1]
neg_idx = [i for i, y in enumerate(train_labels) if y == 0]

balanced_idx = neg_idx[:len(pos_idx)*3] + pos_idx

train_windows = [train_windows[i] for i in balanced_idx]
train_labels = [train_labels[i] for i in balanced_idx]

# datasets
train_dataset = EEGDataset(train_windows, train_labels)
test_dataset = EEGDataset(test_windows, test_labels)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

# model
model = MREEGWaveNetMultiSeg(
    in_channels=data.shape[0],
    fs=int(sfreq),
    window_sizes_sec=[10,2],
    num_classes=2
)

# class weights (fix imbalance)
num_pos_train = sum(train_labels)
num_neg_train = len(train_labels) - num_pos_train
weights = torch.tensor([1.0, num_neg_train / num_pos_train], dtype=torch.float32)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# training
for epoch in range(10):
    total_loss = 0
    for x, y in train_loader:
        log_probs = model(x)
        loss = F.nll_loss(log_probs, y, weight=weights)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for x, y in test_loader:
        log_probs = model(x)
        probs = torch.exp(log_probs)[:,1] #seizure prob
        preds = (probs > 0.5).long()

        all_preds.extend(preds.tolist())
        all_labels.extend(y.tolist())

precision = precision_score(all_labels, all_preds, zero_division=0)
recall = recall_score(all_labels, all_preds, zero_division=0)
f1 = f1_score(all_labels, all_preds, zero_division=0)

print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)