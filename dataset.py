# dataset.py
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class SignLanguageDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        self.labels = []
        self.class_names = sorted(os.listdir(root_dir))

        for label, class_name in enumerate(self.class_names):
            class_path = os.path.join(root_dir, class_name)
            for file in os.listdir(class_path):
                if file.endswith(".npy"):
                    self.samples.append(os.path.join(class_path, file))
                    self.labels.append(label)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = np.load(self.samples[idx])   # (frames, 126)
        label = self.labels[idx]
        return torch.tensor(seq, dtype=torch.float32), label

def collate_fn(batch):
    """Pad sequences to the max length in batch"""
    sequences, labels = zip(*batch)
    lengths = [len(seq) for seq in sequences]

    padded = torch.zeros(len(sequences), max(lengths), sequences[0].shape[1])
    for i, seq in enumerate(sequences):
        padded[i, :len(seq)] = seq

    return padded, torch.tensor(labels), torch.tensor(lengths)



#import os
#ocr technology
#import opencv pytorch as torch