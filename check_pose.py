import numpy as np
from collections import Counter

labels = np.load("pose_labels.npy", allow_pickle=True)
print(len(labels), "total sequences")
print(Counter(labels).most_common(10))  # top 10 classes
print(min(Counter(labels).values()), "min samples in any class")
