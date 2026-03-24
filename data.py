from io import open
import glob
import os
import time

import torch
from torch.utils.data import Dataset

from preprocess import lineToTensor

device = "cuda" if torch.cuda.is_available() else "cpu"

class NamesDataset(Dataset):
    def __init__(self, data_dir):
        super().__init__()
        self.data_dir = data_dir
        self.load_time = time.localtime
        labels_set = set()

        self.data = []
        self.data_tensors = []
        self.labels = []
        self.labels_tensors = []

        text_files = glob.glob(os.path.join(data_dir, "*.txt"))
        print(text_files)
        for filename in text_files:
            label = os.path.splitext(os.path.basename(filename))[0]
            labels_set.add(label)
            lines = open(filename, encoding="utf-8").read().strip().split("\n")
            for name in lines:
                self.data.append(name)
                self.data_tensors.append(lineToTensor(name))
                self.labels.append(label)

            self.labels_uniq = list(labels_set)
            for idx in range(len(self.labels)):
                temp_tensor = torch.tensor([self.labels_uniq.index(self.labels[idx])], dtype=torch.long)
                self.labels_tensors.append(temp_tensor)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        data_item = self.data[index]
        data_label = self.labels[index]
        data_tensor = self.data_tensors[index]
        label_tensor = self.labels_tensors[index]

        return label_tensor, data_tensor, data_label, data_item

    def save_file(self, data, filename):
        with open(os.path.join(os.path.dirname(__file__), filename), "w", encoding='utf-8') as f:
            for item in data:
                f.write(item + "\n")

alldata = NamesDataset("data/names")
print(f"loaded {len(alldata)} items of data")
print(f"example={alldata[0]}")

train_set, test_set = torch.utils.data.random_split(alldata, [.85, .15], generator=torch.Generator(device="cpu").manual_seed(202))
print(alldata)