import torch
import torch.nn as nn
from torch.utils.data import Dataset
import os
from PIL import Image

class AnimalDataset(Dataset):
    def __init__(self, root, set_name, transform=None):
        self.root = root
        self.transform = transform

        self.set_name = set_name
        assert set_name in ['train', 'test', 'valid']

        self.image_path = []
        self.labels = []

        data_path = os.path.join(self.root, self.set_name)
        self.map = {key : val for val, key in enumerate(sorted(os.listdir(data_path)))}

        for class_name, label in self.map.items():
            class_path = os.path.join(data_path, class_name)

            if not os.path.isdir(class_path):
                raise NotADirectoryError(class_path)

            for img in os.listdir(class_path):
                img_path = os.path.join(class_path, img)
                self.image_path.append(img_path)
                self.labels.append(label)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image_path = self.image_path[idx]
        label = self.labels[idx]
        img = Image.open(image_path).convert('RGB')

        if self.transform:
            trans_img = self.transform(img)
        return trans_img, label

if __name__ == '__main__':
    pass