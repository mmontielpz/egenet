import pathmagic

import torch
import random
import numpy as np

import torchvision.transforms as transforms

from PIL import Image
from torch.utils.data import Dataset

from config import map_class

assert pathmagic


class TSDataset(Dataset):
    def __init__(
        self,
        dataset_name,
        annotations,
        root_path,
        transform
    ):
        self.dataset_name = dataset_name
        self.annotations = annotations
        self.root_path = root_path
        self.transform = transform

    def data_transformation(self, idx, img, label=None):
        print(f'[DEBUG] Image Type: {type(img)}')

        print(type(self.transform))

        if isinstance(self.transform, transforms.Compose):
            print(f'[DEBUG] data type: {type(img)}')
            print(f'[DEBUG] data shape: {img.shape}')

            # Check if is numpy array
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)

            img = self.transform(img)

        else:
            img = self.transform(image=img)['image']

        # Convert label class to torch tensor
        label = torch.as_tensor(label, dtype=torch.int64)

        if img is None:
            raise ValueError(f"{idx} sample get none img")

        return img, label

    def get_random_sample(self):

        # Generate a random idx
        idx = random.randint(0, self.annotations.shape[0]-1)

        # Getting random sample
        return self.__getitem__(idx)

    def get_data(self, idx_type, idx):

        # Getting img
        if idx_type.lower() == "num":

            # Get filename
            filename_list = self.annotations["filename"].tolist()
            filename = filename_list[idx]
            filename = self.root_path + filename

            # Get label
            label_list = self.annotations["label"].tolist()
            label = label_list[idx]

        elif idx_type.lower() == "name":

            # Map class name to class id
            class_id = map_class(self.dataset_name, "name", idx)

            # Get all class samples by class id
            class_samples = self.annotations.loc[self.annotations["label"] == class_id]

            # Shuffling class samples
            class_samples = class_samples.sample(frac=1)

            # Select a random sample from class samples
            class_sample = class_samples.sample()

            # Return its filename and label
            filename = class_sample["filename"].values[0]
            filename = self.root_path + filename
            label = class_sample["label"].values[0]

        else:
            raise ValueError(f"Invalid {idx_type}")

        # Load img
        img = Image.open(filename).convert('RGB')

        # Convert PIL fmt to np array fmt
        np_img = np.asarray(img).astype(np.float32)

        return np_img, label

    def get_item_by_class(self, class_name):

        # Get image and label from data frame
        img, label = self.get_data("name", class_name)

        # Apply data transformation
        if self.transform:
            img, label = self.data_transformation(class_name, img, label)

        return img, label

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):

        # Get image and label from data frame
        img, label = self.get_data("num", idx)

        # Apply data transformation
        if self.transform:
            img, label = self.data_transformation(idx, img, label=label)

        # Torch conversion
        img = torch.as_tensor(img, dtype=torch.float32)

        return img, label
