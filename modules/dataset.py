import pathmagic

import torch
import numpy as np

from PIL import Image
from torch.utils.data import Dataset


from config import map_class

assert pathmagic


class TSCDataset(Dataset):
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

    def get_data(self, idx_type, idx):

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

        return filename, label

    def get_item_by_class(self, class_name):

        # Get filename and label from data frame
        filename, label = self.get_data("name", class_name)

        # Load img
        img = Image.open(filename).convert('RGB')

        # Convert PIL fmt to np array fmt
        np_img = np.asarray(img).astype(np.float32)

        # Apply data transformation
        if self.transform:
            img = self.transform(image=np_img)

            if img is None:
                raise ValueError(f"{class_name} sample get none value")

        # Torch conversion
        label = torch.as_tensor(label, dtype=torch.int64)

        return img, label

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):

        # Get filename and label from data frame
        filename, label = self.get_data("num", idx)

        # Load img
        img = Image.open(filename).convert('RGB')

        # Convert PIL fmt to np array fmt
        np_img = np.asarray(img).astype(np.float32)

        # Apply data transformation
        if self.transform:
            img = self.transform(image=np_img)

            if img is None:
                raise ValueError(f"{idx} sample get none value")

        # Torch conversion
        img = torch.as_tensor(img, dtype=torch.float32)
        label = torch.as_tensor(label, dtype=torch.int64)

        return img, label
