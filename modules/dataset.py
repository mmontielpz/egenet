import pathmagic

import torch
import numpy as np

from PIL import Image
from torch.utils.data import Dataset


from config import map_class

assert pathmagic


class TSDataset(Dataset):
    def __init__(
        self,
        dataset_name,
        task_type,
        annotations,
        root_path,
        transform
    ):
        self.dataset_name = dataset_name
        self.task_type = task_type
        self.annotations = annotations
        self.root_path = root_path
        self.transform = transform

    def data_transformation(self, idx, img, label=None):

        # Check task type (classification or detection)
        if self.task_type.lower() == 'c':
            # Classification task
            img = self.transform(image=img)['image']

            # Convert label class to torch tensor
            label = torch.as_tensor(label, dtype=torch.int64)

            bbox = None

        elif self.task_type.lower() == 'd':

            # Detection task
            bbox = [[label[0], label[1], label[2], label[3]]]

            # Apply transformation
            aug = self.transform(image=img, bbox=bbox)

            # Getting img
            img = aug['image']

            # Getting bbox
            bbox = aug['bboxes'][0]

        else:
            raise ValueError(f"{self.task_type.lower()} doesn't exist")

        if img is None:
            raise ValueError(f"{idx} sample get none img")

        if bbox:
            # Check len of bboxes != 0
            if len(bbox) == 0:
                raise ValueError(f'{idx} sample get none bbox')
            else:
                # Getting label class
                label = label[-1]

                # Convert label class to torch tensor
                label = torch.as_tensor(label, dtype=torch.int64)

                # Convert bbox coordinates to torch tensor
                bbox = torch.as_tensor(bbox, dtype=torch.float32)

                # Concatenate bbox coordinates and label class
                label = torch.cat((bbox, label.unsqueeze(dim=0)))
        else:
            bbox = None

        return img, label

    def get_bbox_data(self, bbox):

        # Getting bbox width (x2 - x1)
        width = bbox[2] - bbox[0]

        # Getting bbox height (y2 - y1)
        height = bbox[3] - bbox[1]

        # Compute bbox area
        return int(round(width * height)), int(round(width)), \
            int(round(height))

    def get_bbox_stats(self):

        # Get len of data
        tot_data = self.annotations.shape[0]

        areas = []
        widths = []
        heights = []

        # Get each data
        for idx in range(tot_data):

            img, label = self.__getitem__(idx)

            # Extract bbox
            bbox = label[:-1]
            bbox = bbox.tolist()

            # Getting bbox area
            area, width, height = self.get_bbox_data(bbox)

            # Adding areas
            areas.append(area)
            widths.append(width)
            heights.append(height)

        # Convert areas list to np array
        areas = np.array(areas)
        widths = np.array(widths)
        heights = np.array(heights)

        # Get min, mean, max areas
        min_area = areas.min()
        mean_area = int(round(areas.mean()))
        max_area = areas.max()

        # Get min and max both width and height values
        min_width = widths.min()
        max_width = widths.max()

        min_height = heights.min()
        max_height = heights.max()

        bbox_stats = {
            "min_area": min_area,
            "mean_area": mean_area,
            "max_area": max_area,
            "min_width": min_width,
            "max_width": max_width,
            "min_height": min_height,
            "max_height": max_height
        }

        return bbox_stats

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

            # Check if Object Detection task to get bbox
            if self.task_type.lower() == 'd':

                x1_list = self.annotations["x1"].tolist()
                x1 = x1_list[idx]

                x2_list = self.annotations["x2"].tolist()
                x2 = x2_list[idx]

                y1_list = self.annotations["y1"].tolist()
                y1 = y1_list[idx]

                y2_list = self.annotations["y2"].tolist()
                y2 = y2_list[idx]

                # Create bbox with pascal voc fmt (x1, y1, x2, y2)
                label = [x1, y1, x2, y2, label]

            else:
                raise ValueError(f"{self.task_type.lower()} doesn't exist")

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

            # Check if Object Detection task to get bbox
            if self.task_type.lower() == 'd':

                x1 = class_sample["x1"].item()
                x2 = class_sample["x2"].item()
                y1 = class_sample["y1"].item()
                y2 = class_sample["y2"].item()

                # Create bbox with pascal voc fmt (x1, y1, x2, y2)
                label = [x1, y1, x2, y2, label]

            else:
                raise ValueError(f"{self.task_type.lower()} doesn't exist")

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
