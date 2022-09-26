import pathmagic

import torch
import random
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

from torch.utils.data import DataLoader, random_split

import torchvision.datasets as datasets
from modules.utils import (
    get_path, map_classes
)

assert pathmagic


class Transforms:
    def __init__(self, img_size):
        self.transforms = A.Compose(
            [A.Resize(img_size, img_size),
             A.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225],),
             ToTensorV2()])

    def __call__(self, img, *args, **kwags):
        return self.transforms(image=np.array(img))['image']


def get_num_classes(dataset_name):

    if dataset_name.lower() == 'gtsrb':
        num_classes = 43
    elif dataset_name.lower() == 'lisa':
        num_classes = 18
    else:
        raise ValueError(f"{dataset_name} doesn't exists")

    return num_classes


def get_sample(data, idx, show=True):
    x, y = data[idx]

    if show:
        x = inv_norm(x)
        x = torch.permute(x, (1, 2, 0))
        x = np.array(x)

    return x, y


def get_random_samples(dataset_name, data, n_samples):

    # Get num of classes
    num_classes = get_num_classes(dataset_name)

    # Get random list of idxs
    random_idxs = random.sample(range(0, num_classes), n_samples)

    rand_samples = []
    for idx in random_idxs:

        # Get sample
        x, y = get_sample(data, idx)

        # Map class label
        y = map_classes(dataset_name, y)

        # Create new sample
        sample = (x, y)

        # Add new sample
        rand_samples.append(sample)

    return rand_samples


def inv_norm(tensor):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor


def load_dataset(cfg):

    # Getting data workspace
    data_path = get_path('data')

    if cfg.DATASET.NAME.lower() == 'gtsrb':

        data_path += "gtsrb/"

        # Create train dataset
        train_dataset = datasets.ImageFolder(
            data_path + 'train/',
            transform=Transforms(cfg.MODEL.IMAGE_SIZE)
        )

        # Create valid from original train
        split_size = 1.0 - cfg.SOLVER.VALID_SIZE
        train_size = int(split_size * len(train_dataset))
        valid_size = len(train_dataset) - train_size

        # Create valid dataset
        train_dataset, valid_dataset = random_split(train_dataset,
                                                    [train_size, valid_size])

        # Create test dataset
        test_dataset = datasets.ImageFolder(
            data_path + 'test/',
            transform=Transforms(cfg.MODEL.IMAGE_SIZE)
        )

        dataset = {}
        dataset["train"] = train_dataset
        dataset["valid"] = valid_dataset
        dataset["test"] = test_dataset

    elif cfg.DATASET.NAME.lower() == 'lisa':
        pass
    else:
        raise ValueError(f"The dataset {cfg.DATASET.NAME} doesn't exists")

    return dataset


def load_dataloaders(dataset, cfg):

    train_dataloader = DataLoader(
        dataset=dataset["train"],
        batch_size=cfg.SOLVER.BATCH_SIZE,
        num_workers=cfg.SOLVER.NUM_WORKERS,
        drop_last=False,
        shuffle=True,
    )

    valid_dataloader = DataLoader(
        dataset=dataset["valid"],
        batch_size=cfg.SOLVER.BATCH_SIZE,
        num_workers=cfg.SOLVER.NUM_WORKERS,
        drop_last=False,
        shuffle=True,
    )

    test_dataloader = DataLoader(
        dataset=dataset["test"],
        batch_size=cfg.SOLVER.BATCH_SIZE,
        num_workers=cfg.SOLVER.NUM_WORKERS,
        drop_last=False,
        shuffle=True,
    )

    dataloaders = {}
    dataloaders["train"] = train_dataloader
    dataloaders["valid"] = valid_dataloader
    dataloaders["test"] = test_dataloader

    return dataloaders
