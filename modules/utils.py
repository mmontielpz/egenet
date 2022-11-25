import pathmagic

import os
import torch
import shutil
import pathlib
import pickle
import random
import numpy as np
import pandas as pd

from typing import Optional
from sklearn.model_selection import train_test_split

assert pathmagic


def make_directory(path):
    try:
        os.mkdir(path)
        return True
    except Exception:
        return False


def copy_data(source_data, destination_data):
    try:
        shutil.copy(source_data, destination_data)
        print(f"File {destination_data} copied successfully.")

    # If source and destination are same
    except shutil.SameFileError:
        print("Source and destination represents the same file.")

    # If there is any permission issue
    except PermissionError:
        print("Permission denied.")

    # For other errors
    except:
        print("Error occurred while copying file.")


def pkl(file, objects, mode=False):
    data = None

    if mode:
        # Open pickle file write bytes
        pickle_file = open(file, "wb")

        # Dumping pickle file
        pickle.dump(objects, pickle_file)

    else:
        # Open pickle file read bytes
        pickle_file = open(file, "rb")

        # Load pickle data
        data = pickle.load(pickle_file)

    # Close pickle file
    pickle_file.close()

    return data


def get_path(path_name):
    workspace_path = pathlib.Path().absolute()
    workspace_path = workspace_path.parent
    workspace_path = str(workspace_path)
    workspace_path = workspace_path + '/' + path_name + '/'
    return workspace_path


def get_num_classes(dataset_name):

    if dataset_name.lower() == 'gtsrb':
        num_classes = 43

    elif dataset_name.lower() == 'lisac' or dataset_name.lower() == 'lisad':
        num_classes = 35
    else:
        raise ValueError(f"{dataset_name} doesn't exists")

    return num_classes


def count_samples(dataset_name, data_frame):

    if not dataset_name.lower() == 'gtsrb' and not dataset_name.lower() == 'lisac' \
            and not dataset_name.lower() == 'lisad':
        raise ValueError(f"{dataset_name} doesn't found")

    # Get samples by class id
    min_class_id = data_frame["label"].min()
    max_class_id = data_frame["label"].max()

    classes = {}
    # Count samples by class
    for class_id in range(min_class_id, max_class_id+1):

        # Get samples by class
        class_samples = data_frame.loc[data_frame["label"] == class_id]

        # Append class samples
        class_samples = class_samples["label"].tolist()

        # Get the numb of samples
        classes[class_id] = len(class_samples)

    return classes


def get_major_minor_classes(class_samples, num_samples):

    # Order dictionary ascending way
    class_samples = {k: v for k, v in sorted(class_samples.items(), key=lambda item: item[1])}

    minor_classes = {k: class_samples[k] for k in list(class_samples)[:num_samples]}

    major_classes = {k: class_samples[k] for k in list(class_samples)[-num_samples:]}

    return minor_classes, major_classes


def split_data(dataset_name, df, test_size):

    if not dataset_name.lower() == 'gtsrb' and not dataset_name.lower() == 'lisac' \
            and not dataset_name.lower() == 'lisad':
        raise ValueError(f"{dataset_name.lower()} doesn't found")

    # Get class list based from specific dataset
    num_classes = get_num_classes(dataset_name)

    # Create list
    class_list = [class_id for class_id in range(0, num_classes)]

    # For each class
    train_list = []
    test_list = []

    for sign_class in class_list:

        # Extract specific class
        df_class = df.loc[df['label'] == sign_class]

        # Getting the number of samples
        class_samples = len(df_class.index)

        if class_samples > 1:

            # Splitting data
            train_split, test_split = train_test_split(df_class,
                                                       test_size=test_size,
                                                       shuffle=True)
            # Adding to splits list
            train_list.append(train_split)
            test_list.append(test_split)

        else:
            train_list.append(df_class)

    # Merge train and test sets
    train_set = pd.concat(train_list)
    test_set = pd.concat(test_list)

    print("[+] Splitting data into train and test sets")

    return train_set, test_set


def torch_one_hot(target: torch.Tensor,
                  num_classes: Optional[int] = None) -> torch.Tensor:
    """
    Compute one hot encoding of input tensor
    Args:
        target: tensor to be converted
        num_classes: number of classes. If :attr:`num_classes` is None,
            the maximum of target is used
    Returns:
        torch.Tensor: one hot encoded tensor
    """
    if num_classes is None:
        num_classes = int(target.max().detach().item() + 1)
    dtype, device = target.dtype, target.device
    target_onehot = torch.zeros(*target.shape, num_classes, dtype=dtype, device=device)
    return target_onehot.scatter_(1, target.unsqueeze_(1), 1.0)


def one_hot_batch(target: torch.Tensor,
                  num_classes: Optional[int] = None,
                  dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """
    Compute one hot for input tensor (assumed to a be batch and thus saved
    into first dimension -> input should only have one channel)
    Args:
        target: long tensor to be converted
        num_classes: number of classes.
            If :attr:`num_classes` is None, the maximum of target is used
        dtype: optionally changes the dtype of the onehot encoding
    Returns:
        torch.Tensor: one hot encoded tensor
    """
    if target.dtype != torch.long:
        raise TypeError(f"Target tensor needs to be of type torch.long, found {target.dtype}")

    if target.ndim in [0, 1]:
        return torch_one_hot(target, num_classes)
    else:
        if num_classes is None:
            num_classes = int(target.max().detach().item() + 1)
        _dtype, device, shape = target.dtype, target.device, target.shape
        if dtype is None:
            dtype = _dtype
        target_onehot = torch.zeros(shape[0], num_classes, *shape[2:], dtype=dtype, device=device)
        return target_onehot.scatter_(1, target, 1.0)


def bb_area(left_top_corner, right_bottom_corner):
    hw = torch.clamp(right_bottom_corner - left_top_corner, min=0.0)
    return hw[..., 0] * hw[..., 1]


def gen_dummy_bbox(img_size, min_area):

    # Getting width and height of image
    img_c, img_h, img_w = img_size

    x1 = img_w
    x2 = img_w
    y1 = 0
    y2 = 0
    bbox_w = img_w
    bbox_h = 0
    bbox_area = 0

    while (bbox_w > bbox_h) or (bbox_area < min_area):

        # Generate a number > 0 and <= img width
        x2 = [n for n in np.random.randint(1, img_w, 100) if n > 1 and n <= img_w]
        y2 = [n for n in np.random.randint(1, img_h, 100) if n > 1 and n <= img_h]

        # Select random choice
        x2 = random.choice(x2)
        y2 = random.choice(y2)

        # Generate a number > 0 and <= img width
        x1 = [n for n in np.random.randint(1, x2, 100) if n > 1 and n < x2]
        y1 = [n for n in np.random.randint(1, y2, 100) if n > 1 and n < y2]

        # Select random choice
        x1 = random.choice(x1)
        y1 = random.choice(y1)

        # Calculate area of bbox
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        bbox_area = round(bbox_w * bbox_h)

        # print(f'box area: {bbox_area}')

    return [x1, y1, x2, y2]


def gen_dummy_od_sample(img_size, min_area):

    # Create dummy img
    dummy_img = torch.zeros(size=img_size).to(torch.uint8)

    # Create dummy gt bbox
    dummy_bb = gen_dummy_bbox(img_size, min_area)

    return dummy_img, dummy_bb


def xy2cxcy(bbs):
    """
    Convert bounding boxes from boundary coordinates (x1, y1, x2, y2)
    to center-size coordinates (cx, cy, w, h).

    :param bbs: bounding boxes in boundary coordinates, a tensor of size
    (n_bboxes, 4)
    :return: bounding boxes in center-size coordinates, a tensor of size
    (n_bboxes, 4)
    """

    x1, y1, x2, y2 = bbs[:, 0], bbs[:, 1], bbs[:, 2], bbs[:, 3]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    boxes = torch.stack((cx, cy, w, h), axis=-1)
    return boxes


def cxcy2xy(bbs):
    """
    Convert bounding boxes from center-size coordinates (cx, cy, w, h)
    to boundary coordinates (x1, y1, x2, y2).

    :param cxcy: bounding boxes in center-size coordinates, a tensor of size
    (n_boxes, 4)
    :return: bounding boxes in boundary coordinates, a tensor of size
    (n_boxes, 4)
    """
    cx, cy, w, h = bbs[:, 0], bbs[:, 1], bbs[:, 2], bbs[:, 3]
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    boxes = torch.stack((x1, y1, x2, y2), axis=-1)
    return boxes
